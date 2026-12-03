"""Contains the RobotFlapDrives class, which runs a robot's FlapDrives (their controllers
and actuators) against its RobotDynamics.

It exists because the robot model replaces a FlapDrive's physics, not its control. In
the FlapDrive path, a FlapDrive's single_wing_dynamics integrates one equation of motion
for the actuator; in the robot path, RobotDynamics moves the rotor, the linkage, the
wings, and the airframe as real bodies. What stays is the robot's brain and motor: each
FlapDrive's inverse_dynamics_controller (the feedforward from its own model) and its
actuator function (the feedback and the motor's limits). This class wires them to the
engine and is the one place the two paths' coordinates meet.

The conversion. A FlapDrive's actuator position is the motor angle, theta = N * phi,
where N is the gear ratio and phi is CrankLinkage's crank angle. RobotDynamics's state is
each drive's gearbox crank joint angle q, with phi = phi_ref + d * q, where phi_ref is
the drive's reference linkage crank angle and d is its handedness times the gearbox
crank hinge's sign (plus or minus 1). So theta = N * (phi_ref + d * q), the motor's rate
is N * d * q', and a generalized force F along the motor angle is F * N * d along q. The
controller never reads MuJoCo's qpos: every state it sees and every force it gives goes
through these, and nothing else in the package converts between the two.

The forces. At each evaluation, each drive's force along its motor angle is what the
FlapDrive's equation of motion puts there besides the inertia and the fluid: the
actuator function's force (its motor torque), minus the actuator damping times the
motor's rate, plus the passive actuator force, plus the flap Jacobian times the passive
wing torque. The fluid torque isn't one of them: in the robot path the fluid's loads are
body wrenches on the wing bodies (RobotDynamics.set_body_wrenches), and the controller
only gets a measured fluid torque for its feedforward (set_measured_fluid_torques), or
its own aerodynamic model's prediction (a FlapDrive's feedforward_aerodynamic), which
gets the operating point set_operating_points sets. The
rotor's inertia is the rotor body's, so the FlapDrive's actuator_inertia only feeds its
controller's model; RobotFlapDrives warns if the two differ.

The timing. By default the controller is evaluated continuously, at every RK4 stage at
the stage's own time and state, as a FlapDrive's is inside its integrator, so the robot
path can match the FlapDrive path to round off. With a control period, it runs at that
period instead and its actuator force (the controller's output)
is held between updates (a zero order hold), as firmware does, while the damping and
passive forces, which are physics, not control, stay continuous.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np

from . import _robot_dynamics
from . import crank_linkage as crank_linkage_mod
from . import flap_drive as flap_drive_mod
from . import operating_point as operating_point_mod
from . import robot_description as robot_description_mod

# The CrankLinkage parameters that must agree between a FlapDrive's transmission and its
# robot drive's linkage.
_LINKAGE_PARAMETERS = (
    "gearbox_to_shoulder_y",
    "gearbox_to_shoulder_z",
    "wing_crank_length",
    "wing_crank_angle_offset_rad",
    "gearbox_crank_length",
    "linkage_length",
    "gear_ratio",
)

# The relative difference between a FlapDrive's actuator_inertia and its robot drive's
# rotor inertia above which RobotFlapDrives warns.
_INERTIA_TOLERANCE = 1e-9


class RobotFlapDrives:
    """A class used to run a robot's FlapDrives (their controllers and actuators)
    against its RobotDynamics.

    See this module's docstring for the conversion, the forces, and the timing.
    """

    __slots__ = (
        "_dynamics",
        "_flap_drives",
        "_control_period_s",
        "_wing_flap_inertias",
        "_measured_fluid_torques",
        "_operating_points",
        "_last_actuator_forces",
        "_held_actuator_forces",
        "_next_control_time",
    )

    def __init__(
        self,
        dynamics: _robot_dynamics.RobotDynamics,
        flap_drives: Sequence[flap_drive_mod.FlapDrive],
        control_period_s: float | None = None,
    ) -> None:
        """The initialization method.

        :param dynamics: The RobotDynamics to run the drives against.
        :param flap_drives: One FlapDrive per robot drive, in the robot's drive order.
            Each one's transmission must be a CrankLinkage with its robot drive's
            linkage parameters.
        :param control_period_s: None for continuous control (the controller evaluated
            at every RK4 stage), or the controller's period in seconds, with its forces
            held between updates. The default is None.
        :return: None
        """
        robot = dynamics.robot
        flap_drives = tuple(flap_drives)
        # One FlapDrive per robot drive.
        if len(flap_drives) != len(robot.drives):
            raise ValueError(
                f"The robot has {len(robot.drives)} drives, but {len(flap_drives)} "
                "FlapDrives were given."
            )
        # The control period, if any, must be a positive number.
        if control_period_s is not None:
            if isinstance(control_period_s, bool) or not (
                isinstance(control_period_s, (int, float))
                and np.isfinite(control_period_s)
                and control_period_s > 0.0
            ):
                raise ValueError("control_period_s must be a positive number or None.")
            control_period_s = float(control_period_s)

        wing_flap_inertias = []
        for index, (drive, flap_drive) in enumerate(zip(robot.drives, flap_drives)):
            # The FlapDrive's transmission must be this drive's linkage: the same
            # CrankLinkage parameters, so its motor angle means the same thing here.
            transmission = flap_drive.transmission
            if not isinstance(transmission, crank_linkage_mod.CrankLinkage):
                raise ValueError(
                    f"FlapDrive {index}'s transmission must be a CrankLinkage."
                )
            for name in _LINKAGE_PARAMETERS:
                if getattr(transmission, name) != getattr(drive.linkage, name):
                    raise ValueError(
                        f"FlapDrive {index}'s transmission has {name} "
                        f"{getattr(transmission, name)}, but the robot drive "
                        f'"{drive.name}"\'s linkage has {getattr(drive.linkage, name)}.'
                    )
            # The rotor's inertia: the physics uses the rotor body's, and the
            # FlapDrive's actuator_inertia only feeds its controller's model, so warn if
            # they differ.
            rotor_inertia = _rotor_inertia(robot, drive)
            if abs(
                flap_drive.actuator_inertia - rotor_inertia
            ) > _INERTIA_TOLERANCE * max(
                rotor_inertia, flap_drive.actuator_inertia, 1e-30
            ):
                warnings.warn(
                    f"FlapDrive {index}'s actuator_inertia "
                    f"({flap_drive.actuator_inertia:.6e} kg*m^2) differs from the robot "
                    f'drive "{drive.name}"\'s rotor body ({rotor_inertia:.6e} kg*m^2). '
                    "The robot moves with the rotor body's; the FlapDrive's only feeds "
                    "its controller's feedforward.",
                    stacklevel=2,
                )
            # The wings' inertia about their hinges, for the controller's model when the
            # FlapDrive has none of its own.
            wing_flap_inertias.append(_wing_flap_inertia(robot, drive))

        self._dynamics = dynamics
        self._flap_drives = flap_drives
        self._control_period_s = control_period_s
        self._wing_flap_inertias = tuple(wing_flap_inertias)
        self._measured_fluid_torques = np.zeros(len(flap_drives))
        # Each drive's operating point for its aerodynamic model (None until set).
        self._operating_points: tuple[
            operating_point_mod.OperatingPoint | None, ...
        ] = (None,) * len(flap_drives)
        self._last_actuator_forces = np.zeros(len(flap_drives))
        # In held control, each drive's actuator force from the last control update,
        # held until the next (the damping and passive forces stay continuous).
        self._held_actuator_forces = np.zeros(len(flap_drives))
        self._next_control_time = 0.0

    # --- Immutable: read only properties ---
    @property
    def dynamics(self) -> _robot_dynamics.RobotDynamics:
        return self._dynamics

    @property
    def flap_drives(self) -> tuple[flap_drive_mod.FlapDrive, ...]:
        return self._flap_drives

    @property
    def control_period_s(self) -> float | None:
        return self._control_period_s

    # --- Derived from mutable: read only properties ---
    @property
    def last_actuator_forces(self) -> np.ndarray:
        """Each drive's actuator force (its motor torque, N*m) from the latest
        controller evaluation."""
        return np.array(self._last_actuator_forces, dtype=float)

    # --- The conversion: the one place the two paths' coordinates meet ---
    def motor_state(self, index: int) -> tuple[float, float]:
        """Returns a drive's motor angle and rate (its FlapDrive's actuator position and
        velocity) from the engine's state.

        :param index: The drive's position in the robot's drives.
        :return: A tuple of the motor angle (rad) and the motor's rate (rad/s).
        """
        # The drive's linkage (for its gear ratio) and the engine's current gearbox
        # crank joint angle and rate for this drive (MuJoCo's coordinates).
        joints = self._dynamics.robot.drives[index].joints
        gear_ratio = joints.linkage.gear_ratio
        joint_angle = float(self._dynamics.gearbox_crank_joint_angles_rad[index])
        joint_rate = float(self._dynamics.gearbox_crank_joint_rates_rad[index])
        # Convert them to the FlapDrive's motor angle and rate.
        return self._motor_from_joint(index, joint_angle, joint_rate, gear_ratio)

    def _motor_from_joint(
        self, index: int, joint_angle: float, joint_rate: float, gear_ratio: float
    ) -> tuple[float, float]:
        """Converts a drive's gearbox crank joint angle and rate (MuJoCo's coordinate)
        into its motor angle and rate (its FlapDrive's actuator position and velocity).

        It exists because the two paths measure the drive differently: MuJoCo's joint
        angle q is zero at the CAD export's pose and turns about the gearbox crank
        hinge's own axis, while a FlapDrive's motor angle theta is the gear ratio N
        times CrankLinkage's crank angle phi, which is measured in the linkage's flap
        plane from its own zero. The map is theta = N * phi(q), with phi(q) = phi_ref +
        d * q, where phi_ref is CrankLinkage's crank angle at the CAD pose and d (plus or
        minus 1) says whether a positive joint angle turns the crank the linkage's
        positive way. Its rate follows by the chain rule: theta' = N * d * q'. motor_state
        uses it for the engine's current state, and drive_forces for each RK4 stage's.

        :param index: The drive's position in the robot's drives.
        :param joint_angle: The gearbox crank joint angle q (rad).
        :param joint_rate: The gearbox crank joint rate q' (rad/s).
        :param gear_ratio: The drive's gear ratio N (motor turns per crank turn).
        :return: A tuple of the motor angle theta (rad) and the motor's rate theta'
            (rad/s).
        """
        joints = self._dynamics.robot.drives[index].joints
        # d: the turn of CrankLinkage's crank angle per turn of the joint angle.
        direction = _direction(joints)
        return (
            # theta = N * phi(q); linkage_crank_angle_rad gives phi(q) = phi_ref + d * q
            # (the reference and the sign come from the drive's
            # MuJoCoCrankLinkageJoints).
            gear_ratio * joints.linkage_crank_angle_rad(joint_angle),
            # theta' = N * d * q' (the chain rule through phi(q)).
            gear_ratio * direction * joint_rate,
        )

    def joint_state(
        self, index: int, motor_angle: float, motor_rate: float
    ) -> tuple[float, float]:
        """Returns a drive's gearbox crank joint angle and rate for a motor angle and
        rate, the inverse of motor_state, keeping the motor angle's turn count (no
        wrapping).

        :param index: The drive's position in the robot's drives.
        :param motor_angle: The motor angle (rad).
        :param motor_rate: The motor's rate (rad/s).
        :return: A tuple of the gearbox crank joint angle (rad) and rate (rad/s).
        """
        joints = self._dynamics.robot.drives[index].joints
        gear_ratio = joints.linkage.gear_ratio
        direction = _direction(joints)
        # Invert theta = N * (phi_ref + d * q): divide by N for the crank angle phi,
        # subtract phi_ref for its turn from the CAD pose, and multiply by d (its own
        # inverse, being plus or minus 1) for the joint angle. No wrapping, so a motor
        # several turns on gives a joint angle several turns on. The rate: q' = d *
        # theta' / N.
        return (
            direction
            * (
                float(motor_angle) / gear_ratio
                - joints.reference_linkage_crank_angle_rad
            ),
            direction * float(motor_rate) / gear_ratio,
        )

    # --- Other methods ---
    def start(
        self,
        time: float = 0.0,
        base_qpos: np.ndarray | Sequence[float] | None = None,
        base_qvel: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Sets the engine's state at a run's start: each drive's motor at its
        FlapDrive's initial actuator position and velocity, or at its reference's at
        that time if it has none (as the FlapDriven problems do), with the turn count
        kept, not at the CAD pose.

        Set the measured fluid torques and operating points (set_measured_fluid_torques,
        set_operating_points) and the body wrenches first: the controller runs at the
        start (in held control, that is the first control update, held for a period),
        and reads them.

        :param time: The start time (s). The default is 0.0.
        :param base_qpos: The base's free joint qpos (7), or None to keep the engine's.
            The default is None.
        :param base_qvel: The base's free joint qvel (6), or None for at rest. The
            default is None.
        :return: None
        """
        dynamics = self._dynamics
        angles, rates = [], []
        for index, flap_drive in enumerate(self._flap_drives):
            # The motor's start: the FlapDrive's own initial state, or its reference's.
            reference_position, reference_velocity, _ = flap_drive.reference.evaluate(
                time
            )
            motor_angle = flap_drive.initial_actuator_position
            if motor_angle is None:
                motor_angle = reference_position
            motor_rate = flap_drive.initial_actuator_velocity
            if motor_rate is None:
                motor_rate = reference_velocity
            # The same start in MuJoCo's coordinate (keeping the turn count).
            joint_angle, joint_rate = self.joint_state(index, motor_angle, motor_rate)
            angles.append(joint_angle)
            rates.append(joint_rate)
        # The engine's clock first, since set_state evaluates at the data's time (and a
        # controller reads it).
        dynamics.data.time = float(time)
        # The base as given (or kept, or at rest), and each drive's gearbox crank, with
        # every mechanism hinge set from it.
        start_base_qpos = dynamics.base_qpos if base_qpos is None else base_qpos
        start_base_qvel = np.zeros(6) if base_qvel is None else base_qvel
        # Attach the drives' force function before setting the state, so the evaluation
        # there (the start's acceleration, the samples, and last_actuator_forces)
        # already has the drives' forces.
        dynamics.set_drive_force_function(self.drive_forces)
        if self._control_period_s is None:
            # Continuous: the controller runs at every evaluation, the start's too.
            dynamics.set_state(start_base_qpos, start_base_qvel, angles, rates)
            self._next_control_time = float(time)
        else:
            # Held: set the state, make the first control update there (the actuator
            # forces to hold), and set the state again so its evaluation has them. The
            # next update is one period on.
            dynamics.set_state(start_base_qpos, start_base_qvel, angles, rates)
            self._update_held_actuator_forces(float(time))
            dynamics.set_state(start_base_qpos, start_base_qvel, angles, rates)
            self._next_control_time = float(time) + self._control_period_s

    def set_measured_fluid_torques(
        self, measured_fluid_torques: np.ndarray | Sequence[float]
    ) -> None:
        """Sets each drive's measured fluid torque (N*m, about the flap axis, positive
        raising the flap), which its controller uses for its feedforward only. The
        fluid's real loads on the robot are body wrenches.

        :param measured_fluid_torques: One per drive.
        :return: None
        """
        # One torque per drive, kept until set again (in a simulation, the previous
        # Ptera step's UVLM torque about each drive's flap axis).
        torques = np.asarray(measured_fluid_torques, dtype=float)
        if torques.shape != (len(self._flap_drives),):
            raise ValueError("set_measured_fluid_torques takes one torque per drive.")
        self._measured_fluid_torques = torques.copy()

    def set_operating_points(
        self,
        operating_points: Sequence[operating_point_mod.OperatingPoint | None],
    ) -> None:
        """Sets each drive's operating point, which its FlapDrive passes to its
        aerodynamic model (its feedforward_aerodynamic, if a callable) in the model's
        AerodynamicModelInputs: the freestream speed, the angles of attack and sideslip,
        the density, and the body's angular velocity.

        It exists because a model such as a blade element theory model needs the
        vehicle's airspeed and rates to predict the fluid torque; in the FlapDrive path
        the problem passes the time step's OperatingPoint, and this is the robot path's
        way to pass it (in a simulation, set each Ptera step with the measured fluid
        torques). Like those, it only feeds the controller's feedforward.

        :param operating_points: One OperatingPoint (or None) per drive.
        :return: None
        """
        operating_points = tuple(operating_points)
        # One per drive, each an OperatingPoint or None.
        if len(operating_points) != len(self._flap_drives):
            raise ValueError(
                "set_operating_points takes one operating point per drive."
            )
        for index, point in enumerate(operating_points):
            if point is not None and not isinstance(
                point, operating_point_mod.OperatingPoint
            ):
                raise TypeError(
                    f"Operating point {index} must be an OperatingPoint or None."
                )
        self._operating_points = operating_points

    def drive_forces(
        self, time: float, joint_angles: np.ndarray, joint_rates: np.ndarray
    ) -> np.ndarray:
        """Returns each drive's generalized force along its gearbox crank joint angle at
        a time and state: its actuator's force, its damping, and its passive forces, as
        its FlapDrive's equation of motion has them (see the module docstring),
        converted from the motor angle.

        It is the engine's drive force function, called at every RK4 stage. The
        actuator's force is the controller's at this time and state in continuous
        control, and the one held from the last control update in held control; the
        damping and passive forces are this state's either way.

        :param time: The time (s).
        :param joint_angles: Each drive's gearbox crank joint angle (rad).
        :param joint_rates: Each drive's gearbox crank joint rate (rad/s).
        :return: A (number of drives,) ndarray of floats, in N*m.
        """
        robot = self._dynamics.robot
        forces = np.zeros(len(self._flap_drives))
        for index, flap_drive in enumerate(self._flap_drives):
            # This drive's linkage, its gear ratio N, and d (plus or minus 1), for the
            # conversions in and out.
            joints = robot.drives[index].joints
            gear_ratio = joints.linkage.gear_ratio
            direction = _direction(joints)
            # The motor's state, as the FlapDrive measures it (the joint angle and rate
            # here are the engine's at this RK4 stage).
            motor_angle, motor_rate = self._motor_from_joint(
                index, float(joint_angles[index]), float(joint_rates[index]), gear_ratio
            )
            # The actuator's force (the motor torque, N*m at the motor): the
            # controller's now in continuous control, or the held one.
            if self._control_period_s is None:
                actuator_force = self._controller_force(
                    index, time, motor_angle, motor_rate
                )
            else:
                actuator_force = float(self._held_actuator_forces[index])
            # The flap angle and the flap Jacobian J (flap angle per motor angle) at
            # this state, through the transmission, for the passive wing torque.
            flap_angle, jacobian, _ = joints.linkage.evaluate_angle_jacobian_hessian(
                motor_angle
            )
            # The rest of the FlapDrive's generalized force along the motor angle,
            # besides the inertia (the engine's bodies carry it) and the fluid (a body
            # wrench). Start from the actuator's force, and take off the actuator's
            # viscous damping, its coefficient times the motor's rate.
            force = actuator_force - flap_drive.actuator_damping * motor_rate
            # A passive force at the motor (a motor spring, for one), a function of the
            # motor's angle and rate.
            passive_actuator = flap_drive.passive_actuator_force_function
            if passive_actuator is not None:
                force += float(passive_actuator(motor_angle, motor_rate))
            # A passive torque at the wings' shoulder (a shoulder spring and damper, for
            # one), a function of the flap angle and rate. The flap rate is the flap
            # Jacobian J (flap angle per motor angle) times the motor's rate, and a wing
            # torque reaches the motor angle multiplied by J (virtual work: it does J
            # times as much work per motor turn).
            passive_wing = flap_drive.passive_wing_torque_function
            if passive_wing is not None:
                flap_rate = jacobian * motor_rate
                force += jacobian * float(passive_wing(flap_angle, flap_rate))
            # From the motor angle to the gearbox crank joint angle the engine takes: a
            # force along theta does the same work as that force times dtheta/dq along
            # q, and dtheta/dq = N * d.
            forces[index] = force * gear_ratio * direction
        return forces

    def motor_loop_gains(self, index: int) -> tuple[float, float]:
        """Returns a drive's motor loop's gains at the current state: how much the
        torque on the motor falls per unit of motor angle and of motor rate, measured by
        probing its controller and actuator.

        It exists because RobotDynamics' RK4 is explicit, so the closed loop of the
        motor and its controller must be stable at the MuJoCo step, and that needs the
        loop's gains, which live inside the user's actuator function. The probe finds
        them wherever they are (a proportional and derivative law, or anything else),
        linearized at the current state. The actuator's force is probed with the motor
        angle and rate each nudged up and down (central differences), and the
        FlapDrive's viscous actuator_damping is added to the rate gain, since it damps
        the motor too. The state (the engine's, the controllers', and every actuator
        state holder's) is saved before the probe and restored after it, so the probe
        changes nothing. With a saturating actuator already at its limit, the gains read
        low (the clipped force doesn't change), so the check they feed is only as good
        as the state they are probed at.

        :param index: The drive's position in the robot's drives.
        :return: A tuple of the position gain (N*m/rad at the motor) and the rate gain
            (N*m*s/rad at the motor).
        """
        flap_drive = self._flap_drives[index]
        state = self.save_state()
        time = self._dynamics.time
        motor_angle, motor_rate = self.motor_state(index)
        # Each nudge, small against the state's own size, in rad and rad/s.
        angle_step = 1e-6 * max(1.0, abs(motor_angle))
        rate_step = 1e-6 * max(1.0, abs(motor_rate))
        try:
            # The force falls as the angle and the rate rise for a stabilizing loop, so
            # each gain is the force's slope with its sign flipped.
            position_gain = -(
                self._controller_force(
                    index, time, motor_angle + angle_step, motor_rate
                )
                - self._controller_force(
                    index, time, motor_angle - angle_step, motor_rate
                )
            ) / (2.0 * angle_step)
            rate_gain = -(
                self._controller_force(index, time, motor_angle, motor_rate + rate_step)
                - self._controller_force(
                    index, time, motor_angle, motor_rate - rate_step
                )
            ) / (2.0 * rate_step)
        finally:
            self.restore_state(state)
        return float(position_gain), float(rate_gain + flap_drive.actuator_damping)

    def _controller_force(
        self, index: int, time: float, motor_angle: float, motor_rate: float
    ) -> float:
        """Returns a drive's actuator force (its motor torque, N*m at the motor) from
        its FlapDrive's controller and actuator at a time and motor state, and keeps it
        as its last actuator force.

        :param index: The drive's position in the robot's drives.
        :param time: The time (s).
        :param motor_angle: The motor angle (rad).
        :param motor_rate: The motor's rate (rad/s).
        :return: The actuator force.
        """
        flap_drive = self._flap_drives[index]
        # The controller: its record of the state, the reference, and the feedforward
        # from its model, with the measured fluid torque, the robot's wings' inertia
        # (used if the FlapDrive has none of its own), and the operating point (which
        # the FlapDrive passes to its aerodynamic model, if it has one, for that model's
        # fluid torque prediction).
        inputs = flap_drive.inverse_dynamics_controller(
            time,
            motor_angle,
            motor_rate,
            float(self._measured_fluid_torques[index]),
            computed_wing_flap_inertia=self._wing_flap_inertias[index],
            operating_point=self._operating_points[index],
        )
        # The actuator: its force for that record. The user's function holds the
        # feedback gains and the motor's limits (a MotorSaturationController, for one).
        actuator_force = float(flap_drive.actuator(inputs))
        if not np.isfinite(actuator_force):
            raise ValueError(f"FlapDrive {index}'s actuator returned {actuator_force}.")
        # Kept for the histories (samples) and last_actuator_forces.
        self._last_actuator_forces[index] = actuator_force
        return actuator_force

    def _update_held_actuator_forces(self, time: float) -> None:
        """Makes a control update in held control: each drive's actuator force from its
        controller at the engine's current state, to hold until the next update.

        :param time: The update's time (s).
        :return: None
        """
        dynamics = self._dynamics
        for index in range(len(self._flap_drives)):
            motor_angle, motor_rate = self.motor_state(index)
            self._held_actuator_forces[index] = self._controller_force(
                index, time, motor_angle, motor_rate
            )

    def step(self, h: float, mode: str = "free") -> None:
        """Advances the robot one MuJoCo step with the drives running.

        :param h: The step's length (s).
        :param mode: "free", "held" (the base held), or "locked" (the drives locked;
            then the drives' forces don't matter). The default is "free".
        :return: None
        """
        dynamics = self._dynamics
        # The engine calls drive_forces at every RK4 stage, with that stage's time and
        # state (the damping and passive forces are continuous in both modes).
        dynamics.set_drive_force_function(self.drive_forces)
        if self._control_period_s is not None:
            # Held: the controller runs at the first step at or after each control tick,
            # from the state at the step's start, and its actuator forces are held until
            # the next tick (a zero order hold, as firmware does). A tick is due if the
            # time has reached it (with a round off allowance, so accumulated step
            # lengths don't miss it by a hair).
            if (
                dynamics.time
                >= self._next_control_time - 1e-12 * self._control_period_s
            ):
                self._update_held_actuator_forces(dynamics.time)
                # The next tick, one period on (not from now, so the ticks don't drift).
                self._next_control_time += self._control_period_s
        # The step itself, in the requested mode.
        if mode == "free":
            dynamics.step(h)
        elif mode == "held":
            dynamics.step_held(h)
        elif mode == "locked":
            dynamics.step_locked(h)
        else:
            raise ValueError(f'mode must be "free", "held", or "locked", got "{mode}".')

    def samples(self) -> dict[str, np.ndarray]:
        """Returns each drive's motor and flap state at the engine's current state, in
        the FlapDrive's terms: the motor angle, rate, and acceleration, the actuator
        force, and the flap angle, rate, and acceleration.

        :return: Each quantity, a (number of drives,) ndarray of floats, by name.
        """
        robot = self._dynamics.robot
        dynamics = self._dynamics
        names = (
            "motor_angle",
            "motor_rate",
            "motor_acceleration",
            "actuator_force",
            "flap_angle",
            "flap_rate",
            "flap_acceleration",
        )
        values: dict[str, list[float]] = {name: [] for name in names}
        for index in range(len(self._flap_drives)):
            joints = robot.drives[index].joints
            gear_ratio = joints.linkage.gear_ratio
            direction = _direction(joints)
            # The motor's angle and rate from the engine's state (the conversion), and
            # its acceleration the same way: theta'' = N * d * q'' (the map is linear in
            # q, so no second derivative term).
            motor_angle, motor_rate = self.motor_state(index)
            motor_acceleration = (
                gear_ratio
                * direction
                * float(dynamics.gearbox_crank_joint_accelerations_rad[index])
            )
            # The flap angle and its derivatives through the transmission: phi' = J
            # theta', phi'' = H theta'^2 + J theta''.
            flap, jacobian, hessian = joints.linkage.evaluate_angle_jacobian_hessian(
                motor_angle
            )
            values["motor_angle"].append(motor_angle)
            values["motor_rate"].append(motor_rate)
            values["motor_acceleration"].append(motor_acceleration)
            values["actuator_force"].append(float(self._last_actuator_forces[index]))
            values["flap_angle"].append(flap)
            values["flap_rate"].append(jacobian * motor_rate)
            values["flap_acceleration"].append(
                hessian * motor_rate**2 + jacobian * motor_acceleration
            )
        return {name: np.array(value, dtype=float) for name, value in values.items()}

    def save_state(self) -> tuple[Any, ...]:
        """Returns the state to rewind a coupling trial: the engine's, every FlapDrive's
        actuator state holders', the held actuator forces, the last actuator forces, and
        the next control time.

        :return: A tuple, for restore_state.
        """
        return (
            # The engine: qpos, the reduced velocity, and the time.
            self._dynamics.save_state(),
            # Each FlapDrive's actuator state holders (a saturation's leaky buckets, for
            # one), as one tuple per FlapDrive.
            tuple(
                tuple(
                    holder.save_state() for holder in flap_drive.actuator_state_holders
                )
                for flap_drive in self._flap_drives
            ),
            # The actuator forces held control holds.
            self._held_actuator_forces.copy(),
            # The last actuator forces (for the histories) and the next control tick.
            self._last_actuator_forces.copy(),
            self._next_control_time,
        )

    def restore_state(self, state: tuple[Any, ...]) -> None:
        """Puts back a state save_state returned.

        :param state: The state save_state returned.
        :return: None
        """
        (
            dynamics_state,
            holder_states,
            held_actuator_forces,
            last_actuator_forces,
            next_control_time,
        ) = state
        # The held actuator forces first, so the engine's re-evaluation below uses them
        # in held control.
        self._held_actuator_forces = np.array(held_actuator_forces, dtype=float)
        # The engine next: restoring it re-evaluates at the saved state, which in
        # continuous control calls each actuator once more and so can advance its state
        # holders (a saturation's leaky buckets, for one).
        self._dynamics.set_drive_force_function(self.drive_forces)
        self._dynamics.restore_state(dynamics_state)
        # Then the holders, last, so they end exactly as saved whatever that call did.
        for flap_drive, states in zip(self._flap_drives, holder_states):
            for holder, holder_state in zip(flap_drive.actuator_state_holders, states):
                holder.restore_state(holder_state)
        self._last_actuator_forces = np.array(last_actuator_forces, dtype=float)
        self._next_control_time = float(next_control_time)


def _direction(joints: Any) -> float:
    """Returns a drive's handedness times its gearbox crank hinge's sign: the turn of
    CrankLinkage's crank angle per turn of the MuJoCo joint angle (plus or minus 1).

    The product is d in phi = phi_ref + d * q (docs/MUJOCO_CONVENTIONS.md, "The Exact
    Linkage and the Mechanism Hinges"). The handedness says whether the map from the
    model's flap plane axes to CrankLinkage's is a rotation (+1) or a reflection (-1),
    which the drive's stated side sets. The sign is each hinge's MJCF axis along (+1)
    or against (-1) the gearbox crank hinge's axis; for the gearbox crank itself it is
    always +1 (the model's flap plane axes are built from that same axis), so d is the
    handedness, and the sign stays in the product to follow the documented formula."""
    return float(joints.handedness * joints.signs[0])


def _rotor_inertia(
    robot: robot_description_mod.RobotDescription,
    drive: robot_description_mod.RobotDrive,
) -> float:
    """Returns a drive's rotor body's inertia about its hinge, or 0.0 without one.

    It exists to compare with the FlapDrive's actuator_inertia (which RobotFlapDrives
    warns about if they differ), since the rotor body's is the one the robot moves with.
    """
    if drive.rotor_joint is None:
        return 0.0
    # Pose the model at its reference pose to read the hinge's line in world axes.
    model = robot.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    joint = model.joint(drive.rotor_joint).id
    # The rotor body's inertia about its hinge's line (its center of mass is on the
    # line, so this is its axial inertia).
    return robot_description_mod._inertia_about_axis(
        model,
        data,
        int(model.jnt_bodyid[joint]),
        data.xanchor[joint],
        data.xaxis[joint],
    )


def _wing_flap_inertia(
    robot: robot_description_mod.RobotDescription,
    drive: robot_description_mod.RobotDrive,
) -> float:
    """Returns a drive's wings' inertia about their hinges, summed over each wing's
    bodies (the wing hinge's and, if any, the mirrored wing hinge's subtrees).

    It exists for the FlapDrive's controller when the FlapDrive has no wing_flap_inertia
    of its own: then its feedforward uses the robot's own wings' (the CAD's shapes with
    the overlay's mass sources). Each wing turns about its own hinge at the same rate as
    the flap angle (the mirrored one through a 1:1 gear), so their inertias about their
    hinges add.
    """
    # Pose the model at its reference pose to read each hinge's line in world axes.
    model = robot.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    names = list(drive.joints.joint_names)
    # The wing hinges: the drive's fourth joint, and its fifth if it's the mirrored
    # wing's (the rotor's, if any, comes last).
    wing_joints = [names[3]]
    if len(names) > 4 and names[4] != drive.rotor_joint:
        wing_joints.append(names[4])

    def subtree(body: int) -> list[int]:
        # A body and every body below it.
        children = [
            child
            for child in range(model.nbody)
            if child != body and model.body_parentid[child] == body
        ]
        return [body] + [b for child in children for b in subtree(child)]

    inertia = 0.0
    for joint_name in wing_joints:
        joint = model.joint(joint_name).id
        # Every body the hinge carries (the gear, the leading edge, the membrane): each
        # one's inertia about the hinge's line (its own about its center of mass plus
        # its parallel axis term).
        for body in subtree(int(model.jnt_bodyid[joint])):
            inertia += robot_description_mod._inertia_about_axis(
                model, data, body, data.xanchor[joint], data.xaxis[joint]
            )
    return inertia
