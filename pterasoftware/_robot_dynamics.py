"""Contains the RobotDynamics class, which steps a RobotDescription's MuJoCo model with
every crank linkage exact.

It exists because MuJoCo's own step can't keep a crank linkage closed. The CAD export
closes each linkage's loop with a soft equality constraint, which stretches under load
(about 0.5 mm at full flapping speed with the export's settings), so RobotDescription
removes it, and something must then make every mechanism hinge follow its drive's
gearbox crank exactly. It replaces stage 1's prototype (the ExactLinkageSimulator in
experimental/mujoco_faav/exact_linkage.py), generalized to any number of drives.

The reduced coordinates. The model's joints are the base's free joint and each drive's
mechanism hinges (its MuJoCoCrankLinkageJoints' joint_names). Every mechanism hinge's
angle is a function of its drive's gearbox crank joint angle, so the robot's state is
the base's free joint (its qpos and qvel) and each drive's gearbox crank joint angle and
rate. The reduced velocity is the base's six free joint velocities followed by each
drive's gearbox crank joint rate. The full qvel is the velocity map times it: the base's
rows are the identity, and each drive's column holds its hinges' first derivatives with
respect to its gearbox crank joint angle (its Jacobian). The hinges' accelerations also
have a velocity product term: each hinge's second derivative times its drive's rate
squared (its Hessian term).

Each evaluation. At a qpos with every linkage closed and a reduced velocity, MuJoCo
gives its mass matrix M (mj_fullM) and its smooth generalized forces f (qfrc_smooth: the
applied forces and body wrenches, gravity, and minus the bias forces). With T the
velocity map, b the Hessian term, and a the reduced acceleration, the full acceleration
is T a + b, and the reduced equations of motion are T' M T a = T' (f - M b). The loop
closure torques that hold each linkage together do no work along the mechanism's
motion, so projecting with T' removes them exactly, and M (T a + b) - f is them.

Stepping. Each step is classical RK4 on the reduced state, in the Runge-Kutta-Munthe-
Kaas form for the base's orientation (see _rk4), so it is fourth order. At every stage
each drive's mechanism hinges are set from its gearbox crank angle by joint_angles, so
each linkage is closed at every stage, not only on average.

The held mode. While the base is held (its velocity fixed and its acceleration zero, as
in the prescribed phase), only the drives move. step_held advances them and returns the
wrench the holder applies to the base, so h times it is the step's impulse.

The locked mode. step_locked holds every drive at its angle (its rate and acceleration
zero) while the base flies free, so the robot moves as one rigid body: for gliding with
the wings held, and for checking the engine against a single rigid body's free flight.

The inverse dynamics. held_drive_forces_for returns the force each drive needs, at the
current state with the base held, to give its gearbox crank a given acceleration: T_d'
(M qacc - f) with qacc = T_d a_d + b and f without the drives' own forces. It is the
robot's own version of a FlapDrive's feedforward, with every body's inertia.

Loads. Each drive gets a generalized force along its gearbox crank joint angle, in N*m
(the actuator force of a FlapDrive whose transmission's actuator position is the gearbox
crank angle). It is applied as a joint torque on the drive's rotor hinge, or on its
gearbox crank hinge if it has no rotor, scaled by that hinge's first derivative so its
work is the same, so the stator's reaction lands on the airframe through the hinge.
Body wrenches are held in each body's own axes and applied at its center of mass: at
every evaluation, each one is turned into MuJoCo's world axes by the body's current
orientation. Gravity is the model's (model.opt.gravity, which RobotDescription leaves at
zero).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence

import mujoco
import numpy as np

from . import robot_description as robot_description_mod

# The free joint's number of degrees of freedom: three translational, then three
# rotational.
_BASE_DOF_COUNT = 6


class RobotDynamics:
    """A class used to step a RobotDescription's MuJoCo model with every crank linkage
    exact.

    See this module's docstring for the method.
    """

    __slots__ = (
        "_robot",
        "_model",
        "_data",
        "_base_qpos_indices",
        "_base_dof_indices",
        "_velocity_map",
        "_mass_matrix",
        "_reduced_velocity",
        "_drive_forces",
        "_drive_force_function",
        "_applied_drive_forces",
        "_actuated_positions",
        "_body_wrenches",
        "_reduced_acceleration",
    )

    def __init__(self, robot: robot_description_mod.RobotDescription) -> None:
        """The initialization method.

        It starts at the model's reference pose (every qpos zero but the base's free
        joint, which is at the base body's CAD pose), at rest.

        :param robot: The RobotDescription whose model to step. Its model is copied, so
            changing this one's (for example its gravity) leaves the RobotDescription's
            alone.
        :return: None
        """
        model = copy.copy(robot.model)
        data = mujoco.MjData(model)

        # The base's free joint, and where its position and velocity sit.
        base_id = model.body(robot.base_body).id
        base_joint = int(model.body_jntadr[base_id])
        base_qpos_start = int(model.jnt_qposadr[base_joint])
        base_dof_start = int(model.jnt_dofadr[base_joint])
        self._base_qpos_indices = np.arange(base_qpos_start, base_qpos_start + 7)
        self._base_dof_indices = np.arange(
            base_dof_start, base_dof_start + _BASE_DOF_COUNT
        )

        # Every degree of freedom must be the base's or a drive's mechanism hinge's,
        # since nothing else would keep any other joint where it belongs.
        covered = set(self._base_dof_indices.tolist())
        for drive in robot.drives:
            covered.update(int(index) for index in drive.joints.dof_indices)
        uncovered = sorted(set(range(model.nv)) - covered)
        if uncovered:
            names = [model.joint(int(model.dof_jntid[dof])).name for dof in uncovered]
            raise ValueError(
                "RobotDynamics needs every joint to be the base's free joint or a "
                f"drive's mechanism hinge, but these aren't: {', '.join(names)}. Weld "
                'them in the overlay ("welded_joints").'
            )

        # The velocity map T, which turns the reduced velocity u (the base's six free
        # joint velocities, then each drive's gearbox crank joint rate) into MuJoCo's
        # full qvel: qvel = T u. It has one row per MuJoCo degree of freedom (nv) and
        # one column per reduced coordinate (six plus one per drive).
        #
        # - The base's six columns are the identity on the base's six rows: the base's
        #   qvel is its own reduced velocity.
        # - Each drive's column holds, on its hinges' rows, each hinge's first
        #   derivative with respect to the gearbox crank joint angle (its Jacobian), so
        #   each hinge's rate is that derivative times the crank's rate. The gearbox
        #   crank's own entry is 1, the rotor's is the gear ratio (signed by the rotor's
        #   direction), and the wings' and the link's follow the linkage. Every other
        #   entry is 0.
        #
        # For the FAAV (one drive with six hinges: the gearbox crank, the link's two
        # hinges, the wing, the mirrored wing, and the rotor), T is 12 by 7: the
        # identity in its top left 6 by 6 block, and its last column [0, 0, 0, 0, 0, 0,
        # 1, J_link_1, J_link_2, J_wing, J_mirrored_wing, J_rotor]. The Jacobians change
        # with the crank angle, so the drives' columns are refilled at every evaluation
        # (_prepare). T also works the other way: T' turns generalized forces on every
        # joint into forces along the reduced coordinates (the principle of virtual
        # work), which is how a wing's load reaches the crank.
        reduced_count = _BASE_DOF_COUNT + len(robot.drives)
        velocity_map = np.zeros((model.nv, reduced_count))
        velocity_map[self._base_dof_indices, np.arange(_BASE_DOF_COUNT)] = 1.0

        # Each drive's actuated hinge, as its position in the drive's joint_names: the
        # rotor's if it has one, so the stator's reaction acts on the airframe, and
        # otherwise the gearbox crank's.
        actuated_positions = []
        for drive in robot.drives:
            joint_names = drive.joints.joint_names
            if drive.rotor_joint is not None:
                actuated_positions.append(joint_names.index(drive.rotor_joint))
            else:
                actuated_positions.append(0)

        self._robot = robot
        self._model = model
        self._data = data
        self._velocity_map = velocity_map
        self._mass_matrix = np.zeros((model.nv, model.nv))
        self._reduced_velocity = np.zeros(reduced_count)
        self._drive_forces = np.zeros(len(robot.drives))
        # An optional function of the time and each drive's gearbox crank angle and rate
        # that gives the drive forces at every evaluation (continuous control); while it
        # is None, the held drive forces apply.
        self._drive_force_function: (
            Callable[[float, np.ndarray, np.ndarray], np.ndarray] | None
        ) = None
        # The drive forces the last evaluation applied, whichever their source.
        self._applied_drive_forces = np.zeros(len(robot.drives))
        self._actuated_positions = tuple(actuated_positions)
        self._body_wrenches: list[tuple[int, np.ndarray, np.ndarray]] = []
        self._reduced_acceleration = np.zeros(reduced_count)

        # Start at the reference pose, at rest.
        self.set_state(
            np.array(data.qpos[self._base_qpos_indices], dtype=float),
            np.zeros(_BASE_DOF_COUNT),
            np.zeros(len(robot.drives)),
            np.zeros(len(robot.drives)),
        )

    # --- Immutable: read only properties ---
    @property
    def robot(self) -> robot_description_mod.RobotDescription:
        return self._robot

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    # --- Derived from mutable: read only properties ---
    @property
    def time(self) -> float:
        return float(self._data.time)

    @property
    def base_qpos(self) -> np.ndarray:
        return np.array(self._data.qpos[self._base_qpos_indices], dtype=float)

    @property
    def base_qvel(self) -> np.ndarray:
        return np.array(self._reduced_velocity[:_BASE_DOF_COUNT], dtype=float)

    @property
    def gearbox_crank_joint_angles_rad(self) -> np.ndarray:
        return np.array(
            [
                self._data.qpos[drive.joints.qpos_indices[0]]
                for drive in self._robot.drives
            ],
            dtype=float,
        )

    @property
    def gearbox_crank_joint_rates_rad(self) -> np.ndarray:
        return np.array(self._reduced_velocity[_BASE_DOF_COUNT:], dtype=float)

    @property
    def gearbox_crank_joint_accelerations_rad(self) -> np.ndarray:
        return np.array(self._reduced_acceleration[_BASE_DOF_COUNT:], dtype=float)

    # --- Other methods ---
    def set_state(
        self,
        base_qpos: np.ndarray | Sequence[float],
        base_qvel: np.ndarray | Sequence[float],
        gearbox_crank_joint_angles_rad: np.ndarray | Sequence[float],
        gearbox_crank_joint_rates_rad: np.ndarray | Sequence[float],
    ) -> None:
        """Sets the robot's state, with every mechanism hinge set from its drive's
        gearbox crank.

        :param base_qpos: A (7,) array of floats, the base's free joint qpos: its
            position (in world axes, relative to the world origin), then its scalar
            first orientation quaternion.
        :param base_qvel: A (6,) array of floats, the base's free joint qvel: its linear
            velocity (in world axes), then its angular velocity (in its own axes), in
            meters and radians per second.
        :param gearbox_crank_joint_angles_rad: A (number of drives,) array of floats,
            each drive's gearbox crank joint angle, in radians.
        :param gearbox_crank_joint_rates_rad: A (number of drives,) array of floats,
            each drive's gearbox crank joint rate, in radians per second.
        :return: None
        """
        drive_count = len(self._robot.drives)
        base_qpos = np.asarray(base_qpos, dtype=float)
        base_qvel = np.asarray(base_qvel, dtype=float)
        angles_rad = np.asarray(gearbox_crank_joint_angles_rad, dtype=float)
        rates_rad = np.asarray(gearbox_crank_joint_rates_rad, dtype=float)
        if (
            base_qpos.shape != (7,)
            or base_qvel.shape != (_BASE_DOF_COUNT,)
            or angles_rad.shape != (drive_count,)
            or rates_rad.shape != (drive_count,)
        ):
            raise ValueError(
                "set_state takes a (7,) base_qpos, a (6,) base_qvel, and one gearbox "
                f"crank angle and rate per drive ({drive_count})."
            )
        data = self._data
        data.qpos[self._base_qpos_indices] = base_qpos
        # Each drive's mechanism hinges from its gearbox crank joint angle.
        for drive, angle_rad in zip(self._robot.drives, angles_rad):
            data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
                float(angle_rad)
            )
        self._reduced_velocity = np.concatenate([base_qvel, rates_rad])
        # Evaluate there, at the data's time, which also sets qvel, qacc, and the
        # xfrc_applied.
        self._reduced_acceleration = self._evaluate(
            self._reduced_velocity, float(data.time)
        )

    def set_drive_forces(self, drive_forces: np.ndarray | Sequence[float]) -> None:
        """Sets each drive's generalized force along its gearbox crank joint angle, held
        until it is set again.

        :param drive_forces: A (number of drives,) array of floats, in N*m.
        :return: None
        """
        drive_forces = np.asarray(drive_forces, dtype=float)
        if drive_forces.shape != (len(self._robot.drives),):
            raise ValueError("set_drive_forces takes one force per drive.")
        self._drive_forces = drive_forces.copy()

    def set_drive_force_function(
        self, function: Callable[[float, np.ndarray, np.ndarray], np.ndarray] | None
    ) -> None:
        """Sets a function that gives the drive forces at every evaluation, or None to
        go back to the held drive forces (set_drive_forces).

        It exists for continuous control: a controller evaluated at every RK4 stage, at
        the stage's own time and state, as a FlapDrive's is inside its integrator,
        rather than held over each step.

        :param function: None, or a callable taking the time (s), each drive's gearbox
            crank joint angle (rad), and each drive's gearbox crank joint rate (rad/s),
            the last two as (number of drives,) ndarrays, and returning each drive's
            generalized force along its gearbox crank joint angle (N*m) as a (number of
            drives,) array.
        :return: None
        """
        self._drive_force_function = function

    @property
    def applied_drive_forces(self) -> np.ndarray:
        """The drive forces (N*m, along each gearbox crank joint angle) that the last
        evaluation applied, from the held forces or the drive force function."""
        return np.array(self._applied_drive_forces, dtype=float)

    def set_body_wrenches(
        self, body_wrenches: dict[str, tuple[np.ndarray, np.ndarray]]
    ) -> None:
        """Sets the wrenches on bodies, each held in the body's own axes and applied at
        its center of mass until they are set again (replacing every earlier one).

        :param body_wrenches: For each body's name, its force (in N) and its moment
            about its center of mass (in N*m), each a (3,) array of floats in the body's
            own axes.
        :return: None
        """
        wrenches = []
        for name, (force_body, moment_body) in body_wrenches.items():
            body = self._model.body(name)
            force_body = np.array(force_body, dtype=float)
            moment_body = np.array(moment_body, dtype=float)
            if force_body.shape != (3,) or moment_body.shape != (3,):
                raise ValueError(
                    f'The wrench on "{name}" must be a (3,) force and a (3,) moment.'
                )
            wrenches.append((int(body.id), force_body, moment_body))
        self._body_wrenches = wrenches

    def save_state(self) -> np.ndarray:
        """Returns the robot's state (qpos, the reduced velocity, and the time), for
        restore_state.

        :return: A 1D ndarray of floats.
        """
        return np.concatenate(
            [self._data.qpos, self._reduced_velocity, [self._data.time]]
        )

    def restore_state(self, state: np.ndarray) -> None:
        """Puts back a state save_state returned.

        The loads (the drive forces and the body wrenches) aren't part of it.

        :param state: The state save_state returned.
        :return: None
        """
        nq = self._model.nq
        self._data.qpos[:] = state[:nq]
        self._reduced_velocity = np.array(state[nq:-1], dtype=float)
        self._data.time = float(state[-1])
        self._reduced_acceleration = self._evaluate(
            self._reduced_velocity, float(self._data.time)
        )

    def step(self, h: float) -> None:
        """Advances the robot by one step of length h with RK4 on the reduced state, the
        loads held.

        :param h: The step's length, in seconds.
        :return: None
        """
        self._rk4(h, mode="free")

    def step_held(self, h: float) -> np.ndarray:
        """Advances the drives by one step of length h with the base held (its velocity
        fixed and its acceleration zero), with RK4, the loads held.

        :param h: The step's length, in seconds.
        :return: A (6,) ndarray of floats, the RK4 weighted mean over the step of the
            wrench the holder applies to the base, as the free joint's generalized
            forces: the force (in world axes, in N), then the moment about the base
            body's origin (in the base's own axes, in N*m). h times it is the step's
            impulse.
        """
        wrench = self._rk4(h, mode="held")
        assert wrench is not None
        return wrench

    def step_locked(self, h: float) -> None:
        """Advances the base by one step of length h with every drive locked (each
        gearbox crank held at its angle, its rate and acceleration zero), with RK4, the
        loads held.

        With the drives locked the robot is one rigid body, so this is the free flight
        of that body: it exists for gliding with the wings held, and to check the engine
        against a single rigid body's free flight.

        :param h: The step's length, in seconds.
        :return: None
        """
        # A locked drive can't be turning: its rate must already be zero.
        if np.any(self._reduced_velocity[_BASE_DOF_COUNT:] != 0.0):
            raise ValueError(
                "step_locked needs every drive's gearbox crank rate to be zero; set it "
                "with set_state."
            )
        self._rk4(h, mode="locked")

    def held_drive_forces_for(
        self, gearbox_crank_joint_accelerations_rad: np.ndarray | Sequence[float]
    ) -> np.ndarray:
        """Returns the force each drive needs, at the current state with the base held,
        to give its gearbox crank the given acceleration: the robot's inverse dynamics.

        It exists for a controller's feedforward from the robot's own model (every
        body's inertia, the body wrenches, and gravity), and to check the engine against
        a FlapDrive's inverse dynamics. It changes nothing about the state.

        :param gearbox_crank_joint_accelerations_rad: A (number of drives,) array of
            floats, each drive's gearbox crank joint acceleration, in radians per second
            squared.
        :return: A (number of drives,) ndarray of floats, each drive's generalized force
            along its gearbox crank joint angle (as set_drive_forces takes), in N*m.
        """
        drive_count = len(self._robot.drives)
        accelerations = np.asarray(gearbox_crank_joint_accelerations_rad, dtype=float)
        if accelerations.shape != (drive_count,):
            raise ValueError(
                "held_drive_forces_for takes one gearbox crank acceleration per drive."
            )
        # The forces on every joint without the drives' own: evaluate with the drive
        # forces zeroed, so qfrc_smooth holds only the body wrenches, gravity, and the
        # Coriolis and centrifugal terms.
        drive_forces = self._drive_forces
        drive_force_function = self._drive_force_function
        self._drive_forces = np.zeros(drive_count)
        self._drive_force_function = None
        time = float(self._data.time)
        try:
            # With the base held its velocity is still the state's, but its acceleration
            # is zero, so only the drives' columns of T carry acceleration.
            hessian_term = self._prepare(self._reduced_velocity, time)
            drive_map = self._velocity_map[:, _BASE_DOF_COUNT:]
            mass_matrix = self._mass_matrix
            smooth_forces = self._data.qfrc_smooth
            # The full acceleration the given crank accelerations make, qacc = T_d a_d +
            # b, and the equation T_d' (M qacc - f) = the drives' forces: the drives'
            # force, mapped onto every joint and back by T_d', is the drives' force
            # itself (see _prepare), and the loop closure torques drop out.
            qacc = drive_map @ accelerations + hessian_term
            forces = drive_map.T @ (mass_matrix @ qacc - smooth_forces)
        finally:
            # Put the drive forces (and the function) back, and the data's forces with
            # them.
            self._drive_forces = drive_forces
            self._drive_force_function = drive_force_function
            self._prepare(self._reduced_velocity, time)
        return np.asarray(forces, dtype=float)

    def _rk4(self, h: float, mode: str) -> np.ndarray | None:
        """Advances one step of length h with classical RK4 on the reduced state, in
        the Runge-Kutta-Munthe-Kaas form for the base's orientation.

        The positions integrated are the base's position (in world axes), a rotation
        vector (in the base's axes at the step's start) that turns the base from its
        orientation at the step's start, and each drive's gearbox crank joint angle;
        each stage builds its qpos from them, with the mechanism hinges set from the
        gearbox cranks. The rotation vector's rate isn't the base's angular velocity
        but its inverse right Jacobian times it, theta' = omega + theta x omega / 2 +
        theta x (theta x omega) / 12 (to the order RK4 needs). Advancing the orientation
        by the stages' mean angular velocity instead (mj_integratePos) drops the terms
        where rotations don't commute, which made the step second order.

        :param h: The step's length, in seconds.
        :param mode: "free" (everything moves), "held" (the base's acceleration zero),
            or "locked" (every drive's acceleration zero).
        :return: With "held", the RK4 weighted mean of the holder's wrench (see
            step_held), and otherwise None.
        """
        held = mode == "held"
        # The evaluation for the mode: the reduced acceleration at a stage.
        evaluate = self._evaluate_locked if mode == "locked" else self._evaluate
        data = self._data
        drives = self._robot.drives
        base = self._base_qpos_indices
        # The state at the step's start: the whole qpos (copied, since the stages
        # overwrite data.qpos), the base's orientation and position, each drive's
        # gearbox crank joint angle, and the reduced velocity.
        qpos0 = data.qpos.copy()
        quat0_wxyz = qpos0[base[3:]].copy()
        position0 = qpos0[base[:3]].copy()
        angles0_rad = np.array(
            [qpos0[drive.joints.qpos_indices[0]] for drive in drives], dtype=float
        )
        velocity0 = self._reduced_velocity.copy()
        # The step's start time, for each stage's own time (the drive force function's).
        time0 = float(data.time)

        def stage_qpos(
            position: np.ndarray, rotation: np.ndarray, angles_rad: np.ndarray
        ) -> np.ndarray:
            # The base's position, its orientation turned from the step's start by the
            # rotation vector (in its own axes), and the closed linkages.
            qpos = qpos0.copy()
            qpos[base[:3]] = position
            quat_wxyz = quat0_wxyz.copy()
            mujoco.mju_quatIntegrate(quat_wxyz, rotation, 1.0)
            qpos[base[3:]] = quat_wxyz
            for drive, angle_rad in zip(drives, angles_rad):
                qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
                    float(angle_rad)
                )
            return np.asarray(qpos, dtype=float)

        def rates(
            rotation: np.ndarray, velocity: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # The position's rate (the base's linear velocity), the rotation vector's
            # rate (its inverse right Jacobian times the angular velocity), and the
            # gearbox cranks' rates.
            omega = velocity[3:_BASE_DOF_COUNT]
            half_turn = np.cross(rotation, omega)
            rotation_rate = (
                omega + 0.5 * half_turn + np.cross(rotation, half_turn) / 12.0
            )
            return (
                velocity[:3].copy(),
                rotation_rate,
                velocity[_BASE_DOF_COUNT:].copy(),
            )

        # The four stages. Classical RK4 evaluates the rates at the step's start, twice
        # at its middle (each from the previous stage's rates), and at its end, and
        # weights them 1, 2, 2, 1.
        fractions = (0.0, 0.5, 0.5, 1.0)
        weights = (1.0, 2.0, 2.0, 1.0)
        stage_rates: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        accelerations: list[np.ndarray] = []
        wrenches: list[np.ndarray] = []
        for stage, fraction in enumerate(fractions):
            # The first stage is the step's start: no rotation yet.
            position = position0
            rotation = np.zeros(3)
            angles_rad = angles0_rad
            velocity = velocity0
            if stage > 0:
                # Later stages move from the start by this fraction of the step at the
                # previous stage's rates.
                position_rate, rotation_rate, angle_rates = stage_rates[-1]
                position = position0 + fraction * h * position_rate
                rotation = fraction * h * rotation_rate
                angles_rad = angles0_rad + fraction * h * angle_rates
                velocity = velocity0 + fraction * h * accelerations[-1]
            # Pose the model there, with every linkage closed, and get the reduced
            # acceleration (and, held, the holder's wrench).
            data.qpos[:] = stage_qpos(position, rotation, angles_rad)
            if held:
                acceleration, wrench = self._evaluate_held(
                    velocity, time0 + fraction * h
                )
                wrenches.append(wrench)
            else:
                acceleration = evaluate(velocity, time0 + fraction * h)
            accelerations.append(acceleration)
            stage_rates.append(rates(rotation, velocity))

        # The step: RK4's weighted means of the stages' rates.
        def mean(values: list[np.ndarray]) -> np.ndarray:
            return np.asarray(
                sum(w * v for w, v in zip(weights, values)) / 6.0, dtype=float
            )

        # The step's end: each position from the start by the step times its weighted
        # mean rate (the orientation by the rotation vector's), the linkages closed
        # there, and the reduced velocity by the step times the mean acceleration.
        data.qpos[:] = stage_qpos(
            position0 + h * mean([r[0] for r in stage_rates]),
            h * mean([r[1] for r in stage_rates]),
            angles0_rad + h * mean([r[2] for r in stage_rates]),
        )
        self._reduced_velocity = velocity0 + h * mean(accelerations)
        # Evaluate at the new state, so qvel, qacc, and the xfrc_applied are its.
        if held:
            self._reduced_acceleration, _ = self._evaluate_held(
                self._reduced_velocity, time0 + h
            )
        else:
            self._reduced_acceleration = evaluate(self._reduced_velocity, time0 + h)
        data.time = time0 + h
        return mean(wrenches) if held else None

    def _prepare(self, reduced_velocity: np.ndarray, time: float) -> np.ndarray:
        """At the data's qpos (with every linkage closed) and a reduced velocity, fills
        the velocity map, sets qvel, the drive forces, and the body wrenches, and runs
        MuJoCo's forward dynamics up to its smooth forces.

        :param reduced_velocity: The reduced velocity.
        :param time: The time of the evaluation (s), which the drive force function
            gets.
        :return: The Hessian term (each mechanism hinge's second derivative times its
            drive's rate squared, zero for the base), a (nv,) ndarray of floats.
        """
        model, data = self._model, self._data
        velocity_map = self._velocity_map
        # b, the part of qacc the crank's acceleration doesn't give: zero for the base.
        hessian_term = np.zeros(model.nv)
        # The drives' forces are rewritten below, so clear the last evaluation's.
        data.qfrc_applied[:] = 0.0
        # The drive forces for this evaluation: the function's at this time and state
        # (continuous control), or the held ones.
        drive_count = len(self._robot.drives)
        if self._drive_force_function is not None:
            crank_angles = np.array(
                [
                    data.qpos[drive.joints.qpos_indices[0]]
                    for drive in self._robot.drives
                ],
                dtype=float,
            )
            crank_rates = np.array(reduced_velocity[_BASE_DOF_COUNT:], dtype=float)
            drive_forces = np.asarray(
                self._drive_force_function(time, crank_angles, crank_rates), dtype=float
            )
            if drive_forces.shape != (drive_count,) or not np.all(
                np.isfinite(drive_forces)
            ):
                raise ValueError(
                    "The drive force function must return one finite force per drive."
                )
        else:
            drive_forces = self._drive_forces
        self._applied_drive_forces = np.array(drive_forces, dtype=float)
        for position, drive in enumerate(self._robot.drives):
            # This drive's hinges (where their velocities sit in qvel), and their first
            # and second derivatives with respect to its gearbox crank joint angle, at
            # that angle (MuJoCoCrankLinkageJoints, from CrankLinkage's analytical
            # derivatives).
            dofs = drive.joints.dof_indices
            jacobian, hessian = drive.joints.jacobian_and_hessian(
                float(data.qpos[drive.joints.qpos_indices[0]])
            )
            # Refill the drive's column of T with the Jacobians at this angle.
            column = _BASE_DOF_COUNT + position
            velocity_map[dofs, column] = jacobian
            # Each hinge's acceleration is J times the crank's acceleration plus H times
            # the crank's rate squared (the chain rule twice); b is the second part.
            rate = reduced_velocity[column]
            hessian_term[dofs] = hessian * rate**2
            # The drive's force as a torque on its actuated hinge, divided by that
            # hinge's first derivative so its work along the gearbox crank is the force
            # times the gearbox crank's motion.
            actuated = self._actuated_positions[position]
            data.qfrc_applied[dofs[actuated]] = (
                drive_forces[position] / jacobian[actuated]
            )
        # Every joint's velocity from the reduced one: qvel = T u, so each hinge's rate
        # is exactly its Jacobian times its crank's rate.
        data.qvel[:] = velocity_map @ reduced_velocity
        # The positions and velocities' quantities (the orientations, the mass matrix,
        # and the bias forces), then the body wrenches in world axes from the bodies'
        # current orientations, then the smooth forces.
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        data.xfrc_applied[:] = 0.0
        for body, force_body, moment_body in self._body_wrenches:
            orientation = data.xmat[body].reshape(3, 3)
            data.xfrc_applied[body, :3] = orientation @ force_body
            data.xfrc_applied[body, 3:] = orientation @ moment_body
        mujoco.mj_fwdActuation(model, data)
        mujoco.mj_fwdAcceleration(model, data)
        mujoco.mj_fullM(model, data, self._mass_matrix)
        return hessian_term

    def _evaluate(self, reduced_velocity: np.ndarray, time: float) -> np.ndarray:
        """Returns the reduced acceleration at the data's qpos and a reduced velocity,
        and sets qvel and qacc there.

        :param reduced_velocity: The reduced velocity.
        :param time: The time of the evaluation (s), which the drive force function
            gets.
        :return: The reduced acceleration.
        """
        hessian_term = self._prepare(reduced_velocity, time)
        velocity_map = self._velocity_map
        # M, the mass matrix of every body as if every joint were free (nv by nv).
        mass_matrix = self._mass_matrix
        # f, every joint's generalized force: the drives' torques, the body wrenches
        # mapped through each body's Jacobian, gravity, and minus the Coriolis and
        # centrifugal terms (MuJoCo's qfrc_smooth).
        smooth_forces = self._data.qfrc_smooth
        # MuJoCo's equation M qacc = f + (the loop closure torques), with qacc = T a +
        # b, multiplied by T': the closure torques do no work along the mechanism's
        # motion (T' times them is zero), so they drop out, leaving T' M T a = T' (f - M
        # b), a (6 + drives) square system for a. T' M T is the robot's mass matrix in
        # the reduced coordinates (every body's inertia, as felt along each coordinate).
        acceleration = np.linalg.solve(
            velocity_map.T @ mass_matrix @ velocity_map,
            velocity_map.T @ (smooth_forces - mass_matrix @ hessian_term),
        )
        # The full qacc, for anything that reads MuJoCo's data (the sensors, for one).
        self._data.qacc[:] = velocity_map @ acceleration + hessian_term
        return np.asarray(acceleration, dtype=float)

    def _evaluate_locked(self, reduced_velocity: np.ndarray, time: float) -> np.ndarray:
        """Returns the reduced acceleration with every drive locked (its acceleration
        zero) at the data's qpos and a reduced velocity whose drive rates are zero, and
        sets qvel and qacc there.

        :param reduced_velocity: The reduced velocity, its drive rates zero.
        :param time: The time of the evaluation (s), which the drive force function
            gets.
        :return: The reduced acceleration (zero for the drives).
        """
        # With the drives' rates zero, the Hessian term is zero too.
        hessian_term = self._prepare(reduced_velocity, time)
        mass_matrix = self._mass_matrix
        smooth_forces = self._data.qfrc_smooth
        # Only the base's columns of T (the identity on the base's rows): the base's
        # rows of M qacc = f with the mechanism's accelerations zero, which is the
        # locked robot's rigid body equation of motion. The locks' torques drop out with
        # the projection, as the loop closure torques do.
        base_map = self._velocity_map[:, :_BASE_DOF_COUNT]
        base_acceleration = np.linalg.solve(
            base_map.T @ mass_matrix @ base_map,
            base_map.T @ (smooth_forces - mass_matrix @ hessian_term),
        )
        # The full qacc (only the base's rows move) and the reduced acceleration.
        self._data.qacc[:] = base_map @ base_acceleration + hessian_term
        drive_count = len(self._robot.drives)
        return np.concatenate([base_acceleration, np.zeros(drive_count)])

    def _evaluate_held(
        self, reduced_velocity: np.ndarray, time: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns the reduced acceleration with the base held (its acceleration zero)
        at the data's qpos and a reduced velocity, and the holder's wrench, and sets
        qvel and qacc there.

        :param reduced_velocity: The reduced velocity.
        :param time: The time of the evaluation (s), which the drive force function
            gets.
        :return: The reduced acceleration (zero for the base), and the holder's wrench,
            a (6,) ndarray of floats (see step_held).
        """
        hessian_term = self._prepare(reduced_velocity, time)
        mass_matrix = self._mass_matrix
        smooth_forces = self._data.qfrc_smooth
        # Only the drives' columns: T_d' M (T_d a_d + b) = T_d' f, the base's
        # acceleration zero.
        drive_map = self._velocity_map[:, _BASE_DOF_COUNT:]
        drive_acceleration = np.linalg.solve(
            drive_map.T @ mass_matrix @ drive_map,
            drive_map.T @ (smooth_forces - mass_matrix @ hessian_term),
        )
        qacc = drive_map @ drive_acceleration + hessian_term
        self._data.qacc[:] = qacc
        # The holder's wrench: the base's rows of M qacc - f, the generalized force the
        # base needs to keep its acceleration zero.
        wrench = (mass_matrix @ qacc - smooth_forces)[self._base_dof_indices]
        acceleration = np.concatenate([np.zeros(_BASE_DOF_COUNT), drive_acceleration])
        return acceleration, np.asarray(wrench, dtype=float)
