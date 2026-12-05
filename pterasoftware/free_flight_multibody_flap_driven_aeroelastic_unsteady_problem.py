"""Contains the FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem class.

**Contains the following classes:**

FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem: A subclass of
FreeFlightFlapDrivenAeroelasticUnsteadyProblem whose rigid body is a robot's multibody
MuJoCo model (a RobotDescription), not one rigid body.

**Contains the following functions:**

None
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

import mujoco
import numpy as np

from . import (
    _mujoco_model,
    _robot_dynamics,
    _robot_flap_drives,
    _robot_loads,
    _robot_world,
    _transformations,
)
from . import approximations as approximations_mod
from . import flap_drive as flap_drive_mod
from . import flap_driven_aeroelastic_unsteady_problem as flap_problem_mod
from . import (
    free_flight_flap_driven_aeroelastic_unsteady_problem as free_flight_flap_problem_mod,
)
from . import geometry
from . import operating_point as operating_point_mod
from . import robot_description as robot_description_mod
from . import run_checks as run_checks_mod
from .movements import flap_driven_aeroelastic_wing_movement as flap_wing_movement_mod
from .movements import free_flight_movement as free_flight_movement_mod

if TYPE_CHECKING:
    from . import _loads_arrays
    from ._coupled_unsteady_ring_vortex_lattice_method import (
        CoupledUnsteadyRingVortexLatticeMethodSolver,
    )

# The default longest MuJoCo step, in seconds. Each Ptera Software time step is split
# into the fewest equal MuJoCo steps no longer than it. Stage 1 of the robot model plan
# measured RK4 at 1 ms within 7e-8 deg of a 25 us reference on the FAAV, but the FAAV's
# controller gains (a rate gain of 0.01 N*m*s/rad on a 1.089e-6 kg*m^2 rotor) make its
# motor loop too stiff for RK4 above about 0.3 ms, so the default is 0.25 ms.
_DEFAULT_MUJOCO_STEP_S = 2.5e-4


class FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem(
    free_flight_flap_problem_mod.FreeFlightFlapDrivenAeroelasticUnsteadyProblem
):
    """A subclass of FreeFlightFlapDrivenAeroelasticUnsteadyProblem whose rigid body is
    a robot's multibody MuJoCo model (a RobotDescription), not one rigid body.

    BETA: the robot model's coupling (stage 3, option L, of the robot model plan).

    The robot's bodies (the airframe, each drive's rotor, linkage, and wings) move in
    one MuJoCo integration with every crank linkage exact (RobotDynamics), the drives'
    controllers and actuators run against it (RobotFlapDrives), each Wing's aerodynamic
    loads act on its own body (RobotLoads), and the state crosses between Earth axes and
    MuJoCo's z up world in one place (RobotWorld). So the airframe feels what the one
    rigid body model leaves out: the motors' reaction torques, the rotors' gyroscopic
    torques, the wings' inertial loads, the moving mass distribution, and each wing's
    own weight.

    **The order of one time step (option L, with a seed pass):**

    The solver solves time step s, then calls initialize_next_problem(solver, s):

    - The seed pass (in place of the FlapDrives' own integration): from the robot's
    state at s, one pass of MuJoCo steps over the interval with step s's loads held   as
    body wrenches, the controllers' feedforward given step s's fluid torque. Its   crank
    angles at s + 1 are each drive's Wings' flap angle there, and its hinge
    accelerations over the interval force the torsional springs, as the FlapDrives' own
    integration does in the parent. The robot is then put back to its state at   s.

    - The torsional springs and the next Airplane, unchanged: built at the seed pass's
    flap angles.

    - The body: in the prescribed phase, one pass with the airframe held (its velocity
    fixed and its acceleration zero, so it coasts, while the wings still feel the
    fluid); in the free flight phase, the parent's strongly coupled sub-iteration, each
    trial restoring the robot (and the controllers' state) and running the full pass
    (the airframe and the drives) under the trial's loads. The accepted pass is the
    robot's state at s + 1, crank angles included.

    The accepted pass's crank angles can differ a little from the seed pass's, which
    built the geometry, since the trials change the airframe's motion. The difference is
    kept, per drive, in seed_crank_angle_differences_rad. Strongly coupling the flap
    (option S, stage 4 of the plan) puts the crank's state in the trials and removes it.

    **The loads:** each Wing's force and moment, from the step's loads, go to its robot
    body (wing_bodies), moved to that body's center of mass and turned into its axes
    with the robot posed at the flap angles the step's geometry was built at
    (RobotLoads), and held in the body's axes over the pass. Wings with no robot body
    (the tail, for one) and external_loads_fn's loads go to the base body. Gravity is
    MuJoCo's, set from the OperatingPoint's g_E through RobotWorld, so it acts on every
    body. For the first step_discards time steps the aerodynamic loads are withheld, as
    the parent withholds the fluid torque from the FlapDrives.

    **What the problem takes from the robot:** the mass and the inertia (the robot's
    whole mass, and its inertia about CgP1 in body axes with every drive's wings level).
    The Airplane's weight must still equal the mass times |g_E|. The Airplane's Wings
    must sit on the robot's (check_wing_geometry warns at the first time step), with
    each symmetric Wing's plane of symmetry at the robot's centerline, which isn't
    through CgP1 when the masses aren't symmetric.

    **The histories:** the flap histories are filled from the robot (RobotFlapDrives'
    samples at each time step), except flap_transmission_torques, which the robot has no
    single value for (its linkage's loads are inside MuJoCo), so it holds NaN.
    """

    __slots__ = (
        "_robot",
        "_wing_bodies",
        "_robot_world",
        "_robot_loads",
        "_robot_flap_drives",
        "_mujoco_steps_per_time_step",
        "_geometry_crank_angles_rad",
        "seed_crank_angle_differences_rad",
        "_pose_data",
        "_mujoco_step_limits_s",
    )

    def __init__(
        self,
        movement: free_flight_movement_mod.FreeFlightAeroelasticMovement,
        robot: robot_description_mod.RobotDescription,
        wing_bodies: Sequence[str | None],
        flap_drives: Sequence[flap_drive_mod.FlapDrive],
        wing_density: float,
        spring_constant_rad: float,
        damping_constant_rad: float,
        external_loads_fn: (
            Callable[
                [
                    operating_point_mod.OperatingPoint,
                    geometry.airplane.Airplane,
                ],
                tuple[np.ndarray, np.ndarray],
            ]
            | None
        ) = None,
        k_max: int = 20,
        step_discards: int = 5,
        use_analytical_spring_solver: bool | np.bool = True,
        approximations: approximations_mod.Approximations | None = None,
        mujoco_step_s: float = _DEFAULT_MUJOCO_STEP_S,
        control_period_s: float | None = None,
        run_checks: run_checks_mod.RunChecks | None = None,
    ) -> None:
        """The initialization method.

        See FreeFlightFlapDrivenAeroelasticUnsteadyProblem's initialization method for
        the parameters that share its names. It has no mass, I_BP1_CgP1, integrator,
        extra_xml, or mujoco_assets: the robot gives the mass and inertia, and its
        integrator is RobotDynamics' RK4.

        :param movement: See FreeFlightFlapDrivenAeroelasticUnsteadyProblem.
        :param robot: The RobotDescription whose model is the vehicle.
        :param wing_bodies: For each of the first Airplane's Wings, in order, the robot
            body that carries its loads (a drive's wing's root body, as
            RobotDrive.wing_root_bodies gives it), or None for the base body (a Wing no
            drive flaps, such as a tail).
        :param flap_drives: One FlapDrive per robot drive, in the robot's drive order
            (see RobotFlapDrives). Each one's Wings must be on its own drive's wing
            bodies.
        :param wing_density: See FreeFlightFlapDrivenAeroelasticUnsteadyProblem.
        :param spring_constant_rad: See FreeFlightFlapDrivenAeroelasticUnsteadyProblem.
        :param damping_constant_rad: See FreeFlightFlapDrivenAeroelasticUnsteadyProblem.
        :param external_loads_fn: See FreeFlightFlapDrivenAeroelasticUnsteadyProblem.
            Its loads act on the base body. The default is None.
        :param k_max: See FreeFlightFlapDrivenAeroelasticUnsteadyProblem. The default is
            20.
        :param step_discards: See FreeFlightFlapDrivenAeroelasticUnsteadyProblem. The
            default is 5.
        :param use_analytical_spring_solver: See
            FreeFlightFlapDrivenAeroelasticUnsteadyProblem. The default is True.
        :param approximations: See FreeFlightFlapDrivenAeroelasticUnsteadyProblem. The
            default is None.
        :param mujoco_step_s: The longest MuJoCo step, in seconds: each time step is
            split into the fewest equal MuJoCo steps no longer than it. It must be under
            each drive's stability limit (mujoco_step_limits_s), or the run warns. The
            default is 2.5e-4.
        :param control_period_s: The controllers' period, in seconds, or None for
            continuous control (see RobotFlapDrives). The default is None.
        :param run_checks: See FreeFlightFlapDrivenAeroelasticUnsteadyProblem. The
            default is None, which uses the measured thresholds.
        :return: None
        """
        if not isinstance(robot, robot_description_mod.RobotDescription):
            raise TypeError("robot must be a RobotDescription.")
        if isinstance(mujoco_step_s, bool) or not (
            isinstance(mujoco_step_s, (int, float))
            and math.isfinite(mujoco_step_s)
            and mujoco_step_s > 0.0
        ):
            raise ValueError("mujoco_step_s must be a positive number.")

        # The robot's mass and its inertia about CgP1 in body axes, with every drive's
        # wings level, for the parent (its weight check and its sub-iteration's
        # weighting).
        mass, I_BP1_CgP1 = _robot_mass_properties(robot)

        super().__init__(
            movement=movement,
            wing_density=wing_density,
            spring_constant_rad=spring_constant_rad,
            damping_constant_rad=damping_constant_rad,
            mass=mass,
            I_BP1_CgP1=I_BP1_CgP1,
            flap_drives=flap_drives,
            external_loads_fn=external_loads_fn,
            k_max=k_max,
            step_discards=step_discards,
            use_analytical_spring_solver=use_analytical_spring_solver,
            approximations=approximations,
            run_checks=run_checks,
        )

        # The parent seeds each transmission torque history with its FlapDrive model's
        # value at the start, which the robot has no single value for (its linkage's
        # loads are inside MuJoCo), so it holds NaN from the start, as every later entry
        # does.
        for history in self.flap_transmission_torques:
            history[0] = float("nan")

        # The Wings' robot bodies: one per Wing of the first Airplane, each a body of
        # the robot or None.
        first_airplane = self.get_steady_problem(0).airplanes[0]
        wing_bodies = tuple(wing_bodies)
        if len(wing_bodies) != len(first_airplane.wings):
            raise ValueError(
                f"wing_bodies has {len(wing_bodies)} entries, but the first Airplane "
                f"has {len(first_airplane.wings)} Wings."
            )
        # Each FlapDrive's Wings must be on its own robot drive's wings.
        for position, (flap_drive, drive) in enumerate(
            zip(self.flap_drives, robot.drives)
        ):
            drive_bodies = set(drive.wing_root_bodies.values())
            for wing_index in flap_drive.wing_indices:
                if wing_bodies[wing_index] not in drive_bodies:
                    raise ValueError(
                        f"Wing {wing_index} belongs to flap_drives[{position}], so its "
                        f'wing body must be one of the robot drive "{drive.name}"\'s '
                        f"wing root bodies {sorted(drive_bodies)}, not "
                        f"{wing_bodies[wing_index]!r}."
                    )

        # The robot's engine, its drives, its loads (the Wings' bodies, then the base
        # body for the external loads), and its world map, with MuJoCo's gravity set
        # from the run's g_E.
        dynamics = _robot_dynamics.RobotDynamics(robot)
        world = _robot_world.RobotWorld(robot)
        initial_operating_point = self.get_steady_problem(0).operating_point
        world.set_gravity(dynamics.model, initial_operating_point.g_E)
        loads = _robot_loads.RobotLoads(robot, list(wing_bodies) + [None])
        robot_flap_drives = _robot_flap_drives.RobotFlapDrives(
            dynamics, self.flap_drives, control_period_s
        )

        self._robot = robot
        self._wing_bodies = wing_bodies
        self._robot_world = world
        self._robot_loads = loads
        self._robot_flap_drives = robot_flap_drives
        # The MuJoCo steps per time step: the fewest equal steps no longer than
        # mujoco_step_s (the small allowance keeps an exact multiple from rounding up).
        self._mujoco_steps_per_time_step = max(
            1, math.ceil(self.delta_time / float(mujoco_step_s) - 1e-9)
        )
        # A scratch MjData on the engine's model, for posing the robot at a time step's
        # flap angles to find its body wrenches.
        self._pose_data = mujoco.MjData(dynamics.model)
        self.seed_crank_angle_differences_rad: list[list[float]] = [
            [] for _ in robot.drives
        ]

        # The robot's start: the initial OperatingPoint's state (CgP1's position and
        # velocity, the body axes' orientation and angular velocity), through the map,
        # and each drive's motor at its FlapDrive's initial state
        # (RobotFlapDrives.start, as the parent starts each FlapDrive).
        R_pas_BP1_to_E = initial_operating_point.T_pas_BP1_CgP1_to_E_CgP1[:3, :3]
        # CgP1's velocity in Earth axes: the freestream's opposite, turned from geometry
        # axes into Earth axes (as the parent's MuJoCoModel takes it).
        velocity_E__E = -_transformations.apply_T_to_vectors(
            initial_operating_point.T_pas_GP1_CgP1_to_E_CgP1,
            initial_operating_point.vInf_GP1__E,
            is_position=False,
        )
        base_qpos, base_qvel = world.base_state(
            initial_operating_point.CgP1_E_Eo,
            R_pas_BP1_to_E,
            velocity_E__E,
            np.deg2rad(initial_operating_point.omegas_BP1__E),
        )
        robot_flap_drives.set_operating_points(
            [initial_operating_point] * len(robot.drives)
        )
        robot_flap_drives.start(0.0, base_qpos, base_qvel)

        # Each drive's stability limit on the MuJoCo step, with continuous control (a
        # control period holds the controller's force between updates, so RK4 doesn't
        # integrate the loop's stiffness, and this check doesn't apply). Probe the
        # controller's gains at the start state, take the rotor body's inertia as the
        # inertia the motor drives (conservative: through the stroke the wings and the
        # linkage add their reflected inertia, but near the stroke's ends, where
        # dtheta/dphi goes to zero, the motor drives little more than its rotor), and
        # find the longest step RK4 keeps the linearized loop stable at.
        step_s = self.delta_time / self._mujoco_steps_per_time_step
        limits_s = []
        for position, (flap_drive, drive) in enumerate(
            zip(self.flap_drives, robot.drives)
        ):
            if control_period_s is not None:
                limits_s.append(math.inf)
                continue
            position_gain, rate_gain = robot_flap_drives.motor_loop_gains(position)
            motor_inertia = _robot_flap_drives._rotor_inertia(robot, drive)
            if motor_inertia <= 0.0:
                # Without a rotor body, the FlapDrive's own actuator inertia.
                motor_inertia = flap_drive.actuator_inertia
            limit_s = _rk4_stable_step_s(motor_inertia, position_gain, rate_gain)
            limits_s.append(limit_s)
            if step_s > limit_s:
                warnings.warn(
                    f"The MuJoCo step ({step_s * 1e3:.4g} ms) is above the longest "
                    f"step at which RK4 keeps flap_drives[{position}]'s motor loop "
                    f"stable ({limit_s * 1e3:.4g} ms: a position gain of "
                    f"{position_gain:.4g} N*m/rad and a rate gain of {rate_gain:.4g} "
                    f"N*m*s/rad on {motor_inertia:.4g} kg*m^2), so the motor's command "
                    "would oscillate and the run would be wrong. Set mujoco_step_s "
                    f"below {limit_s:.3g} s.",
                    stacklevel=2,
                )
        self._mujoco_step_limits_s = tuple(limits_s)
        # The crank angles each time step's geometry is built at: the start's for the
        # first time step.
        self._geometry_crank_angles_rad: list[np.ndarray] = [
            dynamics.gearbox_crank_joint_angles_rad
        ]

        # Check the first time step's Wings against the robot's (warns past 1 mm or 0.5
        # deg). On the array path the first Airplane is built from its step parameters
        # here, as its SteadyProblem is.
        self._check_wing_geometry(first_airplane, 0)

    # --- Immutable: read only properties ---
    @property
    def robot(self) -> robot_description_mod.RobotDescription:
        return self._robot

    @property
    def wing_bodies(self) -> tuple[str | None, ...]:
        return self._wing_bodies

    @property
    def mujoco_steps_per_time_step(self) -> int:
        return self._mujoco_steps_per_time_step

    @property
    def mujoco_step_limits_s(self) -> tuple[float, ...]:
        """Each drive's longest MuJoCo step (s) at which RK4 keeps its motor loop
        stable, from its controller's gains probed at the start (infinite with a control
        period, or for a loop no step limits)."""
        return self._mujoco_step_limits_s

    @property
    def robot_dynamics(self) -> _robot_dynamics.RobotDynamics:
        """The robot's engine (its model, data, and state)."""
        return self._robot_flap_drives.dynamics

    # --- The robot's pose and loads ---
    def _check_wing_geometry(
        self, airplane: geometry.airplane.Airplane, step: int
    ) -> None:
        """Checks each Wing on a drive's wing against the robot at a time step's flap
        angles (RobotLoads.check_wing_geometry, which warns past its tolerances).

        :param airplane: The time step's first Airplane, built.
        :param step: The time step.
        :return: None
        """
        data = self._posed_at_geometry(step)
        wing_movements = self._aeroelastic_movement.airplane_movements[0].wing_movements
        for wing_index, body in enumerate(self._wing_bodies):
            if body is None:
                continue
            # Only a drive's wing has a root frame to check against.
            if not any(
                body in drive.wing_root_bodies.values() for drive in self._robot.drives
            ):
                continue
            T, rotation_point, flap_axis = _robot_loads.ptera_wing_root(
                airplane.wings[wing_index],
                np.array(wing_movements[wing_index].rotationPointOffset_Gs_Ler),
            )
            self._robot_loads.check_wing_geometry(
                data, wing_index, T, rotation_point, flap_axis
            )

    def _posed_at_geometry(self, step: int) -> mujoco.MjData:
        """Returns the scratch MjData posed with each drive at the crank angle a time
        step's geometry was built at, the base at its reference pose.

        Only the bodies' poses relative to the base matter for the body wrenches (they
        are held in each body's own axes), so the base's place doesn't.

        :param step: The time step.
        :return: The scratch MjData, with its kinematics computed.
        """
        # This poses a separate scratch MjData, never the engine's, so the robot being
        # simulated keeps its own state. Start from the reference pose (every joint at
        # its qpos0, the base at its reference pose).
        model = self.robot_dynamics.model
        data = self._pose_data
        data.qpos[:] = model.qpos0
        # Move each drive's mechanism (its gearbox crank, link, wings, and rotor) to the
        # crank angle this time step's geometry was built at, through the exact linkage,
        # so each wing is at the flap angle its Ptera Software Wing has.
        for drive, angle_rad in zip(
            self._robot.drives, self._geometry_crank_angles_rad[step]
        ):
            data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
                float(angle_rad)
            )
        # Compute every body's pose at that configuration: its center of mass (xipos)
        # and its axes (xmat), which RobotLoads.body_wrenches reads.
        mujoco.mj_kinematics(model, data)
        return data

    def _wing_loads(
        self,
        airplane: geometry.airplane.Airplane | None,
        loads: _loads_arrays.StepLoads | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns each Wing's force (in the first Airplane's geometry axes, N) and
        moment (in the same axes, relative to the first Airplane's CG, N*m), from the
        array path's StepLoads or, on the object path, summed over the Airplane's
        Panels.

        :param airplane: The first Airplane carrying the loads (object path), or None.
        :param loads: The StepLoads (array path), or None.
        :return: Two (number of Wings, 3) ndarrays of floats.
        """
        if loads is not None:
            return (
                np.array(loads.stackWingForces_GP1, dtype=float),
                np.array(loads.stackWingMoments_GP1_CgP1, dtype=float),
            )
        assert airplane is not None
        forces = []
        moments = []
        for wing in airplane.wings:
            assert wing.panels is not None
            force = np.zeros(3)
            moment = np.zeros(3)
            for panel in np.ravel(wing.panels):
                assert panel.forces_GP1 is not None
                assert panel.moments_GP1_CgP1 is not None
                force += panel.forces_GP1
                moment += panel.moments_GP1_CgP1
            forces.append(force)
            moments.append(moment)
        return np.array(forces), np.array(moments)

    def _robot_wrenches(
        self,
        operating_point: operating_point_mod.OperatingPoint,
        airplane: geometry.airplane.Airplane | None,
        step: int,
        loads: _loads_arrays.StepLoads | None,
        airplane_step: int,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Returns the body wrenches for one pass: each Wing's loads on its body and the
        external loads on the base body, found with the robot posed at the flap angles
        the loads' geometry was built at.

        :param operating_point: The OperatingPoint the loads were found at (for the
            external loads' wind axes).
        :param airplane: The first Airplane carrying the loads (object path), or None.
        :param step: The time step the pass starts at.
        :param loads: The StepLoads (array path), or None.
        :param airplane_step: The time step whose geometry the loads were found on.
        :return: Each loaded body's force and moment in its own axes, as
            RobotDynamics.set_body_wrenches takes them.
        """
        wing_count = len(self._wing_bodies)
        forces_GP1 = np.zeros((wing_count + 1, 3))
        moments_GP1_CgP1 = np.zeros((wing_count + 1, 3))
        # The aerodynamic loads, withheld for the first step_discards time steps (the
        # UVLM's startup transient), as the parent withholds the fluid torque.
        if step + 1 > self.step_discards:
            if airplane is None and loads is None:
                raise ValueError("The loads need an Airplane or StepLoads.")
            forces_GP1[:wing_count], moments_GP1_CgP1[:wing_count] = self._wing_loads(
                airplane, loads
            )
        # The external loads (in wind axes, relative to CgP1), turned into geometry
        # axes, on the base body.
        if self._external_loads_fn is not None:
            if airplane is None:
                airplane = self._build_loaded_airplane(airplane_step, loads)
            force_W, moment_W_CgP1 = self._external_loads_fn(operating_point, airplane)
            if not self._external_loads_validated:
                self._validate_external_loads_return((force_W, moment_W_CgP1))
                self._external_loads_validated = True
            T_pas_W_to_GP1 = operating_point.T_pas_W_CgP1_to_GP1_CgP1
            forces_GP1[wing_count] = _transformations.apply_T_to_vectors(
                T_pas_W_to_GP1, np.asarray(force_W, dtype=float), is_position=False
            )
            moments_GP1_CgP1[wing_count] = _transformations.apply_T_to_vectors(
                T_pas_W_to_GP1,
                np.asarray(moment_W_CgP1, dtype=float),
                is_position=False,
            )
        # Pose the robot at the flap angles the loads' geometry was built at (on a
        # scratch MjData), so each wing's center of mass and axes are where its Wing was
        # when the UVLM found its loads. Then RobotLoads.body_wrenches moves each Wing's
        # moment from CgP1 to its body's center of mass and turns its force and moment
        # into the body's own axes. A wrong pose would turn each wing's wrench about its
        # hinge, which leaves the hinge torque unchanged but moves the reactions on the
        # airframe.
        return self._robot_loads.body_wrenches(
            self._posed_at_geometry(airplane_step), forces_GP1, moments_GP1_CgP1
        )

    def _run_pass(
        self,
        wrenches: dict[str, tuple[np.ndarray, np.ndarray]],
        held: bool,
        record: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Runs one pass of MuJoCo steps over a time step's interval, the body wrenches
        held, the drives running.

        :param wrenches: The body wrenches.
        :param held: Whether the base is held (the prescribed phase).
        :param record: Whether to record each drive's flap acceleration at the pass's
            start and after each MuJoCo step. The default is False.
        :return: The recorded times (s) and flap accelerations (rad/s^2, one column per
            drive), empty if not recording.
        """
        drives = self._robot_flap_drives
        dynamics = drives.dynamics
        # Hold the wrenches for the whole pass. Each is in its body's own axes, about
        # its center of mass, so as a wing sweeps during the pass its load turns with it
        # (option L's approximation: the loads are constant in each body's axes over the
        # time step, and option S would interpolate them).
        dynamics.set_body_wrenches(wrenches)
        # Split the time step into equal MuJoCo steps (h, in seconds), and choose the
        # airframe's mode: held (its acceleration zero) in the prescribed phase, or
        # free.
        h = self.delta_time / self._mujoco_steps_per_time_step
        mode = "held" if held else "free"
        times: list[float] = []
        accelerations: list[np.ndarray] = []
        if record:
            # The pass's start: the state's accelerations under these wrenches.
            # Restoring the state re-evaluates there, and RobotFlapDrives' restore puts
            # back the actuators' stateful parts (a saturation's buckets) afterwards,
            # which the evaluation's call to each actuator could otherwise advance.
            drives.restore_state(drives.save_state())
            times.append(dynamics.time)
            accelerations.append(drives.samples()["flap_acceleration"])
        # Step through the time step. Each MuJoCo step updates the controllers (at their
        # control rate, with a hold) and advances the whole robot by one RK4 step of the
        # reduced equations of motion (RobotDynamics), with every linkage exact and the
        # wrenches above held.
        for _ in range(self._mujoco_steps_per_time_step):
            drives.step(h, mode)
            if record:
                times.append(dynamics.time)
                accelerations.append(drives.samples()["flap_acceleration"])
        return np.array(times), np.array(accelerations)

    # --- The parent's hooks ---
    def _advance_flap_drives(
        self,
        solver: CoupledUnsteadyRingVortexLatticeMethodSolver,
        step: int,
    ) -> None:
        """The seed pass, in place of the FlapDrives' own integration: one pass from the
        robot's state at the time step with its loads held, whose crank angles and hinge
        accelerations set the next time step's flap angles and the springs' forcing. See
        the class docstring.

        :param solver: The solver that has just solved the time step.
        :param step: The time step just solved.
        :return: None
        """
        next_step = step + 1
        drives = self._robot_flap_drives
        operating_point = solver.current_operating_point

        # The controllers' feedforward: each drive's fluid torque about its flap axis
        # from the time step just solved (zero for the first step_discards time steps),
        # held over the interval, and the operating point for any aerodynamic model.
        fluid_torques = []
        for flap_drive in self.flap_drives:
            torque = 0.0
            if next_step > self.step_discards:
                torque = sum(
                    self._calculate_flap_fluid_torque(solver, wing_index)
                    for wing_index in flap_drive.wing_indices
                )
            fluid_torques.append(torque)
        drives.set_measured_fluid_torques(fluid_torques)
        drives.set_operating_points([operating_point] * len(self.flap_drives))

        # Save the robot's state at the time step (the engine's and the controllers'),
        # so the seed pass can be undone: it only predicts the next flap angles, and the
        # body's real advance is the parent's (held, or the strongly coupled trials).
        snapshot = self._save_body()
        # The time step's loads as body wrenches, posed at the flap angles its geometry
        # was built at.
        airplane = None if solver.use_arrays else solver.current_airplanes[0]
        wrenches = self._robot_wrenches(
            operating_point,
            airplane,
            step,
            solver._current_step_loads if solver.use_arrays else None,
            step,
        )
        # Run the seed pass over the interval with those wrenches held, recording each
        # drive's flap acceleration along it for the torsional springs.
        held = step < self._free_flight_movement.prescribed_num_steps
        sample_times, sample_accelerations = self._run_pass(wrenches, held, record=True)
        # Read the pass's end, before undoing it: the flap histories' samples, and the
        # crank angles the next time step's geometry is built at.
        samples = drives.samples()
        self._geometry_crank_angles_rad.append(
            drives.dynamics.gearbox_crank_joint_angles_rad
        )
        # Put the robot back to its state at the time step, so the parent advances the
        # body from there.
        self._restore_body(snapshot)

        # The next time step's flap angles and the springs' forcing, on each drive's
        # Wings' movements, and one entry in each flap history, as the parent records
        # them.
        wing_movements = self._aeroelastic_movement.airplane_movements[0].wing_movements
        for position, flap_drive in enumerate(self.flap_drives):
            angle_deg = float(np.rad2deg(samples["flap_angle"][position]))
            if abs(angle_deg) > 90.0:
                # Like the robot modules, this warns through warnings rather than a
                # module logger.
                warnings.warn(
                    f"flap_drives[{position}]'s robot drive reached a flap angle of "
                    f"{angle_deg:.2f} degrees at time step {next_step}, so it was "
                    "limited to the 90 degrees that a Wing allows.",
                    stacklevel=2,
                )
                angle_deg = float(np.clip(angle_deg, -90.0, 90.0))
            acceleration_function = flap_problem_mod._make_interpolated_function(
                sample_times, sample_accelerations[:, position]
            )
            for wing_index in flap_drive.wing_indices:
                cast(
                    flap_wing_movement_mod.FlapDrivenAeroelasticWingMovement,
                    wing_movements[wing_index],
                ).record_flap_step(next_step, angle_deg, acceleration_function)
            self.flap_actuator_positions[position].append(
                float(samples["motor_angle"][position])
            )
            self.flap_actuator_velocities[position].append(
                float(samples["motor_rate"][position])
            )
            self.flap_actuator_accelerations[position].append(
                float(samples["motor_acceleration"][position])
            )
            self.flap_actuator_forces[position].append(
                float(samples["actuator_force"][position])
            )
            self.flap_fluid_torques[position].append(fluid_torques[position])
            self.flap_transmission_torques[position].append(float("nan"))
            self.flap_angles_rad[position].append(
                float(samples["flap_angle"][position])
            )
            self.flap_angle_derivatives_rad[position].append(
                float(samples["flap_rate"][position])
            )
            self.flap_angle_second_derivatives_rad[position].append(
                float(samples["flap_acceleration"][position])
            )

    def initialize_next_problem(
        self,
        solver: CoupledUnsteadyRingVortexLatticeMethodSolver,
        step: int,
    ) -> None:
        """Builds the next time step (see the class docstring), then records how far the
        accepted pass's crank angles are from the seed pass's.

        :param solver: The solver that has just solved the time step.
        :param step: The time step just solved.
        :return: None
        """
        super().initialize_next_problem(solver, step)
        if step >= self.num_steps - 1:
            return
        accepted = self.robot_dynamics.gearbox_crank_joint_angles_rad
        for position, (seed_angle, accepted_angle) in enumerate(
            zip(self._geometry_crank_angles_rad[step + 1], accepted)
        ):
            self.seed_crank_angle_differences_rad[position].append(
                float(accepted_angle - seed_angle)
            )

    def _save_body(self) -> object:
        """Returns the robot's state and its controllers' (RobotFlapDrives.save_state).

        :return: The state, for _restore_body.
        """
        return self._robot_flap_drives.save_state()

    def _restore_body(self, snapshot: object) -> None:
        """Puts back a state _save_body returned.

        :param snapshot: The state _save_body returned.
        :return: None
        """
        self._robot_flap_drives.restore_state(cast(tuple, snapshot))

    def _body_state(self) -> _mujoco_model.MuJoCoState:
        """Returns the robot's state as the first Airplane's, in the form
        MuJoCoModel.get_state gives it, through RobotWorld.

        :return: The state.
        """
        dynamics = self.robot_dynamics
        cgP1_E_Eo, R_pas_BP1_to_E, velocity_E__E, omegasRad_BP1__E = (
            self._robot_world.earth_state(dynamics.base_qpos, dynamics.base_qvel)
        )
        return {
            "position_E_Eo": cgP1_E_Eo,
            "R_pas_E_to_BP1": R_pas_BP1_to_E.T,
            "velocity_E__E": velocity_E__E,
            "omegas_BP1__E": np.rad2deg(omegasRad_BP1__E),
            "time": dynamics.time,
        }

    def _advance_body_under_loads(
        self,
        operating_point: operating_point_mod.OperatingPoint,
        airplane: geometry.airplane.Airplane | None,
        step: int,
        loads: _loads_arrays.StepLoads | None = None,
        airplane_step: int | None = None,
    ) -> _mujoco_model.MuJoCoState:
        """Runs one pass of the robot over the time step under the loads (the base held
        in the prescribed phase), and returns its new state.

        See FreeFlightAeroelasticUnsteadyProblem._advance_body_under_loads for the
        parameters.
        """
        assert airplane_step is not None
        wrenches = self._robot_wrenches(
            operating_point, airplane, step, loads, airplane_step
        )
        held = step < self._free_flight_movement.prescribed_num_steps
        self._run_pass(wrenches, held)
        return self._body_state()


def _rk4_stable_step_s(
    motor_inertia: float, position_gain: float, rate_gain: float
) -> float:
    """Returns the longest step at which classical RK4 keeps a drive's linearized motor
    loop stable, in seconds.

    It exists because RobotDynamics' RK4 is explicit, so a stiff motor loop (a large
    rate gain on a small rotor) makes it blow up above some step, and the problem warns
    before a run when its MuJoCo step is above this limit.

    The loop, linearized: the motor's angle error e obeys I e'' = -kp e - kd e', with I
    the inertia the motor drives, kp the position gain, and kd the rate gain. As a first
    order system x' = A x with x = (e, e'), A = [[0, 1], [-kp / I, -kd / I]], whose
    eigenvalues lambda are the loop's modes. One RK4 step multiplies each mode by R(h
    lambda), R(z) = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24 (RK4's stability function, the
    Taylor series of e^z to fourth order), so the step is stable while |R(h lambda)| <=
    1 for every mode. For each mode, the limit is where the ray h lambda (h growing from
    zero) leaves RK4's stability region: z = -2.785 on the negative real axis (an
    overdamped loop's fast mode, so h < 2.785 / (kd / I) for kd^2 >> 4 I kp), and |z|
    between 2.62 and 2.96 along other directions in the left half plane. The function finds
    that crossing on each mode's ray by a scan, then bisection, and returns the smallest
    limit over the modes.

    It is agnostic to the motor's type: it takes only the inertia and the two gains,
    whatever produced them. It assumes the loop's form, second order with the motor a
    torque source, which is a FlapDrive's model, so it misses any mode outside that
    form: a controller with its own state (an integral term, or a filter on the measured
    rate), or electrical dynamics (an inductance and a current loop), which Ptera
    Software's motor model doesn't have today. The gains are probed at one state, so a
    saturation that changes them later isn't seen: clipping to a fixed limit softens the
    loop, but clipping to the torque speed line adds its slope as damping and stiffens
    it.

    :param motor_inertia: The inertia the motor drives, at the motor (kg*m^2).
    :param position_gain: The loop's position gain (N*m/rad at the motor).
    :param rate_gain: The loop's rate gain (N*m*s/rad at the motor).
    :return: The longest stable step (s), or infinity if no step limits it (no inertia,
        no gains, or a loop that is unstable whatever the step, which a smaller step
        can't fix).
    """
    if motor_inertia <= 0.0:
        return math.inf
    # The loop's modes: the eigenvalues of A (1/s, possibly complex).
    A = np.array(
        [[0.0, 1.0], [-position_gain / motor_inertia, -rate_gain / motor_inertia]]
    )
    modes = np.linalg.eigvals(A)
    # A mode growing on its own (a negative gain) is unstable in continuous time, so no
    # step makes the integration stable. That is a controller design problem, not a step
    # problem.
    if np.any(modes.real > 0.0):
        return math.inf

    def amplification(z: complex) -> float:
        # |R(z)|, the factor one RK4 step multiplies a mode e^(lambda t) by, z = h
        # lambda.
        return float(abs(1.0 + z + z**2 / 2.0 + z**3 / 6.0 + z**4 / 24.0))

    limit_s = math.inf
    for mode in modes:
        size = abs(mode)
        if size == 0.0:
            # A mode at zero (no gains) never grows: R(0) is 1 for any step.
            continue
        direction = mode / size
        # Along this mode's ray, z = s * direction, where s = h * |lambda| is the step
        # measured in units of the mode's time constant. RK4's stability region meets
        # each ray in the left half plane between |z| = 2.62 (at 123 deg) and 2.96 (at
        # 98 deg), and at 2.785 on the negative real axis, so the ray is stable from s =
        # 0 to its crossing, which a scan out to s = 4 always finds. Scan in steps of
        # scan_step for the first unstable s.
        scan_step = 1e-3
        scan = np.arange(1, 4001) * scan_step
        unstable = [s for s in scan if amplification(s * direction) > 1.0 + 1e-12]
        if not unstable:
            continue
        # Bracket the crossing: the first unstable scan point, and the scan point before
        # it, which was stable (s = 0 is always stable, since R(0) is 1). Then bisect
        # the bracket down to round off, keeping low stable and high unstable.
        high = unstable[0]
        low = high - scan_step
        for _ in range(60):
            middle = 0.5 * (low + high)
            if amplification(middle * direction) > 1.0 + 1e-12:
                high = middle
            else:
                low = middle
        # The step that puts this mode on the boundary: h = s / |lambda|.
        limit_s = min(limit_s, low / size)
    return limit_s


def _robot_mass_properties(
    robot: robot_description_mod.RobotDescription,
) -> tuple[float, np.ndarray]:
    """Returns a robot's mass and its inertia about CgP1 in body axes, with every
    drive's wings level.

    It exists because the parent problem takes the vehicle's mass (for its weight check)
    and inertia (for its sub-iteration's weighting), which the robot defines.

    :param robot: The RobotDescription.
    :return: A tuple of the mass (kg) and the (3, 3) inertia (kg*m^2), in body axes (the
        world axes at the reference pose), relative to CgP1.
    """
    model = robot.model
    data = mujoco.MjData(model)
    # The reference pose, with every drive at its level angle.
    for drive in robot.drives:
        data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
            drive.level_gearbox_crank_joint_angle_rad
        )
    mujoco.mj_kinematics(model, data)
    # The body axes are the world axes at the reference pose, and the base isn't moved
    # from it, so every world quantity here is in body axes.
    mass = float(np.sum(model.body_mass[1:]))
    inertia = np.zeros((3, 3))
    for body in range(1, model.nbody):
        body_mass = float(model.body_mass[body])
        if body_mass == 0.0:
            continue
        # The body's tensor about its center of mass, plus the parallel axis term for
        # its offset from CgP1.
        principal = data.ximat[body].reshape(3, 3)
        offset = data.xipos[body] - robot.cgP1_world_worldOrigin
        inertia += principal @ np.diag(model.body_inertia[body]) @ principal.T
        inertia += body_mass * (
            np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset)
        )
    return mass, 0.5 * (inertia + inertia.T)
