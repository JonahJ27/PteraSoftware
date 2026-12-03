"""This module contains functions to create the problems for testing
FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem.

Each robot problem flies the sided test robot with one left drive and a nearly massless
linkage (robot_flap_drives_fixtures), since a FlapDrive models only the rotor and the
wings, with one rectangular, mirror only Wing on the robot's wing. The matching
FlapDrivenAeroelasticUnsteadyProblem is the same robot on a fixed body, flapped by the
FlapDrive's own equation of motion, with the robot's rotor and wings' inertias.
"""

import shutil
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

import pterasoftware as ps
from pterasoftware import (
    _robot_dynamics,
    _robot_flap_drives,
    _robot_loads,
)
from pterasoftware import (
    free_flight_multibody_flap_driven_aeroelastic_unsteady_problem as robot_problem_mod,
)
from pterasoftware import robot_description
from tests.unit.fixtures import robot_description_fixtures, robot_flap_drives_fixtures

# The flapping and the time step: 5 flaps a second at 24 time steps a flap.
FLAP_FREQUENCY_HZ = 5.0
STEPS_PER_FLAP = 24
DELTA_TIME_S = 1.0 / FLAP_FREQUENCY_HZ / STEPS_PER_FLAP
# The flight: the speed (m/s) and the angle of attack (deg), pitched up by the angle of
# attack so the flight path is level.
SPEED_M_S = 5.0
ALPHA_DEG = 5.0
# The torsional springs (stiff) and the Wing's areal density (kg/m^2).
WING_DENSITY = 0.05
SPRING_CONSTANT = 1000.0
DAMPING_CONSTANT = 1000.0
# The controller's feedback gains, on the motor angle and rate.
POSITION_GAIN = 2e-3
RATE_GAIN = 2e-5


def load_robot_fixture() -> robot_description.RobotDescription:
    """This method loads the sided test robot with one left drive and a nearly massless
    linkage.

    :return robot_fixture: The RobotDescription.
    """
    folder = Path(tempfile.mkdtemp())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            robot_fixture = robot_description.RobotDescription(
                robot_flap_drives_fixtures.write_sided_robot_folder_fixture(
                    folder, ("left",), linkage_mass=1e-9
                )
            )
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return robot_fixture


def wing_root_body_fixture(robot: robot_description.RobotDescription) -> str:
    """This method returns the robot's left wing's root body, which carries the Wing's
    loads.

    :param robot: The RobotDescription.
    :return wing_root_body_fixture: The body's name.
    """
    return robot.drives[0].wing_root_bodies["wing"]


def wing_root_fixture(robot: robot_description.RobotDescription) -> np.ndarray:
    """This method returns the robot's left wing's root frame's origin (on its hinge)
    relative to CgP1 in geometry axes, with the wings level, mirrored to the right as a
    mirror only Wing's leading edge root takes it.

    :param robot: The RobotDescription.
    :return wing_root_fixture: A (3,) ndarray of floats, in meters.
    """
    drive = robot.drives[0]
    dynamics = _robot_dynamics.RobotDynamics(robot)
    loads = _robot_loads.RobotLoads(robot, [wing_root_body_fixture(robot)])
    dynamics.set_state(
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        np.zeros(6),
        [drive.level_gearbox_crank_joint_angle_rad],
        [0.0],
    )
    data = dynamics.data
    root_site = robot.model.site(drive.wing_root_sites["wing"]).id
    left_root = loads.point_GP1_CgP1(data, data.site_xpos[root_site].copy())
    return np.asarray(left_root * np.array([1.0, -1.0, 1.0]), dtype=float)


def start_flap_angle_deg_fixture(robot: robot_description.RobotDescription) -> float:
    """This method returns the flap angle in degrees at the FlapDrives' start, with the
    motor a quarter turn of the gearbox crank in.

    :param robot: The RobotDescription.
    :return start_flap_angle_deg_fixture: The flap angle, in degrees.
    """
    linkage = robot.drives[0].joints.linkage
    return float(np.rad2deg(linkage.evaluate_angle(linkage.gear_ratio * np.pi / 2.0)))


def faav_saturation_fixture(
    gear_ratio: float,
    supply_voltage: float = 16.0,
    motor_continuous_torque: float = 0.05938494167,
    motor_peak_duration: float = 0.1,
) -> ps.motor_saturation.MotorSaturationController:
    """This method returns the FAAV powertrain's motor saturation (its AT2303 motor),
    built as the flap examples build it: the torque speed and torque current lines fit
    to the two measured points divided by the test voltage, and the torque speed line's
    intercept scaled up to the supply voltage. It is the same as test_robot_flap_drives'
    saturation.

    :param gear_ratio: The gearbox's ratio.
    :param supply_voltage: The supply voltage, in volts, which scales the torque speed
        line's intercept (a lower one makes the motor saturate at a lower speed). The
        default is 16.0, the FAAV's 4S battery.
    :param motor_continuous_torque: The motor's continuous torque, in N*m. The default
        is the FAAV's, 0.05938494167.
    :param motor_peak_duration: How long the motor can exceed its continuous torque, in
        seconds. The default is the FAAV's, 0.1.
    :return faav_saturation_fixture: A new MotorSaturationController, with its own
        state.
    """
    test_voltage = 7.2
    # The two measured operating points: the speeds (rad/s per volt), the torques (N*m
    # per volt), and the currents (A per volt).
    speeds = np.array([5870.0, 4908.0]) / test_voltage / 60.0 * 2.0 * np.pi
    torques = np.array([0.042, 0.05]) / test_voltage
    currents = np.array([7.06, 8.2]) / test_voltage
    speed_torque = np.polyfit(speeds, torques, 1)
    speed_torque[1] *= supply_voltage
    faav_saturation_fixture = ps.motor_saturation.MotorSaturationController(
        speed_torque_coefficients=speed_torque,
        torque_current_coefficients=np.polyfit(currents, torques, 1),
        motor_continuous_torque=motor_continuous_torque,
        motor_peak_duration=motor_peak_duration,
        esc_peak_current=30.0,
        esc_continuous_current=15.0,
        esc_peak_duration=0.1,
        gearbox_max_torque=20.0,
        gear_ratio=gear_ratio,
        esc_max_brake_current=30.0,
    )
    return faav_saturation_fixture


def make_flap_drive_fixture(
    robot: robot_description.RobotDescription,
    duration: float,
    frequency_hz: float = FLAP_FREQUENCY_HZ,
    saturating: bool = False,
    counts: list[int] | None = None,
    supply_voltage: float = 16.0,
    saturation_kwargs: dict[str, float] | None = None,
    feedforward: bool = True,
) -> ps.flap_drive.FlapDrive:
    """This method returns the FlapDrive both problems use: a steady motor reference
    from a quarter turn of the gearbox crank, a tracking controller, and the robot's
    rotor and wings' inertias.

    :param robot: The RobotDescription.
    :param duration: The reference's length, in seconds.
    :param frequency_hz: The reference's flap frequency, in hertz. The default is
        FLAP_FREQUENCY_HZ.
    :param saturating: Whether the controller has the FAAV's motor saturation (a new
        one, held by the FlapDrive's actuator state holders) and stiff gains, so the
        motor saturates. The default is False.
    :param counts: A list of two ints the actuator adds its calls and its saturated
        calls to, or None. The default is None.
    :param supply_voltage: The saturation's supply voltage, in volts. The default is
        16.0.
    :param saturation_kwargs: Further keyword arguments for faav_saturation_fixture (its
        motor's continuous torque and peak duration), or None. The default is None.
    :param feedforward: Whether the controller adds the FlapDrive's feedforward force
        (which depends on the motor's state) to its feedback, or is feedback alone (a
        pure proportional and derivative law). The default is True.
    :return flap_drive_fixture: The FlapDrive.
    """
    drive = robot.drives[0]
    linkage = drive.joints.linkage
    gear_ratio = linkage.gear_ratio
    reference = ps.flap_drive.FlapReference.constant_velocity(
        start_position=gear_ratio * np.pi / 2.0,
        velocity=gear_ratio * 2.0 * np.pi * frequency_hz,
        duration=duration,
        period=1.0 / frequency_hz,
    )
    # The saturation, and the gains: stiff with the saturation (the FAAV's, as
    # test_robot_flap_drives uses), so the desired torque exceeds what the motor gives.
    saturation = (
        faav_saturation_fixture(gear_ratio, supply_voltage, **(saturation_kwargs or {}))
        if saturating
        else None
    )
    position_gain, rate_gain = (1.0, 0.01) if saturating else (POSITION_GAIN, RATE_GAIN)

    def actuator(inputs: ps.flap_drive.FlapDriveInputs) -> float:
        # The feedforward plus feedback on the motor angle and rate (N*m).
        desired = float(
            (inputs.feedforward_force if feedforward else 0.0)
            + position_gain
            * (inputs.desired_actuator_position - inputs.actuator_position)
            + rate_gain * (inputs.desired_actuator_velocity - inputs.actuator_velocity)
        )
        if counts is not None:
            counts[0] += 1
        if saturation is None:
            return desired
        # Clip the desired torque to what the motor, its controller, and its gearbox can
        # give at the motor's speed, and count the clipped calls.
        applied, _ = saturation.clip_torque(
            desired, inputs.actuator_velocity, inputs.time
        )
        if counts is not None:
            counts[1] += int(abs(applied - desired) > 1e-12)
        return float(applied)

    flap_drive_fixture = ps.flap_drive.FlapDrive(
        [0],
        linkage,
        actuator,
        robot_description_fixtures.ROTOR_INERTIA,
        reference=reference,
        use_position_lookup=False,
        actuator_state_holders=[saturation] if saturation is not None else [],
        wing_flap_inertia=_robot_flap_drives._wing_flap_inertia(robot, drive),
    )
    return flap_drive_fixture


def _make_wing(Ler_G_Cg: np.ndarray, flap_angle_deg: float) -> ps.geometry.wing.Wing:
    """Returns a rectangular Wing (150 mm by 60 mm) whose leading edge root, given for
    the right side, is mirrored across the xz plane through CgP1 to the left.

    :param Ler_G_Cg: A (3,) ndarray of floats representing the leading edge root (in
        geometry axes, relative to the CG). The units are in meters.
    :param flap_angle_deg: The flap angle, in degrees.
    :return: The Wing.
    """
    sections = [
        ps.geometry.wing_cross_section.WingCrossSection(
            num_spanwise_panels=4 if root else None,
            chord=0.06,
            Lp_Wcsp_Lpp=(0.0, 0.0, 0.0) if root else (0.0, 0.15, 0.0),
            angles_Wcsp_to_Wcs_ixyz=(0.0, 0.0, 0.0),
            control_surface_symmetry_type=None,
            control_surface_hinge_point=0.75,
            control_surface_deflection=0.0,
            spanwise_spacing="uniform" if root else None,
            airfoil=ps.geometry.airfoil.Airfoil(name="naca0012"),
        )
        for root in (True, False)
    ]
    return ps.geometry.wing.Wing(
        wing_cross_sections=sections,
        name="Left Wing",
        Ler_Gs_Cgs=tuple(float(value) for value in Ler_G_Cg),
        angles_Gs_to_Wn_ixyz=(flap_angle_deg, 0.0, 0.0),
        symmetric=False,
        mirror_only=True,
        symmetryNormal_G=(0.0, 1.0, 0.0),
        symmetryPoint_G_Cg=(0.0, 0.0, 0.0),
        explode_into_strips=True,
        num_chordwise_panels=2,
        chordwise_spacing="uniform",
    )


def _make_airplane_movement(
    robot: robot_description.RobotDescription,
    weight: float,
    ler_shift_m: tuple[float, float, float],
) -> ps.movements.aeroelastic_airplane_movement.AeroelasticAirplaneMovement:
    """Returns the AeroelasticAirplaneMovement of an Airplane with the one Wing on the
    robot's left wing.

    :param robot: The RobotDescription.
    :param weight: The Airplane's weight, in Newtons.
    :param ler_shift_m: A shift of the Wing's leading edge root from the robot's root
        frame (in geometry axes, before the mirror), in meters.
    :return: The AeroelasticAirplaneMovement.
    """
    Ler_G_Cg = wing_root_fixture(robot) + np.array(ler_shift_m, dtype=float)
    wing = _make_wing(Ler_G_Cg, start_flap_angle_deg_fixture(robot))
    airplane = ps.geometry.airplane.Airplane(
        wings=[wing], name="Robot", Cg_GP1_CgP1=(0.0, 0.0, 0.0), weight=weight
    )
    base_wing = airplane.wings[0]
    return ps.movements.aeroelastic_airplane_movement.AeroelasticAirplaneMovement(
        base_airplane=airplane,
        wing_movements=[
            ps.movements.flap_driven_aeroelastic_wing_movement.FlapDrivenAeroelasticWingMovement(
                base_wing=base_wing,
                wing_cross_section_movements=[
                    ps.movements.aeroelastic_wing_cross_section_movement.AeroelasticWingCrossSectionMovement(
                        base_wing_cross_section=section
                    )
                    for section in base_wing.wing_cross_sections
                ],
            )
        ],
    )


def _make_operating_point(g_E_down: float) -> ps.operating_point.OperatingPoint:
    """Returns the OperatingPoint: level flight at SPEED_M_S and ALPHA_DEG.

    :param g_E_down: The gravitational acceleration along Earth's z axis (down), in
        m/s^2.
    :return: The OperatingPoint.
    """
    return ps.operating_point.OperatingPoint(
        rho=1.225,
        vCg__E=SPEED_M_S,
        alpha=ALPHA_DEG,
        beta=0.0,
        angles_E_to_BP1_izyx=(0.0, ALPHA_DEG, 0.0),
        externalFX_W=0.0,
        nu=15.06e-6,
        g_E=(0.0, 0.0, g_E_down),
    )


def make_robot_problem_fixture(
    robot: robot_description.RobotDescription,
    prescribed_num_steps: int = 2,
    free_num_steps: int = 1,
    g_E_down: float = 0.0,
    step_discards: int = 5,
    external_loads_fn: (
        Callable[
            [ps.operating_point.OperatingPoint, ps.geometry.airplane.Airplane],
            tuple[np.ndarray, np.ndarray],
        ]
        | None
    ) = None,
    ler_shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quiet: bool = True,
    problem_robot: Any = None,
    flap_drive_kwargs: dict[str, Any] | None = None,
    problem_class: (
        type[robot_problem_mod.FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem]
        | None
    ) = None,
    **kwargs: Any,
) -> robot_problem_mod.FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem:
    """This method returns a FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem on
    the robot, with its Airplane's weight set from the robot's mass and g_E.

    :param robot: The RobotDescription.
    :param prescribed_num_steps: The prescribed (held) time steps. The default is 2.
    :param free_num_steps: The free flight time steps. The default is 1.
    :param g_E_down: The gravitational acceleration along Earth's z axis (down), in
        m/s^2. The default is 0.0.
    :param step_discards: The time steps whose aerodynamic loads are withheld. The
        default is 5.
    :param external_loads_fn: The external loads' function, or None. The default is
        None.
    :param ler_shift_m: A shift of the Wing's leading edge root from the robot's root
        frame, in meters. The default is (0.0, 0.0, 0.0).
    :param quiet: Whether to ignore the construction's warnings (the geometry check's,
        since the test robot's root frame is turned against the Wing's axes about the
        flap axis). The default is True.
    :param problem_robot: The robot argument for the problem, if not robot itself (to
        test the problem's check of it), or None for robot. The default is None.
    :param flap_drive_kwargs: Keyword arguments for make_flap_drive_fixture (for example
        saturating), or None. The default is None.
    :param problem_class: The problem's class (a subclass, for a test that records what
        the problem does), or None for
        FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem. The default is None.
    :param kwargs: Keyword arguments for the problem, which replace the defaults (for
        example wing_bodies or mujoco_step_s).
    :return robot_problem_fixture: The problem.
    """
    mass = robot_problem_mod._robot_mass_properties(robot)[0]
    num_steps = prescribed_num_steps + free_num_steps
    movement = ps.movements.free_flight_movement.FreeFlightAeroelasticMovement(
        airplane_movements=[
            _make_airplane_movement(robot, mass * abs(g_E_down), ler_shift_m)
        ],
        operating_point_movement=ps.movements.free_flight_operating_point_movement.FreeFlightOperatingPointMovement(
            base_operating_point=_make_operating_point(g_E_down)
        ),
        delta_time=DELTA_TIME_S,
        prescribed_num_steps=prescribed_num_steps,
        free_num_steps=free_num_steps,
    )
    arguments: dict[str, Any] = dict(
        movement=movement,
        robot=robot if problem_robot is None else problem_robot,
        wing_bodies=[wing_root_body_fixture(robot)],
        flap_drives=[
            make_flap_drive_fixture(
                robot, (num_steps + 2) * DELTA_TIME_S, **(flap_drive_kwargs or {})
            )
        ],
        wing_density=WING_DENSITY,
        spring_constant_rad=SPRING_CONSTANT,
        damping_constant_rad=DAMPING_CONSTANT,
        external_loads_fn=external_loads_fn,
        step_discards=step_discards,
    )
    arguments.update(kwargs)
    if problem_class is None:
        problem_class = (
            robot_problem_mod.FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem
        )
    with warnings.catch_warnings():
        if quiet:
            warnings.simplefilter("ignore")
        robot_problem_fixture = problem_class(**arguments)
    return robot_problem_fixture


def make_flap_problem_fixture(
    robot: robot_description.RobotDescription,
    num_steps: int,
    step_discards: int = 5,
    flap_drive_kwargs: dict[str, Any] | None = None,
) -> ps.flap_driven_aeroelastic_unsteady_problem.FlapDrivenAeroelasticUnsteadyProblem:
    """This method returns a FlapDrivenAeroelasticUnsteadyProblem with the same Wing,
    OperatingPoint, FlapDrive, and springs as the robot problem, on a fixed body and
    without gravity.

    :param robot: The RobotDescription.
    :param num_steps: The time steps.
    :param step_discards: The time steps whose fluid torque is withheld. The default is
        5.
    :param flap_drive_kwargs: Keyword arguments for make_flap_drive_fixture (for example
        saturating), or None. The default is None.
    :return flap_problem_fixture: The problem.
    """
    movement = ps.movements.aeroelastic_movement.AeroelasticMovement(
        airplane_movements=[_make_airplane_movement(robot, 0.0, (0.0, 0.0, 0.0))],
        operating_point_movement=ps.movements.operating_point_movement.OperatingPointMovement(
            base_operating_point=_make_operating_point(0.0)
        ),
        delta_time=DELTA_TIME_S,
        num_steps=num_steps,
    )
    flap_problem_fixture = ps.flap_driven_aeroelastic_unsteady_problem.FlapDrivenAeroelasticUnsteadyProblem(
        movement=movement,
        flap_drives=[
            make_flap_drive_fixture(
                robot, (num_steps + 2) * DELTA_TIME_S, **(flap_drive_kwargs or {})
            )
        ],
        wing_density=WING_DENSITY,
        spring_constant_rad=SPRING_CONSTANT,
        damping_constant_rad=DAMPING_CONSTANT,
        step_discards=step_discards,
    )
    return flap_problem_fixture
