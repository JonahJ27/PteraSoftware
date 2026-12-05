"""Demonstrates running Ptera Software's
FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver on the FAAV's multibody
MuJoCo robot model, built from its CAD export, while the vehicle flies freely.

BETA: the robot model's coupling
(FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem) is in beta.

This is the robot model version of the
free_flight_flap_driven_aeroelastic_unsteady_crank_shared_motor example. The motor, its
limits, and the controller are the same. What changes is where the vehicle comes from.

The vehicle's mass properties are the CAD's. Ptera Software's overlay
(robots/faav/faav_mujoco_overlay.json) loads the Fusion 360 export as a multibody MuJoCo
model (a RobotDescription): the airframe, the motor's rotor, the gearbox crank, the
link, and both wings are their own bodies, with the crank linkage held exactly.

The Airplane is the CAD's too. multibody_airplane.build_multibody_airplane slices the
main wings and the tail's three surfaces (the two ruddervators and the vertical fin)
from the CAD's meshes and places them on the robot, with the airfoils and meshing in
robots/faav/faav_mujoco_wings.json.

The airframe also feels what the one rigid body examples leave out: the motor's reaction
torque, the rotor's gyroscopic torque, the flapping wings' inertial loads and weight,
and the center of mass moving as the wings flap. See docs/MULTIBODY_DYNAMICS.md.

The CAD export isn't in Ptera Software's repository. Put the FAAV's export in
robots/faav/cad/ (the overlay's mjcf_path names its MJCF file) to run this example.
Without it, the example says so and exits. Its outputs aren't in
docs/examples_expected_output/, since they come from the CAD.

The initial flight condition is not trimmed, and the FAAV as modeled diverges in pitch
within a few flaps of free flight (see the flight condition below), so the run is short.

The script will likely take a minute or two to run.
"""

import datetime
import importlib.metadata
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

# First, import the software's main package. Note that if you wished to import this
# software into another package, you would first install it by running "pip install
# pterasoftware" in your terminal.
import pterasoftware as ps

# The robot's folder, robots/faav, holds Ptera Software's overlay for the FAAV's MuJoCo
# model (faav_mujoco_overlay.json), which names the CAD export's parts and points to the
# robot's other files: the wings (faav_mujoco_wings.json: each wing's airfoil, meshing,
# masses, and torsional springs, and the tail's surfaces), the powertrain's motor, motor
# controller, gearbox, and feedback gains (faav_at2303_1500kv_powertrain.json), the
# crank linkage's geometry (faav_crank_linkage.json), and the sensors
# (faav_sensors.json).
ROBOT_DIRECTORY = Path(__file__).resolve().parent.parent / "robots" / "faav"
OVERLAY_PATH = ROBOT_DIRECTORY / "faav_mujoco_overlay.json"

# Check for the CAD export before anything else, and exit cleanly without it, so the
# example can be run (and skipped) anywhere.
overlay = json.loads(OVERLAY_PATH.read_text(encoding="utf-8"))
CAD_PATH = ROBOT_DIRECTORY / overlay["mjcf_path"]
if not CAD_PATH.exists():
    print(
        f"This example needs the FAAV's CAD export, which isn't in Ptera Software's "
        f"repository. Put it at {CAD_PATH} (the overlay's mjcf_path) to run it."
    )
    sys.exit(0)

# This records every parameter file this script loads, by name, for the saved run's
# metadata.
loaded_parameters: dict[str, Any] = {"faav_mujoco_overlay.json": overlay}


def load_parameters(file_name: str) -> dict[str, Any]:
    """Loads one of the robot's JSON parameter files, and records its contents for the
    saved run's metadata."""
    with open(ROBOT_DIRECTORY / file_name, encoding="utf-8") as file:
        parameters: dict[str, Any] = json.load(file)
    loaded_parameters[file_name] = parameters
    return parameters


wings_parameters = load_parameters("faav_mujoco_wings.json")
powertrain_parameters = load_parameters("faav_at2303_1500kv_powertrain.json")
motor_parameters = powertrain_parameters["motor"]
motor_controller_parameters = powertrain_parameters["motor_controller"]

# The main wings' physical properties: the FAAV has one drive, whose entry in the wings
# file gives both of its wings' masses, flap inertias, membrane density, and springs.
wing_parameters = wings_parameters["drive_wings"][0]

# Load the robot. Every load warns with reports for checking the model: each wing part's
# CAD mass and inertia against the wings file's (the model takes the file's masses with
# the CAD's shapes), the motor's split into a stator and a rotor, the crank linkage's
# CAD dimensions against its file's, and where CgP1, each wing's root, and each sensor
# sit relative to the robot's datum.
robot = ps.robot_description.RobotDescription(OVERLAY_PATH)
drive = robot.drives[0]
transmission = drive.joints.linkage

# Define the initial flight condition, the flap frequency, and the simulation's time
# steps. The vehicle holds its initial state for PRESCRIBED_NUM_FLAPS flaps (one
# wingbeat), so the wake can develop, and then flies freely for FREE_NUM_FLAPS flaps.
#
# The FAAV as modeled diverges in pitch: a sweep of 4, 6, and 8 m/s at 0, 5, and 10 deg
# angle of attack pitched more than 30 deg away from its start within 1 to 3 free flaps
# at every point, so the run is short. It starts at the condition the FAAV's wing was
# tested at in the wind tunnel (6 m/s and 14 deg), where the model's wing has been
# compared with the tunnel's measurements. A longer run tumbles. The problem's run
# checks (ps.run_checks.RunChecks, passed as run_checks) then warn with an
# OperatingRangeWarning as it leaves the UVLM's normal operating range (past 25 deg of
# angle of attack, for one), and once its angle of attack passes about 70 deg the UVLM's
# solve breaks down, which stops the run with a ps.run_checks.RunStoppedError naming the
# time step and the flight state. Each time step's checked values are saved in
# results.npz (run_check_*).
#
# STEPS_PER_FLAP is 54. Measured on the FAAV's wing held at 6 m/s and 14 deg (tail off,
# rigid, 5 Hz), its mean lift was 3.38, 3.26, and 3.19 N and its lift line 45.9, 49.5,
# and 51.9 mm behind the shoulder at 27, 54, and 108 time steps per flap, each halving
# changing it by about 60% of the one before: 27 is about 8% high in lift and 9 mm
# forward of converged, and 54 about 4% and 5 mm.
FLAP_FREQUENCY = 5.0
FLAP_PERIOD = 1.0 / FLAP_FREQUENCY
AIR_SPEED = 6.0
ANGLE_OF_ATTACK = 14.0
STEPS_PER_FLAP = 54
PRESCRIBED_NUM_FLAPS = 1
FREE_NUM_FLAPS = 2
DELTA_TIME = FLAP_PERIOD / STEPS_PER_FLAP
PRESCRIBED_NUM_STEPS = PRESCRIBED_NUM_FLAPS * STEPS_PER_FLAP
FREE_NUM_STEPS = FREE_NUM_FLAPS * STEPS_PER_FLAP
NUM_STEPS = PRESCRIBED_NUM_STEPS + FREE_NUM_STEPS
DURATION = NUM_STEPS * DELTA_TIME

# Define how much wake to keep, as in the shared motor example: the newest
# MAX_WAKE_FLAPS flaps of wake, or set MAX_WAKE_ROWS to None to keep the whole wake.
MAX_WAKE_FLAPS = 2
MAX_WAKE_ROWS: int | None = MAX_WAKE_FLAPS * STEPS_PER_FLAP

# Define whether to opt in to approximations that make the free flight run faster
# ("exact", "fast", or "coarse"), and the ring vortex kernels' precision ("float64", or
# "mixed" on an NVIDIA GPU). See the shared motor example for what each one changes.
APPROXIMATIONS = "coarse"
KERNEL_PRECISION = "float64"

# Define whether to run the solver on its array path, which is faster and gives the same
# results to round off.
USE_ARRAYS = True

# Define the longest MuJoCo step. Each time step is split into the fewest equal MuJoCo
# steps no longer than it, and the robot is integrated over them with RK4. The motor's
# feedback loop sets how long a step can be: the problem warns if this is above the
# longest step at which RK4 keeps it stable (about 0.31 ms with the FAAV's gains).
MUJOCO_STEP = 2.5e-4

# Define whether to save each run, as the shared motor example does: right after the
# simulation, before any plots open, in its own folder, saved_results/<this script's
# name>/<date and time>_wake_<MAX_WAKE_ROWS>/, next to this script (git ignores
# saved_results). The folder holds metadata.json (the run's settings, the robot's mass,
# and the parameter files' contents), results.npz (the run's time histories), and this
# script's figures and renderings. The whole solved solver can't be saved yet for the
# robot model.
SAVE_RESULTS = True

# The vehicle's mass is the robot's, every body of its MuJoCo model (the problem takes
# its mass and inertia from the robot). The Airplane's weight must equal its mass times
# the gravitational acceleration, which the problem checks.
GRAVITY = 9.80665
ROBOT_MASS = float(np.sum(robot.model.body_mass))
ROBOT_WEIGHT = ROBOT_MASS * GRAVITY
print(f"The robot's mass is {ROBOT_MASS * 1e3:.1f} g.")

# Define the trajectory that the motor follows: it turns at a constant speed, starting
# with the gearbox crank at a quarter turn, as in the shared motor example. The robot's
# drive starts there too: the problem poses the robot's linkage at the reference's first
# motor position.
GEAR_RATIO = transmission.gear_ratio
flap_reference = ps.flap_drive.FlapReference.constant_velocity(
    start_position=GEAR_RATIO * np.pi / 2.0,
    velocity=GEAR_RATIO * 2.0 * np.pi * FLAP_FREQUENCY,
    duration=DURATION,
    period=FLAP_PERIOD,
)
START_FLAP_ANGLE_DEG = float(
    np.rad2deg(transmission.evaluate_angle(flap_reference.positions[0]))
)

# Build the Airplane from the robot and its wings file. build_multibody_airplane slices
# each main wing from its CAD parts (its leading edge and membrane) and each tail
# surface from its CAD bodies, and places them on the robot, relative to CgP1 (the
# robot's center of mass with its wings level), with every plane of symmetry at the
# robot's centerline. Each main Wing starts at its membrane's inboard edge, no nearer
# the centerline than the centerline gap (5 mm), and flaps about its pivot. The Airplane
# is built at the drive's starting flap angle, and its movement starts from the Airplane
# with the wings level.
built_airplane = ps.multibody_airplane.build_multibody_airplane(
    robot,
    flap_angles_deg=[START_FLAP_ANGLE_DEG],
    weight=ROBOT_WEIGHT,
    name="FAAV",
)
example_airplane = built_airplane.airplane
main_wing_indices = built_airplane.drive_wing_indices[0]
for wing in example_airplane.wings:
    print(
        f"  {wing.name}: {wing.num_spanwise_panels} spanwise and "
        f"{wing.num_chordwise_panels} chordwise panels"
    )

# Define the initial flight condition. The body is pitched up by the angle of attack, so
# the vehicle starts in level flight. Gravity points down the Earth axes' z axis. Free
# flight never applies externalFX_W, so it must be zero.
example_operating_point = ps.operating_point.OperatingPoint(
    rho=1.225,
    vCg__E=AIR_SPEED,
    alpha=ANGLE_OF_ATTACK,
    beta=0.0,
    angles_E_to_BP1_izyx=(0.0, ANGLE_OF_ATTACK, 0.0),
    externalFX_W=0.0,
    nu=15.06e-6,
    g_E=(0.0, 0.0, GRAVITY),
)

example_movement = ps.movements.free_flight_movement.FreeFlightAeroelasticMovement(
    airplane_movements=[built_airplane.airplane_movement()],
    operating_point_movement=ps.movements.free_flight_operating_point_movement.FreeFlightOperatingPointMovement(
        base_operating_point=example_operating_point,
    ),
    delta_time=DELTA_TIME,
    prescribed_num_steps=PRESCRIBED_NUM_STEPS,
    free_num_steps=FREE_NUM_STEPS,
    max_wake_rows=MAX_WAKE_ROWS,
)

# Define the motor, its limits, and the controller, as in the shared motor example: the
# T-Motor AT2303 1500KV, its torque-speed and torque-current lines fit to two measured
# points and scaled to the supply voltage.
TEST_VOLTAGE = motor_parameters["test_voltage_V"]
SUPPLY_VOLTAGE = motor_parameters["supply_voltage_V"]
measured_speeds = (
    np.array(motor_parameters["measured_speeds_rpm"])
    / TEST_VOLTAGE
    / 60.0
    * 2.0
    * np.pi
)
measured_torques = np.array(motor_parameters["measured_torques_N_m"]) / TEST_VOLTAGE
measured_currents = np.array(motor_parameters["measured_currents_A"]) / TEST_VOLTAGE
speed_torque_coefficients = np.polyfit(measured_speeds, measured_torques, 1)
speed_torque_coefficients[1] *= SUPPLY_VOLTAGE
torque_current_coefficients = np.polyfit(measured_currents, measured_torques, 1)
ROTOR_INERTIA = motor_parameters["rotor_inertia_kg_m2"]
MOTOR_DAMPING = motor_parameters["damping_N_m_s_per_rad"]
PROPORTIONAL_GAIN = powertrain_parameters["feedback_gains"]["proportional"]
DERIVATIVE_GAIN = powertrain_parameters["feedback_gains"]["derivative"]

# The torque limits the saturation controller found, by time. The robot's drive calls
# the motor function at every stage of every MuJoCo step, so each time step's entry is
# the last call at or before its instant.
max_torque_possible_log: dict[float, float] = {}
saturation_controller = ps.motor_saturation.MotorSaturationController(
    speed_torque_coefficients=speed_torque_coefficients,
    torque_current_coefficients=torque_current_coefficients,
    motor_continuous_torque=motor_parameters["continuous_torque_N_m"],
    motor_peak_duration=motor_parameters["peak_duration_s"],
    esc_peak_current=motor_controller_parameters["peak_current_A"],
    esc_continuous_current=motor_controller_parameters["continuous_current_A"],
    esc_peak_duration=motor_controller_parameters["peak_duration_s"],
    gearbox_max_torque=powertrain_parameters["gearbox"]["max_torque_N_m"],
    gear_ratio=GEAR_RATIO,
    esc_max_brake_current=motor_controller_parameters["max_brake_current_A"],
)


def motor(inputs: ps.flap_drive.FlapDriveInputs) -> float:
    """The torque that the motor applies: a feedforward torque plus feedback on the
    motor's position and velocity, limited by the saturation controller."""
    torque_desired = (
        inputs.feedforward_force
        + PROPORTIONAL_GAIN
        * (inputs.desired_actuator_position - inputs.actuator_position)
        + DERIVATIVE_GAIN
        * (inputs.desired_actuator_velocity - inputs.actuator_velocity)
    )
    torque_applied, saturation_info = saturation_controller.clip_torque(
        torque_desired, inputs.actuator_velocity, inputs.time
    )
    max_torque_possible_log[inputs.time] = saturation_info.max_torque_possible
    return torque_applied


def torque_limit_at(times: np.ndarray) -> np.ndarray:
    """Returns the motor's torque limit at each of the times: the log's entry nearest
    each one (the MuJoCo steps' times land on the time steps' instants to round off)."""
    logged_times = np.array(sorted(max_torque_possible_log))
    logged_limits = np.array([max_torque_possible_log[t] for t in logged_times])
    nearest = np.clip(np.searchsorted(logged_times, times), 0, len(logged_times) - 1)
    previous = np.clip(nearest - 1, 0, len(logged_times) - 1)
    closer = np.abs(logged_times[previous] - times) < np.abs(
        logged_times[nearest] - times
    )
    return np.asarray(logged_limits[np.where(closer, previous, nearest)])


# Define the drive's FlapDrive: one motor, through the robot's crank linkage, flaps both
# main Wings. On the robot model, MuJoCo carries the rotor's and the wings' inertia (the
# rotor is its own body, and the wings are theirs), so the FlapDrive's actuator_inertia
# and wing_flap_inertia only feed its controller's feedforward. The fluid torque on the
# wings reaches the motor through the linkage, as each Wing's loads act on its own body.
WING_FLAP_INERTIA = (
    wing_parameters["leading_edge"]["flap_inertia_kg_m2"]
    + wing_parameters["membrane"]["flap_inertia_kg_m2"]
)
example_flap_drives = [
    ps.flap_drive.FlapDrive(
        wing_indices=main_wing_indices,
        transmission=transmission,
        actuator=motor,
        actuator_inertia=ROTOR_INERTIA,
        actuator_damping=MOTOR_DAMPING,
        wing_flap_inertia=len(main_wing_indices) * WING_FLAP_INERTIA,
        reference=flap_reference,
        use_position_lookup=True,
        # The previous time step's UVLM torque, not a blade element theory model.
        feedforward_aerodynamic=True,
        # The saturation controller keeps state (the motor's peak allowances), so the
        # problem saves and restores it with the robot's MuJoCo state.
        actuator_state_holders=[saturation_controller],
    )
]

# Define the Approximations: the chosen APPROXIMATIONS preset, with the chosen
# KERNEL_PRECISION.
approximations_preset = {
    "exact": ps.approximations.Approximations(),
    "fast": ps.approximations.Approximations.fast(),
    "coarse": ps.approximations.Approximations.fast_coarse(),
}[APPROXIMATIONS]
example_approximations = ps.approximations.Approximations(
    adaptive_relaxation=approximations_preset.adaptive_relaxation,
    coupling_relative_tolerance=approximations_preset.coupling_relative_tolerance,
    reuse_final_trial=approximations_preset.reuse_final_trial,
    kernel_precision=KERNEL_PRECISION,
)

# Define the problem. Each main Wing's loads act on its wing's body (wing_bodies), and
# the tail's on the airframe. Each time step, a seed pass of MuJoCo steps under the
# step's loads gives the next time step's flap angle, and in free flight the airframe is
# then iterated to agreement with the loads (the flap angle fixed across the iteration,
# so the accepted pass's crank angle can differ a little from the seed's; the problem
# keeps the difference in seed_crank_angle_differences_rad). The torsional springs use
# the membrane's areal density and the wings file's spring constants.
example_problem = ps.free_flight_multibody_flap_driven_aeroelastic_unsteady_problem.FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem(
    movement=example_movement,
    robot=robot,
    wing_bodies=built_airplane.wing_bodies,
    flap_drives=example_flap_drives,
    wing_density=wing_parameters["membrane"]["areal_density_kg_m2"],
    spring_constant_rad=wing_parameters["torsional_springs"][
        "spring_constant_N_m_per_rad"
    ],
    damping_constant_rad=wing_parameters["torsional_springs"][
        "damping_constant_N_m_s_per_rad"
    ],
    step_discards=5,
    approximations=example_approximations,
    mujoco_step_s=MUJOCO_STEP,
)
print(
    f"{example_problem.mujoco_steps_per_time_step} MuJoCo steps per time step "
    f"({DELTA_TIME / example_problem.mujoco_steps_per_time_step * 1e3:.3f} ms each)."
)

example_solver = ps.free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver(
    free_flight_unsteady_problem=example_problem,
)

simulation_start = time.perf_counter()
example_solver.run(prescribed_wake=False, show_progress=True, use_arrays=USE_ARRAYS)
simulation_run_time = time.perf_counter() - simulation_start
print(f"The simulation has finished in {simulation_run_time:.1f} s.")

# The seed pass's crank angle against the accepted pass's, at each time step (option L's
# lag between the flap angle the geometry was built at and the one the dynamics ended
# at).
crank_angle_differences_deg = np.rad2deg(
    np.array(example_problem.seed_crank_angle_differences_rad[0])
)
print(
    "The largest difference between the seed pass's and the accepted pass's crank "
    f"angle was {np.abs(crank_angle_differences_deg).max():.3e} deg."
)

# The run's histories, at each time step's instant.
step_times = np.arange(NUM_STEPS) * DELTA_TIME
max_motor_torque_possible = torque_limit_at(step_times)
operating_points = example_movement.operating_point_movement.operating_points

# Save the run (see SAVE_RESULTS above).
if SAVE_RESULTS:
    saved_at = datetime.datetime.now()
    wake_label = "full" if MAX_WAKE_ROWS is None else str(MAX_WAKE_ROWS)
    run_directory = (
        Path(__file__).resolve().parent
        / "saved_results"
        / Path(__file__).stem
        / f"{saved_at:%Y-%m-%d_%H-%M-%S}_wake_{wake_label}"
    )
    run_directory.mkdir(parents=True, exist_ok=True)

    # The loads are the first Airplane's, in wind axes (relative to CgP1 for the
    # moments), with NaNs for a time step that has none.
    saved_airplanes = [
        steady_problem.airplanes[0]
        for steady_problem in example_problem.steady_problems
    ]

    def stacked_loads(name: str) -> np.ndarray:
        """Stacks one of the first Airplane's load vectors over the time steps, with
        NaNs for a time step that has none."""
        return np.array(
            [
                (
                    np.full(3, np.nan)
                    if getattr(airplane, name) is None
                    else getattr(airplane, name)
                )
                for airplane in saved_airplanes
            ],
            dtype=float,
        )

    np.savez_compressed(
        run_directory / "results.npz",
        times_s=step_times,
        prescribed_num_steps=np.array(PRESCRIBED_NUM_STEPS),
        flap_angles_rad=np.array(example_problem.flap_angles_rad, dtype=float),
        flap_angle_derivatives_rad=np.array(
            example_problem.flap_angle_derivatives_rad, dtype=float
        ),
        flap_angle_second_derivatives_rad=np.array(
            example_problem.flap_angle_second_derivatives_rad, dtype=float
        ),
        motor_positions_rad=np.array(
            example_problem.flap_actuator_positions, dtype=float
        ),
        motor_velocities_rad=np.array(
            example_problem.flap_actuator_velocities, dtype=float
        ),
        motor_accelerations_rad=np.array(
            example_problem.flap_actuator_accelerations, dtype=float
        ),
        motor_torques_N_m=np.array(example_problem.flap_actuator_forces, dtype=float),
        motor_max_torques_N_m=max_motor_torque_possible[np.newaxis, :],
        fluid_torques_N_m=np.array(example_problem.flap_fluid_torques, dtype=float),
        seed_crank_angle_differences_rad=np.array(
            example_problem.seed_crank_angle_differences_rad, dtype=float
        ),
        # The run checks' values at each time step (NaN where not measured).
        run_check_angles_of_attack_deg=np.array(
            example_problem.run_check_angles_of_attack_deg, dtype=float
        ),
        run_check_largest_strengths=np.array(
            example_problem.run_check_largest_strengths, dtype=float
        ),
        run_check_strength_growths=np.array(
            example_problem.run_check_strength_growths, dtype=float
        ),
        run_check_condition_numbers=np.array(
            example_problem.run_check_condition_numbers, dtype=float
        ),
        deformation_angles_y_rad=np.array(
            [
                example_problem.listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[wing_index]
                for wing_index in main_wing_indices
            ],
            dtype=float,
        ),
        speeds_m_per_s=np.array(
            [point.vCg__E for point in operating_points], dtype=float
        ),
        alphas_deg=np.array([point.alpha for point in operating_points], dtype=float),
        betas_deg=np.array([point.beta for point in operating_points], dtype=float),
        angles_E_to_BP1_izyx_deg=np.array(
            [point.angles_E_to_BP1_izyx for point in operating_points], dtype=float
        ),
        omegas_BP1__E_deg_per_s=np.array(
            [point.omegas_BP1__E for point in operating_points], dtype=float
        ),
        positions_CgP1_E_Eo_m=np.array(
            [point.CgP1_E_Eo for point in operating_points], dtype=float
        ),
        forces_W_N=stacked_loads("forces_W"),
        moments_W_CgP1_N_m=stacked_loads("moments_W_CgP1"),
        force_coefficients_W=stacked_loads("forceCoefficients_W"),
        moment_coefficients_W_CgP1=stacked_loads("momentCoefficients_W_CgP1"),
    )

    # Record the git commit the run used, if this script is in a git repository.
    try:
        git_commit: str | None = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None

    # Record the installed Ptera Software version, if it is installed.
    try:
        pterasoftware_version: str | None = importlib.metadata.version("pterasoftware")
    except importlib.metadata.PackageNotFoundError:
        pterasoftware_version = None

    metadata = {
        "example": Path(__file__).name,
        "saved_at": saved_at.isoformat(timespec="seconds"),
        "simulation_run_time_s": simulation_run_time,
        "pterasoftware_version": pterasoftware_version,
        "git_commit": git_commit,
        "flap_frequency_hz": FLAP_FREQUENCY,
        "air_speed_m_per_s": AIR_SPEED,
        "angle_of_attack_deg": ANGLE_OF_ATTACK,
        "steps_per_flap": STEPS_PER_FLAP,
        "prescribed_num_flaps": PRESCRIBED_NUM_FLAPS,
        "free_num_flaps": FREE_NUM_FLAPS,
        "delta_time_s": DELTA_TIME,
        "num_steps": NUM_STEPS,
        "max_wake_flaps": MAX_WAKE_FLAPS,
        "max_wake_rows": MAX_WAKE_ROWS,
        "use_arrays": USE_ARRAYS,
        "approximations": APPROXIMATIONS,
        "kernel_precision": KERNEL_PRECISION,
        "mujoco_step_s": MUJOCO_STEP,
        "mujoco_steps_per_time_step": example_problem.mujoco_steps_per_time_step,
        "mass_kg": ROBOT_MASS,
        "I_BP1_CgP1_kg_m2": np.asarray(example_problem.I_BP1_CgP1).tolist(),
        "wing_density_kg_per_m2": example_problem.wing_density,
        "spring_constant_rad": example_problem.spring_constant_rad,
        "damping_constant_rad": example_problem.damping_constant_rad,
        "use_analytical_spring_solver": example_problem.use_analytical_spring_solver,
        "flap_drive_wing_indices": [
            list(flap_drive.wing_indices) for flap_drive in example_problem.flap_drives
        ],
        "main_wing_indices": list(main_wing_indices),
        "wing_bodies": list(built_airplane.wing_bodies),
        "robot_mass_report": list(robot.mass_report),
        "parameter_files": loaded_parameters,
    }
    with open(run_directory / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"Saved the run to {run_directory}.")

# Log the loads, and the vehicle's initial and final six-degree-of-freedom state.
ps.output.log_results(solver=example_solver)

# The plots below are the shared motor example's.
on_steps = flap_reference.times <= step_times[-1]
reference_times = flap_reference.times[on_steps]

motor_pos_des = flap_reference.positions[on_steps]
motor_velo_des = flap_reference.velocities[on_steps]
motor_accel_des = flap_reference.accelerations[on_steps]

phi_des = np.array([transmission.evaluate_angle(q) for q in motor_pos_des])
jacobian_des = np.array([transmission.evaluate_jacobian(q) for q in motor_pos_des])
hessian_des = np.array([transmission.evaluate_hessian(q) for q in motor_pos_des])
phi_dot_des = jacobian_des * motor_velo_des
phi_ddot_des = hessian_des * motor_velo_des**2 + jacobian_des * motor_accel_des

phi_actual = np.array(example_problem.flap_angles_rad[0])
phi_dot_actual = np.array(example_problem.flap_angle_derivatives_rad[0])
phi_ddot_actual = np.array(example_problem.flap_angle_second_derivatives_rad[0])
motor_pos_actual = np.array(example_problem.flap_actuator_positions[0])
motor_velo_actual = np.array(example_problem.flap_actuator_velocities[0])
motor_accel_actual = np.array(example_problem.flap_actuator_accelerations[0])
motor_torque_applied = np.array(example_problem.flap_actuator_forces[0])

# Plot the wing kinematics.
wing_figure, wing_axes = plt.subplots(
    3, 1, figsize=(10, 9), sharex=True, num="Wing Kinematics"
)
for axis, desired, actual, color, label in (
    (wing_axes[0], phi_des, phi_actual, "b", "Wing Position [rad]"),
    (wing_axes[1], phi_dot_des, phi_dot_actual, "r", "Wing Velocity [rad/sec]"),
    (
        wing_axes[2],
        phi_ddot_des,
        phi_ddot_actual,
        "g",
        "Wing Acceleration [rad/sec^2]",
    ),
):
    axis.plot(step_times, actual, color + "-", linewidth=3.0, alpha=0.5, label="Actual")
    axis.plot(reference_times, desired, "k:", linewidth=1.5, zorder=3, label="Desired")
    axis.axvline(PRESCRIBED_NUM_STEPS * DELTA_TIME, color="0.5", linestyle="--")
    axis.set_ylabel(label)
    axis.legend(loc="best")
    axis.grid(True)
wing_axes[0].set_title("Wing Kinematics (dashed line: start of free flight)")
wing_axes[2].set_xlabel("Time [s]")
wing_figure.tight_layout()

# Plot the motor dynamics.
motor_figure, motor_axes = plt.subplots(
    4, 1, figsize=(10, 12), sharex=True, num="Motor Dynamics"
)
for axis, desired, actual, color, label in (
    (motor_axes[0], motor_pos_des, motor_pos_actual, "b", "Motor Position [rad]"),
    (
        motor_axes[1],
        motor_velo_des,
        motor_velo_actual,
        "r",
        "Motor Velocity [rad/sec]",
    ),
    (
        motor_axes[2],
        motor_accel_des,
        motor_accel_actual,
        "g",
        "Motor Acceleration [rad/sec^2]",
    ),
):
    axis.plot(step_times, actual, color + "-", linewidth=3.0, alpha=0.5, label="Actual")
    axis.plot(reference_times, desired, "k:", linewidth=1.5, zorder=3, label="Desired")
    axis.set_ylabel(label)
    axis.legend(loc="best")
    axis.grid(True)
motor_axes[0].set_title("Motor Trajectory")
motor_axes[3].plot(
    step_times,
    motor_torque_applied,
    color=(0.47, 0.67, 0.19),
    linewidth=1.5,
    label="Applied Torque",
)
motor_axes[3].plot(
    step_times,
    max_motor_torque_possible,
    "k",
    linewidth=1.0,
    label="Max Possible Torque",
)
motor_axes[3].plot(step_times, -max_motor_torque_possible, "k", linewidth=1.0)
motor_axes[3].set_ylabel("Motor Torque [Nm]")
motor_axes[3].set_xlabel("Time [s]")
motor_axes[3].legend(loc="best")
motor_axes[3].grid(True)
motor_figure.tight_layout()

# Plot the motor's operating points against its peak and continuous torque-speed limits.
limits_figure, limits_axis = plt.subplots(figsize=(10, 5), num="Motor Operating Points")
no_load_speed = -speed_torque_coefficients[1] / speed_torque_coefficients[0]
speeds = np.linspace(0.0, 1.2 * no_load_speed, 200)
limits_axis.plot(
    speeds,
    [saturation_controller.max_torque_possible(s, False, False) for s in speeds],
    "k--",
    label="Peak limit",
)
limits_axis.plot(
    speeds,
    [saturation_controller.max_torque_continuous(s) for s in speeds],
    "k:",
    label="Continuous limit",
)
limits_axis.plot(
    np.abs(motor_velo_actual),
    np.abs(motor_torque_applied),
    ".",
    label="Operating points",
)
limits_axis.set_xlabel("Motor Speed [rad/sec]")
limits_axis.set_ylabel("Motor Torque [Nm]")
limits_axis.legend(loc="best")
limits_axis.grid(True)
limits_figure.tight_layout()

# Get the vehicle's state at every time step, from each time step's OperatingPoint: the
# CG's position (in Earth axes, relative to the Earth origin, in meters), the speed, the
# aerodynamic angles, the attitude (in degrees), and the body rates (in degrees per
# second). The Earth axes' z axis points down, so the altitude is -z.
state_times = np.arange(len(operating_points)) * DELTA_TIME
positions_E_Eo = np.array(
    [operating_point.CgP1_E_Eo for operating_point in operating_points]
)
downrange = positions_E_Eo[:, 0]
altitude = -positions_E_Eo[:, 2]
speeds = np.array([operating_point.vCg__E for operating_point in operating_points])
alphas = np.array([operating_point.alpha for operating_point in operating_points])
pitch_angles = np.array(
    [operating_point.angles_E_to_BP1_izyx[1] for operating_point in operating_points]
)
omegas_BP1__E = np.array(
    [operating_point.omegas_BP1__E for operating_point in operating_points]
)
free_flight_start_time = PRESCRIBED_NUM_STEPS * DELTA_TIME

# Plot the vehicle's trajectory next to the flap motion that produced it. The dashed
# line marks the start of free flight, before which the body holds its initial state.
trajectory_figure, trajectory_axes = plt.subplots(
    3, 2, figsize=(14, 11), num="Vehicle Trajectory"
)

path_axis = trajectory_axes[0, 0]
path_axis.plot(downrange, altitude, "b-", linewidth=2.0)
path_axis.plot(downrange[0], altitude[0], "go", label="Start")
path_axis.plot(
    downrange[PRESCRIBED_NUM_STEPS],
    altitude[PRESCRIBED_NUM_STEPS],
    "ks",
    label="Free flight starts",
)
path_axis.plot(downrange[-1], altitude[-1], "ro", label="End")
path_axis.set_xlabel("Downrange (Earth x) [m]")
path_axis.set_ylabel("Altitude (Earth -z) [m]")
path_axis.set_title("Flight Path")
path_axis.legend(loc="best")
path_axis.grid(True)

flap_axis = trajectory_axes[0, 1]
flap_axis.plot(
    step_times,
    np.rad2deg(example_problem.flap_angles_rad[0]),
    label="Both Wings actual (shared motor)",
)
flap_axis.plot(reference_times, np.rad2deg(phi_des), "k:", label="Desired")
flap_axis.set_ylabel("Flap Angle [deg]")
flap_axis.set_title("Flap Angles")
flap_axis.legend(loc="best")

speed_axis = trajectory_axes[1, 0]
speed_axis.plot(state_times, speeds, "r-")
speed_axis.set_ylabel("Speed [m/s]")
speed_axis.set_title("Speed")

altitude_axis = trajectory_axes[1, 1]
altitude_axis.plot(state_times, altitude, "b-")
altitude_axis.set_ylabel("Altitude [m]")
altitude_axis.set_title("Altitude")

angle_axis = trajectory_axes[2, 0]
angle_axis.plot(state_times, alphas, "g-", label="Angle of attack")
angle_axis.plot(state_times, pitch_angles, "m-", label="Pitch angle")
angle_axis.set_ylabel("Angle [deg]")
angle_axis.set_title("Angle of Attack and Pitch Angle")
angle_axis.legend(loc="best")

rate_axis = trajectory_axes[2, 1]
for component, name in enumerate(("Roll", "Pitch", "Yaw")):
    rate_axis.plot(state_times, omegas_BP1__E[:, component], label=f"{name} rate")
rate_axis.set_ylabel("Body Rate [deg/s]")
rate_axis.set_title("Body Rates")
rate_axis.legend(loc="best")

for axis in (flap_axis, speed_axis, altitude_axis, angle_axis, rate_axis):
    axis.axvline(free_flight_start_time, color="0.5", linestyle="--")
    axis.set_xlabel("Time [s]")
    axis.grid(True)
trajectory_figure.tight_layout()

# Save this script's figures into the run's folder (see SAVE_RESULTS above), before the
# drawing and the animation, which wait for key presses.
if SAVE_RESULTS:
    for figure, file_name in (
        (wing_figure, "wing_kinematics.png"),
        (motor_figure, "motor_dynamics.png"),
        (limits_figure, "motor_operating_points.png"),
        (trajectory_figure, "vehicle_trajectory.png"),
    ):
        figure.savefig(run_directory / file_name, dpi=100)

# Draw the vehicle at its final pose, in Earth axes. Press any key to close the plotter
# after it draws the output.
ps.output.draw(
    solver=example_solver,
    scalar_type="lift",
    show_streamlines=True,
    show_wake_vortices=False,
    save=True,
)
if SAVE_RESULTS:
    shutil.copy2("draw.webp", run_directory / "draw.webp")

# Animate the vehicle flying along its computed trajectory, producing an animated WebP
# saved in the current directory (and copied into the run's folder when the run is
# saved). Press any key, after orienting the view, to begin the animation.
ps.output.animate(
    unsteady_solver=example_solver,
    scalar_type="lift",
    show_wake_vortices=True,
    save=True,
)
if SAVE_RESULTS:
    shutil.copy2("animate.webp", run_directory / "animate.webp")

# Plot the loads and the vehicle's six-degree-of-freedom state against time. With
# show=True, this also shows the figures above, all at once.
ps.output.plot_results_versus_time(
    unsteady_solver=example_solver,
    show=True,
    save=True,
)

# Copy the result plots, which are named after the Airplane, into the run's folder.
if SAVE_RESULTS:
    airplane_file_name = example_airplane.name.lower().replace(" ", "_")
    for plot_path in Path(".").glob(f"{airplane_file_name}_*.png"):
        shutil.copy2(plot_path, run_directory / plot_path.name)
