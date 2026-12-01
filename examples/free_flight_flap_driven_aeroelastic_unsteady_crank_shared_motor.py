"""Demonstrates running Ptera Software's
FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver with the blade element theory
code's FAAV small (0.86 meter span) flapping wing, whose two halves are both driven by
one motor, gearbox, and crank linkage, as on the FAAV, while the vehicle flies freely.

This is the free flight version of the
flap_driven_aeroelastic_unsteady_crank_shared_motor example. The wing, the crank
linkage, the motor, its limits, and the controller are the same. What changes is that
the vehicle is no longer held at a fixed flight condition: after a prescribed phase that
lets the wake develop, MuJoCo integrates its six-degree-of-freedom rigid body dynamics
under the aerodynamic loads, gravity, and its mass and inertia. A V-tail is added for
pitch stability.

One FlapDrive flaps both Wings, so both Wings always have the same flap angle. Its motor
carries both Wings: the problem sums the two Wings' fluid torques about the flap axis,
and the FlapDrive's wing_flap_inertia is the two Wings' combined inertia.

The airframe's mass, inertia, and V-tail below are placeholders, sized for a vehicle of
this span (the mass is about what the wing can carry at this airspeed), and the initial
flight condition is not trimmed, so the vehicle will climb, sink, or pitch. Replace them
with the FAAV's measured values.

What the rigid body dynamics don't include: MuJoCo models the vehicle as one rigid body
with constant mass and inertia, so the motor's reaction torque on the airframe, the
flapping wings' inertial loads on the airframe, and the movement of the CG as the wings
flap are not modeled. See FreeFlightFlapDrivenAeroelasticUnsteadyProblem and
docs/FLAP_DRIVE.md.

The script will likely take a few minutes to run.
"""

import datetime
import importlib.metadata
import json
import shutil
import subprocess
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

# Load the hardware's parameters from the JSON files in this robot's folder, robots/faav
# (the FAAV's parameters, shared by its flap driven examples): the FAAV small wing's
# outline and mass (faav_small_wing.json), the powertrain's motor, motor controller,
# gearbox, and feedback gains (faav_at2303_1500kv_powertrain.json), and the crank
# linkage's geometry (faav_crank_linkage.json). Edit those files to change the hardware,
# or load faav_large_wing.json for the FAAV's 530 millimeter wing. The flight condition
# and the simulation's settings are defined in this script, below.
PARAMETERS_DIRECTORY = Path(__file__).resolve().parent.parent / "robots" / "faav"


# This records every parameter file this script loads, by name, for the saved run's
# metadata.
loaded_parameters: dict[str, dict[str, Any]] = {}


def load_parameters(file_name: str) -> dict[str, Any]:
    """Loads one of the JSON files of parameters in PARAMETERS_DIRECTORY."""
    with open(PARAMETERS_DIRECTORY / file_name, encoding="utf-8") as file:
        parameters: dict[str, Any] = json.load(file)
    loaded_parameters[file_name] = parameters
    return parameters


wing_parameters = load_parameters("faav_small_wing.json")
powertrain_parameters = load_parameters("faav_at2303_1500kv_powertrain.json")
motor_parameters = powertrain_parameters["motor"]
motor_controller_parameters = powertrain_parameters["motor_controller"]
crank_parameters = load_parameters("faav_crank_linkage.json")

# Define the initial flight condition, the flap frequency, and the simulation's time
# steps. The time step is set by the number of time steps per flap, STEPS_PER_FLAP, so
# the flap stays equally well resolved at any flap frequency. Keep it at about 20 or
# more: each time step sheds one row of wake panels, and the torsional springs' sampled
# forcing loses accuracy as the time step grows relative to the flap period. The vehicle
# holds its initial state for PRESCRIBED_NUM_FLAPS flaps (one wingbeat), so the wake can
# develop, and then flies freely for FREE_NUM_FLAPS flaps.
FLAP_FREQUENCY = 5.0
FLAP_PERIOD = 1.0 / FLAP_FREQUENCY
AIR_SPEED = 6.0
ANGLE_OF_ATTACK = 15.0
STEPS_PER_FLAP = 27
PRESCRIBED_NUM_FLAPS = 1
FREE_NUM_FLAPS = 10
DELTA_TIME = FLAP_PERIOD / STEPS_PER_FLAP
PRESCRIBED_NUM_STEPS = PRESCRIBED_NUM_FLAPS * STEPS_PER_FLAP
FREE_NUM_STEPS = FREE_NUM_FLAPS * STEPS_PER_FLAP
NUM_STEPS = PRESCRIBED_NUM_STEPS + FREE_NUM_STEPS
DURATION = NUM_STEPS * DELTA_TIME

# Define how much wake to keep. Every time step sheds one row of wake ring vortices
# behind each Wing, and each row interacts with every other, so without a limit each
# time step costs more than the last, and a long run slows down sharply. Keeping only
# the newest MAX_WAKE_FLAPS flaps of wake caps that cost, so the run time grows about
# linearly with the flight time. The oldest rows, which are far behind the vehicle (or,
# near hover, piled up under it), are dropped. Raise it for more accuracy, or set
# MAX_WAKE_ROWS to None to keep the whole wake.
MAX_WAKE_FLAPS = 2
MAX_WAKE_ROWS: int | None = MAX_WAKE_FLAPS * STEPS_PER_FLAP
# MAX_WAKE_ROWS: int | None = None

# Define whether to opt in to approximations that make the free flight run faster. See
# ps.approximations.Approximations for what each one changes and what was measured for
# it. Measured on this vehicle (2 held and 6 free flaps at hover, 1 m/s, 3 m/s, and 6
# m/s, perfect tracking). Set it to one of:
#   - "exact": no approximations, so the results are exactly the reference results.
#   - "fast": Approximations.fast(), about 12% to 19% faster, with free flight drift
#     below what a 1e-12 m/s change in the air speed already causes.
#   - "coarse": Approximations.fast_coarse(), about 17% to 24% faster, but its free
#     flight drift can exceed that, so use it where speed matters more than matching the
#     exact run closely.
APPROXIMATIONS = "coarse"

# Define the ring vortex kernels' precision (Approximations' kernel_precision). Set it
# to one of:
#   - "float64": every induced velocity on the CPU in float64 (the reference results).
#   - "mixed": the wake's and the Wings' induced velocities on an NVIDIA GPU, in float32
#     except the point and leg pairs close to a leg, which stay float64. It needs CuPy
#     and a CUDA GPU (pip install -r requirements_gpu.txt), and the run raises an error
#     at its start without them. Each velocity differs from float64's by about 1e-6 of
#     the largest velocity, which in free flight acts like a change of about 1e-6 to
#     1e-5 m/s in the air speed. Measured on this example with USE_ARRAYS on, on an RTX
#     5070 Ti: about 1.3 to 1.4 times faster with the 2 flap wake, and more with longer
#     wakes (3.7 times with a 6 flap wake).
KERNEL_PRECISION = "float64"

# Define whether to run the solver on its array path (run's use_arrays). The array path
# computes each time step's geometry, loads, wake, and springs as arrays rather than
# from the Airplane, Wing, and Panel objects, and gives the same results to round off
# (in free flight, a flapping run's own sensitivity can grow that, as any change of one
# unit in the last place would). On this example it runs about 1.8 to 1.9 times faster
# than the default (False) and holds several times less memory per time step. Every
# object is still available after the run: each time step's is built from the arrays the
# first time it is read.
USE_ARRAYS = True

# Define whether to save each run. A run is saved right after the simulation, before any
# plots open, in its own folder, saved_results/<this script's name>/<date and
# time>_wake_<MAX_WAKE_ROWS>/, next to this script (git ignores saved_results), so no
# run is ever overwritten. The folder always holds:
#
# - metadata.json, the run's settings: the flight condition, the time steps and the wake
#   limit, whether it used the array path and which approximations, the mass properties,
#   the torsional springs, the FlapDrives' Wings, the hardware parameter files'
#   contents, the simulation's run time, and the Ptera Software version and git commit.
# - results.npz, the run's time histories, a few hundred kilobytes: each FlapDrive's
#   flap and motor histories, its torque limit, and the fluid torque on its Wings, each
#   main Wing's twist, the body's state, and the loads. Load it with numpy.load, or plot
#   one or more runs with scripts/plot_saved_flap_runs.py.
#
# When the script runs through its windows, the folder also gets this script's figures
# (wing_kinematics.png, motor_dynamics.png, motor_operating_points.png, and
# vehicle_trajectory.png), the drawing (draw.webp), the animation (animate.webp), and
# the result plots (named after the Airplane). The drawing, the animation, and the
# result plots are also written to the current directory, as before.
#
# With SAVE_FULL_SOLVER, the folder also holds solver.psz, the whole solved solver (load
# it with ps.load), which can redraw and reanimate the run but is large (it stores every
# time step's Panels and wake).
SAVE_RESULTS = True
SAVE_FULL_SOLVER = False

# Define the airframe's mass properties. These are placeholders. The mass is about what
# the two wings (0.165 square meters in all) can carry at 6 meters per second with a
# lift coefficient near 0.8. The inertia is the
# free_flight_flap_driven_aeroelastic_unsteady_crank example's, scaled by this vehicle's
# mass and by the square of its smaller span. The rigid body keeps them constant, so
# they should include the wings and the motor, for example at the wings' mean flap
# angle.
GRAVITY = 9.80665
ROBOT_MASS = 0.3
ROBOT_WEIGHT = ROBOT_MASS * GRAVITY
I_BP1_CgP1 = (
    (0.0114, 0.0, -0.0034),
    (0.0, 0.0296, 0.0),
    (-0.0034, 0.0, 0.0376),
)

# Define the powertrain. A motor turns a gearbox, whose output turns the gearbox crank
# of a crank linkage. A rigid link joins the gearbox crank to a wing crank that turns
# with the Wing. The linkage's geometry is given in the plane of the flap. See the
# flap_driven_aeroelastic_unsteady_crank example for more about the options here.
GEAR_RATIO = powertrain_parameters["gearbox"]["gear_ratio"]
TRAJECTORY_CONVERSION = "analytical"
transmission = ps.crank_linkage.CrankLinkage(
    gearbox_to_shoulder_y=crank_parameters["gearbox_to_shoulder_y_m"],
    gearbox_to_shoulder_z=crank_parameters["gearbox_to_shoulder_z_m"],
    wing_crank_length=crank_parameters["wing_crank_length_m"],
    wing_crank_angle_offset_rad=np.deg2rad(
        crank_parameters["wing_crank_angle_offset_deg"]
    ),
    gearbox_crank_length=crank_parameters["gearbox_crank_length_m"],
    linkage_length=crank_parameters["linkage_length_m"],
    gear_ratio=GEAR_RATIO,
    derivative_method=TRAJECTORY_CONVERSION,
)

# Find the linkage's stroke by sampling its forward kinematics over one turn of the
# gearbox crank.
min_flap_angle_rad, max_flap_angle_rad = transmission.angle_range()
WING_BEAT_AMPLITUDE_RAD = max_flap_angle_rad - min_flap_angle_rad
DIHEDRAL_RAD = (max_flap_angle_rad + min_flap_angle_rad) / 2.0

# Define the trajectory that the motor follows: it turns at a constant speed, starting
# with the gearbox crank at a quarter turn, so the wing's turnarounds land at the
# linkage's dead centers. The reference's period is the flap's period, one turn of the
# gearbox crank, which is GEAR_RATIO turns of the motor. It sets the window of the cycle
# averaged results.
flap_reference = ps.flap_drive.FlapReference.constant_velocity(
    start_position=GEAR_RATIO * np.pi / 2.0,
    velocity=GEAR_RATIO * 2.0 * np.pi * FLAP_FREQUENCY,
    duration=DURATION,
    period=FLAP_PERIOD,
)

# Define the main Wing as the FAAV's small wing (the blade element theory code's
# calcFAAVWingGeom), whose outline and mass are in faav_small_wing.json. Its leading and
# trailing edge points are in millimeters, for the code's base wing of the outline
# reference length (two 330 millimeter wings), with the shoulder at the origin, the x
# axis pointing aft, and the y axis pointing out along the span. That code scales them
# to a wingspan of 2 * (spar length + shoulder offset) meters (here a 430 millimeter
# spar per side, with no offset from the shoulder), so SCALE_M_PER_MM converts them to
# meters at that wingspan. The leading edge is straight. The trailing edge starts half
# the wing's length aft of the shoulder, runs straight out to half the wing's length,
# and then curves around a quarter circle to the tip, where it meets the leading edge.
WINGSPAN = 2.0 * (
    wing_parameters["spar_length_m"] + wing_parameters["shoulder_offset_m"]
)
SCALE_M_PER_MM = WINGSPAN / wing_parameters["outline_reference_length_m"] / 1000.0
leading_edge_x_mm = wing_parameters["leading_edge_x_mm"]
leading_edge_y_mm = wing_parameters["leading_edge_y_mm"]
trailing_edge_x_mm = wing_parameters["trailing_edge_x_mm"]
trailing_edge_y_mm = wing_parameters["trailing_edge_y_mm"]

# Put a WingCrossSection at every spanwise station where the leading or the trailing
# edge has a point, so that the Wing's straight edges between WingCrossSections trace
# the outline's points exactly. A leading edge point within MERGE_TOLERANCE_MM of a
# trailing edge point is merged into that point's station instead of making a
# WingCrossSection a few millimeters wide. (The FAAV wing's only leading edge points are
# at its root and tip, which are also trailing edge points.)
MERGE_TOLERANCE_MM = wing_parameters["meshing"]["merge_tolerance_mm"]
station_y_mm = sorted(
    set(trailing_edge_y_mm)
    | {
        y
        for y in leading_edge_y_mm
        if min(abs(y - other) for other in trailing_edge_y_mm) > MERGE_TOLERANCE_MM
    }
)
station_leading_edge_x_mm = np.interp(
    station_y_mm, leading_edge_y_mm, leading_edge_x_mm
)
station_trailing_edge_x_mm = np.interp(
    station_y_mm, trailing_edge_y_mm, trailing_edge_x_mm
)

# The FAAV wing's chord is zero at the tip, where its leading and trailing edges meet,
# but a WingCrossSection's chord must be positive, so the tip WingCrossSection gets a
# small chord (ROOT_CHORD, the smallest chord a station can have) instead. Each section
# between WingCrossSections gets spanwise panels about SPANWISE_PANEL_WIDTH wide.
ROOT_CHORD = wing_parameters["meshing"]["root_chord_m"]
SPANWISE_PANEL_WIDTH = wing_parameters["meshing"]["spanwise_panel_width_m"]
wing_cross_sections = []
for i, y_mm in enumerate(station_y_mm):
    chord = max(
        (station_trailing_edge_x_mm[i] - station_leading_edge_x_mm[i]) * SCALE_M_PER_MM,
        ROOT_CHORD,
    )
    last = i == len(station_y_mm) - 1
    if i == 0:
        Lp_Wcsp_Lpp = (0.0, 0.0, 0.0)
    else:
        Lp_Wcsp_Lpp = (
            (station_leading_edge_x_mm[i] - station_leading_edge_x_mm[i - 1])
            * SCALE_M_PER_MM,
            (y_mm - station_y_mm[i - 1]) * SCALE_M_PER_MM,
            0.0,
        )
    num_spanwise_panels = None
    if not last:
        section_width = (station_y_mm[i + 1] - y_mm) * SCALE_M_PER_MM
        num_spanwise_panels = max(1, round(section_width / SPANWISE_PANEL_WIDTH))
    wing_cross_sections.append(
        ps.geometry.wing_cross_section.WingCrossSection(
            num_spanwise_panels=num_spanwise_panels,
            chord=chord,
            Lp_Wcsp_Lpp=Lp_Wcsp_Lpp,
            angles_Wcsp_to_Wcs_ixyz=(0.0, 0.0, 0.0),
            control_surface_symmetry_type="symmetric",
            control_surface_hinge_point=0.75,
            control_surface_deflection=0.0,
            spanwise_spacing=None if last else "uniform",
            airfoil=ps.geometry.airfoil.Airfoil(name=wing_parameters["airfoil"]),
        )
    )

# Define the FAAV wing's mass properties, which have two parts (see
# faav_small_wing.json). The leading edge is a flat carbon fiber plate (the blade
# element theory code's leading_edge_shape = 1), and the membrane has the FAAV membrane
# areal density from that code's BET_plotter. Both parts' masses and inertias about the
# shoulder are computed as in that code's precomputeWingGeometry. The motor flaps the
# whole wing, so each Wing's inertia, WING_FLAP_INERTIA, is the sum of the plate's and
# the membrane's. The torsional springs twist each strip about its leading edge, where
# the plate sits, so the plate adds almost nothing to their twist inertia, and the
# springs get only the membrane: wing_density is the membrane's areal density. (The
# torsional spring model currently triples every strip's mass. See item 3 of
# docs/FLAP_DRIVE_TODO.md.)
leading_edge_parameters = wing_parameters["leading_edge"]
membrane_parameters = wing_parameters["membrane"]
WING_FLAP_INERTIA = (
    leading_edge_parameters["flap_inertia_kg_m2"]
    + membrane_parameters["flap_inertia_kg_m2"]
)
WING_DENSITY = membrane_parameters["areal_density_kg_m2"]

# The FAAV wing flaps about an axis through its shoulder, the origin of its points,
# parallel to the x axis. As on the FAAV, the two Wings' roots, and so their shoulders,
# are 25.3 millimeters apart (center to center), so each root is ROOT_OFFSET_Y from the
# plane of symmetry, and each Wing flaps about its own root's leading edge point (the
# default rotation point). Because the root is off the plane, the Airplane splits the
# symmetric Wing into two Wings that can flap separately. The two roots' bound vortices
# spin in opposite directions, and close together they can throw the free wake's root
# vertices out of place (see item 24 of docs/FLAP_DRIVE_TODO.md), so check the wake near
# the plane of symmetry if you move the roots closer together.
ROOT_OFFSET_Y = wing_parameters["meshing"]["root_offset_y_m"]

# Define the V-tail, a rigid tail for pitch stability, 0.6 meters behind the wing's
# root. Its size and position are placeholders, scaled from the pterosaur's V-tail. It
# sits on the plane of symmetry, so it stays one Wing that is mirrored about that plane,
# and it isn't split into strips, because it doesn't deform.
v_tail = ps.geometry.wing.Wing(
    wing_cross_sections=[
        ps.geometry.wing_cross_section.WingCrossSection(
            num_spanwise_panels=6,
            chord=0.12,
            Lp_Wcsp_Lpp=(0.0, 0.0, 0.0),
            angles_Wcsp_to_Wcs_ixyz=(0.0, 0.0, 0.0),
            control_surface_symmetry_type="symmetric",
            control_surface_hinge_point=0.75,
            control_surface_deflection=0.0,
            spanwise_spacing="uniform",
            airfoil=ps.geometry.airfoil.Airfoil(name="naca0012"),
        ),
        ps.geometry.wing_cross_section.WingCrossSection(
            num_spanwise_panels=None,
            chord=0.08,
            Lp_Wcsp_Lpp=(0.04, 0.16, 0.0),
            angles_Wcsp_to_Wcs_ixyz=(0.0, 0.0, 0.0),
            control_surface_symmetry_type="symmetric",
            control_surface_hinge_point=0.75,
            control_surface_deflection=0.0,
            spanwise_spacing=None,
            airfoil=ps.geometry.airfoil.Airfoil(name="naca0012"),
        ),
    ],
    name="V-Tail",
    Ler_Gs_Cgs=(0.6, 0.0, 0.0),
    angles_Gs_to_Wn_ixyz=(0.0, -5.0, 0.0),
    symmetric=True,
    mirror_only=False,
    symmetryNormal_G=(0.0, 1.0, 0.0),
    symmetryPoint_G_Cg=(0.0, 0.0, 0.0),
    explode_into_strips=False,
    num_chordwise_panels=4,
    chordwise_spacing="uniform",
)

# The Airplane's weight must equal its mass times the gravitational acceleration, which
# the problem checks.
example_airplane = ps.geometry.airplane.Airplane(
    wings=[
        ps.geometry.wing.Wing(
            wing_cross_sections=wing_cross_sections,
            name="Main Wing",
            Ler_Gs_Cgs=(
                station_leading_edge_x_mm[0] * SCALE_M_PER_MM,
                ROOT_OFFSET_Y,
                0.0,
            ),
            angles_Gs_to_Wn_ixyz=(np.rad2deg(DIHEDRAL_RAD), 0.0, 0.0),
            symmetric=True,
            mirror_only=False,
            symmetryNormal_G=(0.0, 1.0, 0.0),
            symmetryPoint_G_Cg=(0.0, 0.0, 0.0),
            explode_into_strips=True,
            num_chordwise_panels=6,
            chordwise_spacing="uniform",
        ),
        v_tail,
    ],
    name="Example Airplane",
    Cg_GP1_CgP1=(0.0, 0.0, 0.0),
    weight=ROBOT_WEIGHT,
)

# The main Wing has type 5 symmetry, so the Airplane split it into the Wing and a
# reflected Wing (indices 0 and 1). The V-tail is index 2. Each main Wing gets a
# FlapDrivenAeroelasticWingMovement, built around its own WingCrossSections. A
# FlapDrivenAeroelasticWingMovement can't prescribe a flap motion: its angular motion
# parameters (such as ampAnglesYZ_Gs_to_Wn_ixyz) take only the y and z components, and
# the x (flap) component is held static. The FlapDrives' references are the only
# definition of the flap trajectory.
main_wing_indices = (0, 1)
wing_movements: list[
    ps.movements.aeroelastic_wing_movement.AeroelasticWingMovement
    | ps.movements.wing_movement.WingMovement
] = []
for wing_index in main_wing_indices:
    wing = example_airplane.wings[wing_index]
    wing_movements.append(
        ps.movements.flap_driven_aeroelastic_wing_movement.FlapDrivenAeroelasticWingMovement(
            base_wing=wing,
            wing_cross_section_movements=[
                ps.movements.aeroelastic_wing_cross_section_movement.AeroelasticWingCrossSectionMovement(
                    base_wing_cross_section=wing_cross_section,
                )
                for wing_cross_section in wing.wing_cross_sections
            ],
        )
    )

# The V-tail doesn't move or deform, so it gets a plain WingMovement.
v_tail_wing = example_airplane.wings[2]
wing_movements.append(
    ps.movements.wing_movement.WingMovement(
        base_wing=v_tail_wing,
        wing_cross_section_movements=[
            ps.movements.wing_cross_section_movement.WingCrossSectionMovement(
                base_wing_cross_section=wing_cross_section,
            )
            for wing_cross_section in v_tail_wing.wing_cross_sections
        ],
    )
)

example_airplane_movement = (
    ps.movements.aeroelastic_airplane_movement.AeroelasticAirplaneMovement(
        base_airplane=example_airplane,
        wing_movements=wing_movements,
    )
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

# The FreeFlightOperatingPointMovement holds only the initial OperatingPoint. The solver
# adds one OperatingPoint per time step from the rigid body dynamics.
example_operating_point_movement = (
    ps.movements.free_flight_operating_point_movement.FreeFlightOperatingPointMovement(
        base_operating_point=example_operating_point,
    )
)

example_movement = ps.movements.free_flight_movement.FreeFlightAeroelasticMovement(
    airplane_movements=[example_airplane_movement],
    operating_point_movement=example_operating_point_movement,
    delta_time=DELTA_TIME,
    prescribed_num_steps=PRESCRIBED_NUM_STEPS,
    free_num_steps=FREE_NUM_STEPS,
    max_wake_rows=MAX_WAKE_ROWS,
)

# Define the motor. This is the T-Motor AT2303 1500KV (motor 4), measured at 7.2 V and
# run at 16 V. Its torque-speed line and its torque-current line are fit to the same two
# measured points as in the blade element theory motor limit simulation, with each value
# divided by the test voltage before fitting, and the torque-speed line's intercept is
# then scaled up to the supply voltage. The motor's, motor controller's, and gearbox's
# values are in faav_at2303_1500kv_powertrain.json.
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
MOTOR_CONTINUOUS_TORQUE = motor_parameters["continuous_torque_N_m"]
MOTOR_PEAK_DURATION = motor_parameters["peak_duration_s"]
ESC_PEAK_CURRENT = motor_controller_parameters["peak_current_A"]
ESC_CONTINUOUS_CURRENT = motor_controller_parameters["continuous_current_A"]
ESC_PEAK_DURATION = motor_controller_parameters["peak_duration_s"]
ESC_MAX_BRAKE_CURRENT = motor_controller_parameters["max_brake_current_A"]
GEARBOX_MAX_TORQUE = powertrain_parameters["gearbox"]["max_torque_N_m"]

# Define the controller's gains and the motor's damping. Each wing's inertia about the
# flap axis, WING_FLAP_INERTIA, is the FAAV wing's, defined with the wing above. The
# motor drives both Wings, so its FlapDrive gets their combined inertia below.
PROPORTIONAL_GAIN = powertrain_parameters["feedback_gains"]["proportional"]
DERIVATIVE_GAIN = powertrain_parameters["feedback_gains"]["derivative"]
MOTOR_DAMPING = motor_parameters["damping_N_m_s_per_rad"]


def make_motor() -> tuple[
    ps.motor_saturation.MotorSaturationController,
    Callable[[ps.flap_drive.FlapDriveInputs], float],
    dict[float, float],
]:
    """Builds one motor's saturation controller, the actuator function that uses it, and
    a dictionary that the actuator function fills with the largest torque the motor
    could apply, keyed by time."""
    max_torque_possible_log: dict[float, float] = {}
    saturation_controller = ps.motor_saturation.MotorSaturationController(
        speed_torque_coefficients=speed_torque_coefficients,
        torque_current_coefficients=torque_current_coefficients,
        motor_continuous_torque=MOTOR_CONTINUOUS_TORQUE,
        motor_peak_duration=MOTOR_PEAK_DURATION,
        esc_peak_current=ESC_PEAK_CURRENT,
        esc_continuous_current=ESC_CONTINUOUS_CURRENT,
        esc_peak_duration=ESC_PEAK_DURATION,
        gearbox_max_torque=GEARBOX_MAX_TORQUE,
        gear_ratio=GEAR_RATIO,
        esc_max_brake_current=ESC_MAX_BRAKE_CURRENT,
    )

    def motor(inputs: ps.flap_drive.FlapDriveInputs) -> float:
        """The torque that the motor applies: a feedforward torque plus feedback on the
        motor's position and velocity, limited by the saturation controller."""
        # NO BLADE ELEMENT THEORY MODEL IS USED IN THIS EXAMPLE. The feedforward's
        # aerodynamic part is the previous time step's UVLM torque at the wing's actual
        # motion (feedforward_aerodynamic=True below), so the controller and the wing
        # see the same UVLM torque.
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

        # The solver calls this function many times per time step while it integrates
        # the motor's dynamics, and its last call for each time step is at that time
        # step's instant. Keying the log by time, so later calls overwrite earlier ones,
        # leaves the limit at each time step's instant. The motor advances once per time
        # step, before the rigid body's sub-iteration, so the sub-iteration doesn't call
        # this function.
        max_torque_possible_log[round(inputs.time, 9)] = (
            saturation_info.max_torque_possible
        )
        return torque_applied

    return saturation_controller, motor, max_torque_possible_log


# Define one FlapDrive for both halves of the main Wing, so one motor and one saturation
# controller, which keeps track of the motor's peak allowances, flap both Wings. The
# Airplane split the symmetric main Wing into the Wing (index 0) and its reflected Wing
# (index 1), so the drive's wing_indices are (0, 1). The problem sums the two Wings'
# fluid torques about the flap axis into the one torque that loads the motor. The
# reflected Wing's torque is measured in its own (mirrored) flap direction, so for a
# symmetric flap the two torques have the same sign and add instead of cancelling.
#
# wing_flap_inertia is the combined inertia of all of the drive's Wings, so it is twice
# one Wing's. It reflects through the linkage to the motor as J^2 * wing_flap_inertia,
# so the motor sees twice the reflected inertia that one Wing would give it.
#
# The drive starts at its reference's first motor position and velocity. Its feedforward
# reads the reference at the entry nearest the motor's actual position
# (use_position_lookup=True), like the blade element theory code's use_closest_pos,
# which works because the motor keeps turning one way, so the reference's positions are
# monotonic. Set it to False to read the reference at the current time instead.
#
# The aerodynamic model is the UVLM only. No blade element theory model is used yet.
# feedforward_aerodynamic=True makes the controller's feedforward cancel the previous
# time step's UVLM torque, summed over both Wings. The Wings themselves always feel the
# UVLM torque, whatever this is set to. To make the controller use a blade element
# theory model instead, replace True with a function that takes a
# flap_drive.AerodynamicModelInputs and returns the predicted fluid torque on both Wings
# together (N*m, positive toward increasing flap angle). Only the controller's
# feedforward would change.
SHARED_WING_INDICES = (0, 1)
saturation_controller, motor, max_torque_possible_log = make_motor()
saturation_controllers = [saturation_controller]
max_torque_possible_logs = [max_torque_possible_log]
example_flap_drives = [
    ps.flap_drive.FlapDrive(
        wing_indices=SHARED_WING_INDICES,
        transmission=transmission,
        actuator=motor,
        actuator_inertia=ROTOR_INERTIA,
        actuator_damping=MOTOR_DAMPING,
        wing_flap_inertia=len(SHARED_WING_INDICES) * WING_FLAP_INERTIA,
        reference=flap_reference,
        use_position_lookup=True,
        # The UVLM torque, not a blade element theory model.
        feedforward_aerodynamic=True,
        # The saturation controller keeps state (the motor's peak allowances), so the
        # problem saves it before each time step and samples the flap acceleration from
        # it in time order. Without this, the samples see the state from the end of the
        # time step.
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

# Define the problem. It is a FreeFlightAeroelasticUnsteadyProblem that also takes the
# FlapDrives. The FlapDrives and the torsional springs advance once per time step from
# the previous time step's loads, and the rigid body is then iterated to agreement with
# the loads on the resulting geometry. The rigid body is one body with the constant mass
# and inertia given here, so the motor's reaction torque and the wings' inertial loads
# don't act on it.
example_problem = ps.free_flight_flap_driven_aeroelastic_unsteady_problem.FreeFlightFlapDrivenAeroelasticUnsteadyProblem(
    movement=example_movement,
    wing_density=WING_DENSITY,
    spring_constant_rad=wing_parameters["torsional_springs"][
        "spring_constant_N_m_per_rad"
    ],
    damping_constant_rad=wing_parameters["torsional_springs"][
        "damping_constant_N_m_s_per_rad"
    ],
    mass=ROBOT_MASS,
    I_BP1_CgP1=I_BP1_CgP1,
    flap_drives=example_flap_drives,
    external_loads_fn=None,
    step_discards=5,
    approximations=example_approximations,
)

example_solver = ps.free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver(
    free_flight_unsteady_problem=example_problem,
)

simulation_start = time.perf_counter()
example_solver.run(prescribed_wake=False, show_progress=True, use_arrays=USE_ARRAYS)
simulation_run_time = time.perf_counter() - simulation_start
print("The simulation has finished.")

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
    if SAVE_FULL_SOLVER:
        ps.save(run_directory / "solver.psz", example_solver)

    # Collect the run's time histories. The flap histories have one row per FlapDrive,
    # the twist has one block per main Wing (one row per time step, one column per
    # WingCrossSection, from root to tip), and the body states and loads have one row
    # per time step. The body's state is from each time step's OperatingPoint, and the
    # loads are the first Airplane's, in wind axes (relative to its CG for the moments).
    times = np.arange(NUM_STEPS, dtype=float) * DELTA_TIME
    operating_points = example_movement.operating_point_movement.operating_points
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
        times_s=times,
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
        motor_max_torques_N_m=np.array(
            [[log[round(t, 9)] for t in times] for log in max_torque_possible_logs],
            dtype=float,
        ),
        fluid_torques_N_m=np.array(example_problem.flap_fluid_torques, dtype=float),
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
        "mass_kg": ROBOT_MASS,
        "I_BP1_CgP1_kg_m2": [list(row) for row in I_BP1_CgP1],
        "wing_density_kg_per_m2": example_problem.wing_density,
        "spring_constant_rad": example_problem.spring_constant_rad,
        "damping_constant_rad": example_problem.damping_constant_rad,
        "use_analytical_spring_solver": example_problem.use_analytical_spring_solver,
        "flap_drive_wing_indices": [
            list(flap_drive.wing_indices) for flap_drive in example_problem.flap_drives
        ],
        "main_wing_indices": list(main_wing_indices),
        "saved_full_solver": SAVE_FULL_SOLVER,
        "parameter_files": loaded_parameters,
    }
    with open(run_directory / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(f"Saved the run to {run_directory}.")

# Log the loads, and the vehicle's initial and final six-degree-of-freedom state.
ps.output.log_results(solver=example_solver)

# The plots below mirror the blade element theory code's runSim figures, for the shared
# motor, as in the flap_driven_aeroelastic_unsteady_crank_shared_motor example. Its
# histories are the first (and only) entries of the problem's flap histories.
step_times = np.arange(NUM_STEPS) * DELTA_TIME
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
max_motor_torque_possible = np.array(
    [max_torque_possible_logs[0][round(t, 9)] for t in step_times]
)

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
first_controller = saturation_controllers[0]
limits_axis.plot(
    speeds,
    [first_controller.max_torque_possible(s, False, False) for s in speeds],
    "k--",
    label="Peak limit",
)
limits_axis.plot(
    speeds,
    [first_controller.max_torque_continuous(s) for s in speeds],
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

# Get the vehicle's state at every time step. In free flight, the solver adds one
# OperatingPoint per time step from the rigid body dynamics, which holds the CG's
# position (in Earth axes, relative to the Earth origin, in meters), the speed, the
# aerodynamic angles, the attitude (in degrees), and the body rates (in degrees per
# second). The Earth axes' z axis points down, so the altitude is -z.
operating_points = example_movement.operating_point_movement.operating_points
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

# Plot the vehicle's trajectory next to the flap motion that produced it. The left
# column shows the flight path and the speed and altitude, the right column shows the
# flap angles and the attitude. The dashed line marks the start of free flight, before
# which the body holds its initial state.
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

# Draw the vehicle at its final pose. For a free flight solver, the geometry is drawn in
# Earth axes where and how the vehicle ended up after the final time step. Press any key
# to close the plotter after it draws the output.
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

# Plot the loads and the vehicle's six-degree-of-freedom state against time, as the
# other free flight examples do: the first Airplane's position, velocity, orientation,
# angular velocity, and aerodynamic angles. With show=True, this also shows the figures
# above, all at once.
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
