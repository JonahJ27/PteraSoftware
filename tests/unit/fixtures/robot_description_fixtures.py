"""This module contains functions to write small robot folders (a CAD export, its
parameter files, and an overlay) for testing RobotDescription."""

import json
from pathlib import Path
from typing import Any

import numpy as np

import pterasoftware as ps

# The test linkage's parameters (in meters and radians), on the left side in FRD body
# axes like the FAAV's: outboard is -y and up is -z, so a point at (y, z) in the crank
# linkage's flap plane sits at (gearbox axis) + (0, -y, -z) in the model.
GEARBOX_TO_SHOULDER_Y = 0.025
GEARBOX_TO_SHOULDER_Z = 0.0
GEARBOX_CRANK_LENGTH = 0.005
WING_CRANK_LENGTH = 0.01
LINK_LENGTH = 0.024
WING_CRANK_ANGLE_OFFSET_DEG = 100.0
GEAR_RATIO = 23.04
# The gearbox crank's angle at the CAD pose, in the crank linkage's convention.
REFERENCE_LINKAGE_CRANK_ANGLE_RAD = np.deg2rad(140.0)
# The gearbox axis in the model (in FRD body axes, in meters).
GEARBOX_AXIS = np.array([0.04, 0.012, -0.013], dtype=float)
# The motor's spinning group, as a powertrain file gives it.
ROTOR_INERTIA = 1.089e-6
ROTOR_MASS = 0.008
ROTOR_OFFSET = -0.002
# The CAD motor body's mass, and the wing parts' CAD masses and the wing parameter
# file's masses and flap inertias (deliberately different, as the FAAV's are).
MOTOR_MASS = 0.02
CAD_LEADING_EDGE_MASS = 0.004
CAD_MEMBRANE_MASS = 0.009
FILE_LEADING_EDGE_MASS = 0.0048
FILE_MEMBRANE_MASS = 0.014
FILE_LEADING_EDGE_FLAP_INERTIA = 3e-4
FILE_MEMBRANE_FLAP_INERTIA = 7e-4
# The test sensors: an IMU on the wing with an offset and all three angles (so its
# readings pass through the wing's hinge), an IMU on the airframe at the part's own
# placement, and a GPS on the airframe with an offset.
SENSORS: list[dict[str, Any]] = [
    {
        "name": "wing_imu",
        "type": "imu",
        "body": "wing",
        "offset_m": [0.01, -0.05, 0.002],
        "angles_izyx_deg": [30.0, -20.0, 45.0],
        "sample_rate_hz": 1000,
    },
    {
        "name": "imu",
        "type": "imu",
        "body": "airframe",
        "offset_m": [0.0, 0.0, 0.0],
        "angles_izyx_deg": [0.0, 0.0, 0.0],
        "sample_rate_hz": 500.0,
    },
    {
        "name": "gps",
        "type": "gps",
        "body": "airframe",
        "offset_m": [-0.02, 0.01, -0.015],
        "angles_izyx_deg": [0.0, 0.0, 90.0],
        "sample_rate_hz": 10,
    },
]
# The datum part: a small part welded to the airframe whose mesh is six arms along its
# axes' six directions, of different lengths (DATUM_PART_EXTENTS, each axis's lowest and
# highest coordinates), so its frame can be checked from its shape.
DATUM_PART_POS = [0.04, 0.01, -0.02]
DATUM_PART_EXTENTS = [[-0.012, 0.03], [-0.025, 0.02], [-0.004, 0.01]]
OUTBOARD = np.array([0.0, -1.0, 0.0], dtype=float)
UP = np.array([0.0, 0.0, -1.0], dtype=float)


def _vector(values: np.ndarray | list[float]) -> str:
    """Returns a vector's values as an MJCF attribute string."""
    return " ".join(f"{float(v):.17g}" for v in values)


def _to_model(point_yz: np.ndarray, x: float | None = None) -> np.ndarray:
    """Returns a crank linkage flap plane point's position in the model (in FRD body
    axes)."""
    position = GEARBOX_AXIS + point_yz[0] * OUTBOARD + point_yz[1] * UP
    if x is not None:
        position = position.copy()
        position[0] = x
    return np.asarray(position, dtype=float)


def write_robot_folder_fixture(
    folder: Path,
    shoulder_error: float = 0.0,
    link_noise: float = 0.0,
    overlay_changes: dict[str, Any] | None = None,
    drive_changes: dict[str, Any] | None = None,
    with_rotor: bool = False,
    rotor_mass: float | None = ROTOR_MASS,
    with_wings: bool = False,
    leading_edge_source: str = "cad_shape",
    membrane_source: str = "cad_shape",
    linkage_mass: float = 0.01,
    wing_file_changes: dict[str, dict[str, Any]] | None = None,
    with_datum_part: bool = False,
    datum_part_euler_deg: list[float] | None = None,
    datum_part_mesh_euler_deg: list[float] | None = None,
    cad_placement: tuple[list[float], list[float]] | None = None,
    sensors: list[dict[str, Any]] | None = None,
) -> Path:
    """This method writes a small robot folder and returns its overlay's path.

    :param folder: The folder to write into.
    :param shoulder_error: A distance in meters the CAD's shoulder (and the whole wing)
        is moved outboard from where the crank linkage file puts it. The default is 0.0.
    :param link_noise: A distance in meters the CAD's link end hinge is moved along the
        link, as an export's float noise would. The default is 0.0.
    :param overlay_changes: Overlay entries to replace (a value of None removes the
        entry). The default is None.
    :param drive_changes: Entries of the overlay's one drive to replace (a value of None
        removes the entry). The default is None.
    :param with_rotor: Whether the drive has a rotor block (the motor split into a
        stator and a rotor). The default is False.
    :param rotor_mass: The powertrain file's rotor mass, in kilograms, or None for no
        rotor mass. The default is ROTOR_MASS.
    :param with_wings: Whether the drive has a wing block for its wing (its leading edge
        and membrane bodies' mass sources). The default is False.
    :param leading_edge_source: The leading edge's mass source. The default is
        "cad_shape".
    :param membrane_source: The membrane's mass source. The default is "cad_shape".
    :param linkage_mass: The mass in kilograms of each of the gearbox crank, the link,
        and the link's end body, with inertias scaled with it (a small value makes the
        linkage nearly massless, as a FlapDrive models it). The default is 0.01.
    :param wing_file_changes: Entries of the wing parameter file's parts to replace, by
        part ("leading_edge" or "membrane"). The default is None.
    :param sensors: The sensors file's "sensors" list, or None for no sensors file. The
        default is None.
    :param with_datum_part: Whether the CAD has the datum part, a body named
        "datum_part" welded to the airframe at DATUM_PART_POS, with a mesh of six arms
        spanning DATUM_PART_EXTENTS along its axes. The default is False.
    :param datum_part_euler_deg: The datum part's orientation in the airframe's frame
        (MJCF euler angles, in degrees), or None for the airframe's axes. The default is
        None.
    :param datum_part_mesh_euler_deg: The datum part's mesh's orientation in the datum
        part's frame (MJCF euler angles, in degrees), or None for the part's axes, as an
        export with the part's frame turned against its shape would give. The default is
        None.
    :param cad_placement: The airframe's position (in meters) and orientation (MJCF
        euler angles, in degrees) in the CAD's world, as a CAD tool that turns and moves
        the assembly would export it, or None for the world's origin and axes. The
        default is None.
    :return robot_overlay_fixture: The overlay file's path.
    """
    linkage = ps.crank_linkage.CrankLinkage(
        gearbox_to_shoulder_y=GEARBOX_TO_SHOULDER_Y,
        gearbox_to_shoulder_z=GEARBOX_TO_SHOULDER_Z,
        wing_crank_length=WING_CRANK_LENGTH,
        wing_crank_angle_offset_rad=np.deg2rad(WING_CRANK_ANGLE_OFFSET_DEG),
        gearbox_crank_length=GEARBOX_CRANK_LENGTH,
        linkage_length=LINK_LENGTH,
        gear_ratio=GEAR_RATIO,
    )
    # The linkage's points at the CAD pose, in the crank linkage's flap plane.
    shoulder = np.array([GEARBOX_TO_SHOULDER_Y, GEARBOX_TO_SHOULDER_Z], dtype=float)
    tip = GEARBOX_CRANK_LENGTH * np.array(
        [
            np.cos(REFERENCE_LINKAGE_CRANK_ANGLE_RAD),
            np.sin(REFERENCE_LINKAGE_CRANK_ANGLE_RAD),
        ],
        dtype=float,
    )
    wing_crank_angle_rad = float(
        linkage.wing_angle(REFERENCE_LINKAGE_CRANK_ANGLE_RAD)
    ) + np.deg2rad(WING_CRANK_ANGLE_OFFSET_DEG)
    wing_crank_tip = shoulder + WING_CRANK_LENGTH * np.array(
        [np.cos(wing_crank_angle_rad), np.sin(wing_crank_angle_rad)], dtype=float
    )
    # The CAD's errors: the whole wing moved outboard, and the link's end hinge moved
    # along the link.
    shoulder_shift = np.array([shoulder_error, 0.0], dtype=float)
    link_direction = (tip - wing_crank_tip) / np.linalg.norm(tip - wing_crank_tip)
    model_shoulder = shoulder + shoulder_shift
    model_wing_crank_tip = wing_crank_tip + shoulder_shift
    model_tip = tip + shoulder_shift + link_noise * link_direction

    inertial = '<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>'
    # The linkage's bodies (the gearbox crank, the link, and its end body).
    linkage_inertia = linkage_mass * 1e-4
    linkage_inertial = (
        f'<inertial pos="0 0 0" mass="{linkage_mass:.17g}" diaginertia="'
        f'{linkage_inertia:.17g} {linkage_inertia:.17g} {linkage_inertia:.17g}"/>'
    )
    shoulder_world = _to_model(model_shoulder)
    wing_crank_tip_world = _to_model(model_wing_crank_tip)
    tip_world = _to_model(model_tip)
    mirrored_shoulder_world = _to_model(np.array([-GEARBOX_TO_SHOULDER_Y, 0.0]))
    # The CAD's placement of the whole assembly.
    if cad_placement is None:
        airframe_pose = 'pos="0 0 0"'
    else:
        airframe_pose = (
            f'pos="{_vector(cad_placement[0])}" euler="{_vector(cad_placement[1])}"'
        )
    # The datum part, and its mesh asset.
    asset = ""
    datum_part = ""
    if with_datum_part:
        # One vertex at the end of each arm: each axis's lowest and highest coordinate.
        arm_ends = [
            value * np.eye(3)[axis]
            for axis in range(3)
            for value in DATUM_PART_EXTENTS[axis]
        ]
        asset = (
            '<asset><mesh name="datum_part_mesh" vertex="'
            + " ".join(_vector(end) for end in arm_ends)
            + '"/></asset>'
        )
        datum_part = (
            f'<body name="datum_part" pos="{_vector(DATUM_PART_POS)}" '
            f'euler="{_vector(datum_part_euler_deg or [0.0, 0.0, 0.0])}">'
            '<inertial pos="0 0 0" mass="0.002" diaginertia="1e-8 1e-8 1e-8"/>'
            '<geom type="mesh" mesh="datum_part_mesh" '
            f'euler="{_vector(datum_part_mesh_euler_deg or [0.0, 0.0, 0.0])}"/>'
            "</body>"
        )
    xml = (
        f'<mujoco model="test_robot">{asset}<worldbody>'
        f'<body name="airframe" {airframe_pose}>'
        f"{inertial}"
        f"{datum_part}"
        '<geom name="airframe_box" type="box" size="0.05 0.02 0.01" mass="0.2"/>'
        f'<body name="gearbox_crank" pos="{_vector(GEARBOX_AXIS)}">'
        f"{linkage_inertial}"
        '<joint name="gearbox_crank_hinge" type="hinge" axis="1 0 0"/>'
        "</body>"
        f'<body name="motor" pos="{_vector(GEARBOX_AXIS + np.array([-0.03, 0.0, 0.0]))}" '
        'euler="0.3 0.2 0.1">'
        f'<inertial pos="0.001 0.0005 -0.0002" mass="{MOTOR_MASS}" '
        'fullinertia="4.2e-6 4.7e-6 4.1e-6 1e-8 2e-8 -1e-8"/>'
        "</body>"
        f'<body name="gearbox" pos="{_vector(GEARBOX_AXIS + np.array([-0.01, 0.0, 0.0]))}">'
        '<inertial pos="0 0 0" mass="0.04" diaginertia="2e-6 2e-6 2e-6"/>'
        "</body>"
        f'<body name="wing" pos="{_vector(shoulder_world)}">'
        f"{inertial}"
        '<joint name="wing_hinge" type="hinge" axis="-1 0 0"/>'
        # The leading edge body is turned 30 deg about its length (y) and swept 15 deg
        # (about z), so its axes are far from the wing's, a root frame on it must be
        # turned into its axes, and the rotation between them isn't symmetric.
        '<body name="wing_leading_edge" pos="0 -0.1 -0.03" euler="0.2 30 15">'
        f'<inertial pos="0.002 0.01 0" mass="{CAD_LEADING_EDGE_MASS}" '
        'fullinertia="2e-4 3e-6 2e-4 1e-7 0 2e-8"/>'
        "</body>"
        '<body name="wing_membrane" pos="-0.05 -0.15 -0.05" euler="0.2 0 0.1">'
        f'<inertial pos="0.01 0.02 0" mass="{CAD_MEMBRANE_MASS}" '
        'fullinertia="1e-4 8e-5 1.6e-4 5e-6 1e-7 2e-7"/>'
        "</body>"
        f'<body name="link" pos="{_vector(wing_crank_tip_world - shoulder_world)}">'
        f"{linkage_inertial}"
        '<joint name="link_on_wing_crank_hinge" type="hinge" axis="-1 0 0"/>'
        f'<body name="link_end" pos="{_vector(tip_world - wing_crank_tip_world)}">'
        f"{linkage_inertial}"
        '<joint name="link_on_gearbox_crank_hinge" type="hinge" axis="1 0 0"/>'
        "</body></body></body>"
        f'<body name="mirrored_wing" pos="{_vector(mirrored_shoulder_world)}">'
        f"{inertial}"
        '<joint name="mirrored_wing_hinge" type="hinge" axis="-1 0 0"/>'
        "</body>"
        '<body name="tail" pos="-0.3 0 0">'
        f"{inertial}"
        '<joint name="tail_hinge" type="hinge" axis="0 1 0"/>'
        "</body>"
        "</body></worldbody>"
        '<equality><connect name="loop" body1="gearbox_crank" body2="link_end" '
        'anchor="0 0 0"/></equality>'
        "</mujoco>"
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cad").mkdir(exist_ok=True)
    (folder / "cad" / "robot.xml").write_text(xml, encoding="utf-8")
    (folder / "crank_linkage.json").write_text(
        json.dumps(
            {
                "gearbox_to_shoulder_y_m": GEARBOX_TO_SHOULDER_Y,
                "gearbox_to_shoulder_z_m": GEARBOX_TO_SHOULDER_Z,
                "wing_crank_length_m": WING_CRANK_LENGTH,
                "wing_crank_angle_offset_deg": WING_CRANK_ANGLE_OFFSET_DEG,
                "gearbox_crank_length_m": GEARBOX_CRANK_LENGTH,
                "linkage_length_m": LINK_LENGTH,
            }
        ),
        encoding="utf-8",
    )
    (folder / "powertrain.json").write_text(
        json.dumps(
            {
                "motor": {
                    "rotor_inertia_kg_m2": ROTOR_INERTIA,
                    "rotor_mass_kg": rotor_mass,
                    "rotor_center_of_mass_offset_m": ROTOR_OFFSET,
                },
                "gearbox": {"gear_ratio": GEAR_RATIO},
            }
        ),
        encoding="utf-8",
    )
    wing_file: dict[str, dict[str, Any]] = {
        "leading_edge": {
            "mass_kg": FILE_LEADING_EDGE_MASS,
            "flap_inertia_kg_m2": FILE_LEADING_EDGE_FLAP_INERTIA,
        },
        "membrane": {
            "mass_kg": FILE_MEMBRANE_MASS,
            "flap_inertia_kg_m2": FILE_MEMBRANE_FLAP_INERTIA,
        },
    }
    for part, changes in (wing_file_changes or {}).items():
        wing_file[part].update(changes)
    # json.dumps writes NaN and infinity as JSON's NaN and Infinity tokens, which
    # Python's json module reads back.
    (folder / "wings.json").write_text(
        json.dumps({"drive_wings": [wing_file]}), encoding="utf-8"
    )
    drive: dict[str, Any] = {
        "name": "flap",
        "side": "left",
        "crank_linkage_path": "crank_linkage.json",
        "powertrain_path": "powertrain.json",
        "joints": {
            "gearbox_crank": "gearbox_crank_hinge",
            "link_on_wing_crank": "link_on_wing_crank_hinge",
            "link_on_gearbox_crank": "link_on_gearbox_crank_hinge",
            "wing": "wing_hinge",
            "mirrored_wing": "mirrored_wing_hinge",
        },
    }
    if with_rotor:
        drive["rotor"] = {
            "motor_body": "motor",
            "gearbox_body": "gearbox",
            "direction": 1,
        }
    if with_wings:
        drive["wings"] = [
            {
                "joint": "wing",
                "root_body": "wing",
                "leading_edge": {
                    "body": "wing_leading_edge",
                    "mass_source": leading_edge_source,
                },
                "membrane": {"body": "wing_membrane", "mass_source": membrane_source},
            }
        ]
    for key, value in (drive_changes or {}).items():
        if value is None:
            drive.pop(key, None)
        else:
            drive[key] = value
    overlay: dict[str, Any] = {
        "format_version": 1,
        "mjcf_path": "cad/robot.xml",
        "cad_axes": "FRD",
        "base_body": "airframe",
        "removed_equalities": ["loop"],
        "welded_joints": ["tail_hinge"],
        "drives": [drive],
        "wings_path": "wings.json",
    }
    if sensors is not None:
        (folder / "sensors.json").write_text(
            json.dumps({"sensors": sensors}), encoding="utf-8"
        )
        overlay["sensors_path"] = "sensors.json"
    for key, value in (overlay_changes or {}).items():
        if value is None:
            overlay.pop(key, None)
        else:
            overlay[key] = value
    overlay_path = folder / "overlay.json"
    overlay_path.write_text(json.dumps(overlay), encoding="utf-8")
    return overlay_path
