"""This module contains functions to write robot folders for testing RobotFlapDrives.

Each robot has a drive on the left, on the right, or on both sides (one motor and crank
linkage per wing, as the pterosaur has), so the right side's mirrored map (handedness
-1) and several drives at once are covered.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from tests.unit.fixtures import robot_description_fixtures as base

# Each side's outboard direction in FRD body axes (up is -z for both).
_OUTBOARD = {
    "left": np.array([0.0, -1.0, 0.0], dtype=float),
    "right": np.array([0.0, 1.0, 0.0], dtype=float),
}


def _vector(values: np.ndarray | list[float]) -> str:
    """Returns a vector's values as an MJCF attribute string."""
    return " ".join(f"{float(v):.17g}" for v in values)


def _side_xml(side: str, linkage_mass: float) -> tuple[str, str]:
    """Returns one side's mechanism as MJCF body text (its gearbox crank, motor,
    gearbox, wing with a leading edge and a membrane, and link) and its loop closure
    equality. The right side is the left side's mirror image across the xz plane: every
    position's y negated, with the same hinge axes.

    :param side: "left" or "right".
    :param linkage_mass: The mass in kilograms of each of the gearbox crank, the link,
        and the link's end body (their inertias scaled with it).
    :return: A tuple of the bodies' MJCF text and the equality's.
    """
    mirror = np.array([1.0, -1.0, 1.0]) if side == "right" else np.ones(3)
    outboard = _OUTBOARD[side]
    up = np.array([0.0, 0.0, -1.0], dtype=float)
    gearbox_axis = base.GEARBOX_AXIS * mirror

    def to_model(point_yz: np.ndarray) -> np.ndarray:
        # A flap plane point (y outboard, z up) in the model, from the gearbox axis.
        return np.asarray(
            gearbox_axis + point_yz[0] * outboard + point_yz[1] * up, dtype=float
        )

    # The linkage's points at the CAD pose, in the crank linkage's flap plane (as in
    # robot_description_fixtures, with no CAD errors).
    linkage = base.ps.crank_linkage.CrankLinkage(
        gearbox_to_shoulder_y=base.GEARBOX_TO_SHOULDER_Y,
        gearbox_to_shoulder_z=base.GEARBOX_TO_SHOULDER_Z,
        wing_crank_length=base.WING_CRANK_LENGTH,
        wing_crank_angle_offset_rad=np.deg2rad(base.WING_CRANK_ANGLE_OFFSET_DEG),
        gearbox_crank_length=base.GEARBOX_CRANK_LENGTH,
        linkage_length=base.LINK_LENGTH,
        gear_ratio=base.GEAR_RATIO,
    )
    shoulder = np.array(
        [base.GEARBOX_TO_SHOULDER_Y, base.GEARBOX_TO_SHOULDER_Z], dtype=float
    )
    tip = base.GEARBOX_CRANK_LENGTH * np.array(
        [
            np.cos(base.REFERENCE_LINKAGE_CRANK_ANGLE_RAD),
            np.sin(base.REFERENCE_LINKAGE_CRANK_ANGLE_RAD),
        ],
        dtype=float,
    )
    wing_crank_angle_rad = float(
        linkage.wing_angle(base.REFERENCE_LINKAGE_CRANK_ANGLE_RAD)
    ) + np.deg2rad(base.WING_CRANK_ANGLE_OFFSET_DEG)
    wing_crank_tip = shoulder + base.WING_CRANK_LENGTH * np.array(
        [np.cos(wing_crank_angle_rad), np.sin(wing_crank_angle_rad)], dtype=float
    )
    shoulder_world = to_model(shoulder)
    wing_crank_tip_world = to_model(wing_crank_tip)
    tip_world = to_model(tip)

    # The inertials: the wing's own body, and the linkage's bodies (scaled by mass).
    inertial = '<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>'
    linkage_inertia = linkage_mass * 1e-4
    linkage_inertial = (
        f'<inertial pos="0 0 0" mass="{linkage_mass:.17g}" diaginertia="'
        f'{linkage_inertia:.17g} {linkage_inertia:.17g} {linkage_inertia:.17g}"/>'
    )
    # The wing parts' places from the wing's hinge, mirrored for the right side.
    leading_edge_pos = np.array([0.0, -0.1, -0.03]) * mirror
    membrane_pos = np.array([-0.05, -0.15, -0.05]) * mirror
    bodies = (
        f'<body name="gearbox_crank_{side}" pos="{_vector(gearbox_axis)}">'
        f"{linkage_inertial}"
        f'<joint name="gearbox_crank_hinge_{side}" type="hinge" axis="1 0 0"/>'
        "</body>"
        f'<body name="motor_{side}" '
        f'pos="{_vector(gearbox_axis + np.array([-0.03, 0.0, 0.0]))}" '
        'euler="0.3 0.2 0.1">'
        f'<inertial pos="0.001 0.0005 -0.0002" mass="{base.MOTOR_MASS}" '
        'fullinertia="4.2e-6 4.7e-6 4.1e-6 1e-8 2e-8 -1e-8"/>'
        "</body>"
        f'<body name="gearbox_{side}" '
        f'pos="{_vector(gearbox_axis + np.array([-0.01, 0.0, 0.0]))}">'
        '<inertial pos="0 0 0" mass="0.04" diaginertia="2e-6 2e-6 2e-6"/>'
        "</body>"
        f'<body name="wing_{side}" pos="{_vector(shoulder_world)}">'
        f"{inertial}"
        f'<joint name="wing_hinge_{side}" type="hinge" axis="-1 0 0"/>'
        f'<body name="wing_leading_edge_{side}" pos="{_vector(leading_edge_pos)}" '
        'euler="0.2 0 0.1">'
        f'<inertial pos="0.002 0.01 0" mass="{base.CAD_LEADING_EDGE_MASS}" '
        'fullinertia="2e-4 3e-6 2e-4 1e-7 0 2e-8"/>'
        "</body>"
        f'<body name="wing_membrane_{side}" pos="{_vector(membrane_pos)}" '
        'euler="0.2 0 0.1">'
        f'<inertial pos="0.01 0.02 0" mass="{base.CAD_MEMBRANE_MASS}" '
        'fullinertia="1e-4 8e-5 1.6e-4 5e-6 1e-7 2e-7"/>'
        "</body>"
        f'<body name="link_{side}" '
        f'pos="{_vector(wing_crank_tip_world - shoulder_world)}">'
        f"{linkage_inertial}"
        f'<joint name="link_on_wing_crank_hinge_{side}" type="hinge" axis="-1 0 0"/>'
        f'<body name="link_end_{side}" '
        f'pos="{_vector(tip_world - wing_crank_tip_world)}">'
        f"{linkage_inertial}"
        f'<joint name="link_on_gearbox_crank_hinge_{side}" type="hinge" '
        'axis="1 0 0"/>'
        "</body></body></body>"
    )
    equality = (
        f'<connect name="loop_{side}" body1="gearbox_crank_{side}" '
        f'body2="link_end_{side}" anchor="0 0 0"/>'
    )
    return bodies, equality


def write_sided_robot_folder_fixture(
    folder: Path, sides: tuple[str, ...], linkage_mass: float = 1e-9
) -> Path:
    """This method writes a robot folder with one drive per given side (each with a
    rotor and a wing of two parts, at the CAD's masses) and returns its overlay's path.

    :param folder: The folder to write into.
    :param sides: The sides with a drive, from "left" and "right", in the drives' order.
    :param linkage_mass: The mass in kilograms of each of each side's gearbox crank,
        link, and link's end body. The default is 1e-9 (nearly massless, as a FlapDrive
        models the linkage).
    :return robot_overlay_fixture: The overlay file's path.
    """
    parts = [_side_xml(side, linkage_mass) for side in sides]
    xml = (
        '<mujoco model="sided_test_robot"><worldbody>'
        '<body name="airframe" pos="0 0 0">'
        '<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>'
        '<geom name="airframe_box" type="box" size="0.05 0.02 0.01" mass="0.2"/>'
        + "".join(bodies for bodies, _ in parts)
        + "</body></worldbody><equality>"
        + "".join(equality for _, equality in parts)
        + "</equality></mujoco>"
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cad").mkdir(exist_ok=True)
    (folder / "cad" / "robot.xml").write_text(xml, encoding="utf-8")
    (folder / "crank_linkage.json").write_text(
        json.dumps(
            {
                "gearbox_to_shoulder_y_m": base.GEARBOX_TO_SHOULDER_Y,
                "gearbox_to_shoulder_z_m": base.GEARBOX_TO_SHOULDER_Z,
                "wing_crank_length_m": base.WING_CRANK_LENGTH,
                "wing_crank_angle_offset_deg": base.WING_CRANK_ANGLE_OFFSET_DEG,
                "gearbox_crank_length_m": base.GEARBOX_CRANK_LENGTH,
                "linkage_length_m": base.LINK_LENGTH,
            }
        ),
        encoding="utf-8",
    )
    (folder / "powertrain.json").write_text(
        json.dumps(
            {
                "motor": {
                    "rotor_inertia_kg_m2": base.ROTOR_INERTIA,
                    "rotor_mass_kg": base.ROTOR_MASS,
                    "rotor_center_of_mass_offset_m": base.ROTOR_OFFSET,
                },
                "gearbox": {"gear_ratio": base.GEAR_RATIO},
            }
        ),
        encoding="utf-8",
    )
    # The wings file: one drive wings entry per drive, each with the same wing's
    # masses.
    wing = {
        "leading_edge": {
            "mass_kg": base.FILE_LEADING_EDGE_MASS,
            "flap_inertia_kg_m2": base.FILE_LEADING_EDGE_FLAP_INERTIA,
        },
        "membrane": {
            "mass_kg": base.FILE_MEMBRANE_MASS,
            "flap_inertia_kg_m2": base.FILE_MEMBRANE_FLAP_INERTIA,
        },
    }
    (folder / "wings.json").write_text(
        json.dumps({"drive_wings": [wing for _ in sides]}), encoding="utf-8"
    )
    drives: list[dict[str, Any]] = []
    for side in sides:
        drives.append(
            {
                "name": f"{side}_flap",
                "side": side,
                "crank_linkage_path": "crank_linkage.json",
                "powertrain_path": "powertrain.json",
                "joints": {
                    "gearbox_crank": f"gearbox_crank_hinge_{side}",
                    "link_on_wing_crank": f"link_on_wing_crank_hinge_{side}",
                    "link_on_gearbox_crank": f"link_on_gearbox_crank_hinge_{side}",
                    "wing": f"wing_hinge_{side}",
                },
                "rotor": {
                    "motor_body": f"motor_{side}",
                    "gearbox_body": f"gearbox_{side}",
                    "direction": 1,
                },
                "wings": [
                    {
                        "joint": "wing",
                        "root_body": f"wing_{side}",
                        "leading_edge": {
                            "body": f"wing_leading_edge_{side}",
                            "mass_source": "cad",
                        },
                        "membrane": {
                            "body": f"wing_membrane_{side}",
                            "mass_source": "cad",
                        },
                    }
                ],
            }
        )
    overlay: dict[str, Any] = {
        "format_version": 1,
        "mjcf_path": "cad/robot.xml",
        "cad_axes": "FRD",
        "base_body": "airframe",
        "removed_equalities": [f"loop_{side}" for side in sides],
        "welded_joints": [],
        "drives": drives,
        "wings_path": "wings.json",
    }
    overlay_path = folder / "overlay.json"
    overlay_path.write_text(json.dumps(overlay), encoding="utf-8")
    return overlay_path
