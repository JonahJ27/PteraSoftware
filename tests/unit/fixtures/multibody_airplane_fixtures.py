"""This module contains functions to create robots, wing files, and aerodynamics files
for testing multibody_airplane."""

import json
import math
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from pterasoftware import robot_description
from tests.unit.fixtures import robot_description_fixtures, robot_flap_drives_fixtures

# The test outline's scale: a 0.3 m reference length for two 150 mm wings, so one
# outline millimeter is one millimeter of wing.
SPAN_M = 0.15
SPANWISE_PANEL_WIDTH_M = 0.02
ROOT_CHORD_M = 0.005

# The CAD robot's wing plates, in each wing's root frame (x aft, y outboard): a spar
# along the leading edge and a tapered membrane, so each wing's leading edge is the root
# frame's y axis and its trailing edge runs from PLATE_ROOT_CHORD_M aft at the root to
# PLATE_TIP_CHORD_M at the tip, PLATE_SPAN_M out.
PLATE_SPAN_M = 0.15
PLATE_ROOT_CHORD_M = 0.06
PLATE_TIP_CHORD_M = 0.03
PLATE_THICKNESS_M = 1e-3

# The CAD robot's tail, in the body axes (FRD) at the reference pose: a fin on each side
# at TAIL_ANHEDRAL_DEG, each with a ruddervator hinged behind it and deflected
# RUDDERVATOR_DEFLECTION_DEG about its hinge, and a vertical fin pointing up.
FIN_ROOT = np.array([-0.2, 0.02, 0.0])
FIN_CHORD_M = 0.05
FIN_SPAN_M = 0.06
RUDDERVATOR_CHORD_M = 0.03
TAIL_ANHEDRAL_DEG = 30.0
RUDDERVATOR_DEFLECTION_DEG = 5.0
VERTICAL_FIN_ROOT = np.array([-0.21, 0.0, 0.0])
VERTICAL_FIN_CHORD_M = 0.04
VERTICAL_FIN_SPAN_M = 0.03
TAIL_THICKNESS_M = 2.5e-4


def wing_parameters_fixture(**meshing_changes: Any) -> dict[str, Any]:
    """This method returns a wing file's contents with a simple outline: a straight
    leading edge, and a trailing edge 60 mm aft out to 100 mm, then in to 30 mm aft at
    140 mm and to the tip (a zero chord) at 150 mm.

    :param meshing_changes: Keys of the meshing block to replace.
    :return wing_parameters_fixture: The wing file's contents.
    """
    meshing: dict[str, Any] = {
        "merge_tolerance_mm": 1.5,
        "root_chord_m": ROOT_CHORD_M,
        "num_chordwise_panels": 3,
        "chordwise_spacing": "uniform",
        "spanwise_panel_width_m": SPANWISE_PANEL_WIDTH_M,
        "spanwise_spacing": "uniform",
    }
    meshing.update(meshing_changes)
    wing_parameters_fixture = {
        "spar_length_m": SPAN_M,
        "shoulder_offset_m": 0.0,
        "outline_reference_length_m": 0.3,
        "leading_edge_x_mm": [0.0, 0.0],
        "leading_edge_y_mm": [0.0, 150.0],
        "trailing_edge_x_mm": [60.0, 60.0, 30.0, 0.0],
        "trailing_edge_y_mm": [0.0, 100.0, 140.0, 150.0],
        "airfoil": "naca0012",
        "meshing": meshing,
    }
    return wing_parameters_fixture


def outline_aerodynamics_fixture(drive_count: int = 1) -> dict[str, Any]:
    """This method returns an aerodynamics file's contents whose drives' wings each take
    the test outline (wing_parameters_fixture).

    :param drive_count: The number of drives. The default is 1.
    :return outline_aerodynamics_fixture: The aerodynamics file's contents.
    """
    outline_aerodynamics_fixture = {
        "drive_wings": [
            {"shape": "outline", "wing_file": wing_parameters_fixture()}
            for _ in range(drive_count)
        ]
    }
    return outline_aerodynamics_fixture


def _tail_meshing() -> dict[str, Any]:
    """Returns the CAD robot's tail surfaces' meshing block."""
    return {
        "num_chordwise_panels": 2,
        "chordwise_spacing": "uniform",
        "spanwise_panel_width_m": 0.01,
        "spanwise_spacing": "uniform",
        "root_chord_m": 0.002,
    }


def cad_aerodynamics_fixture(**wing_meshing_changes: Any) -> dict[str, Any]:
    """This method returns the CAD robot's aerodynamics file's contents: its drive's
    wings sliced from their CAD plates, and its tail's five surfaces (by name, since
    load_cad_robot_fixture's overlay names their CAD bodies).

    :param wing_meshing_changes: Keys of the wings' meshing block to replace.
    :return cad_aerodynamics_fixture: The aerodynamics file's contents.
    """
    wing_meshing: dict[str, Any] = {
        "num_chordwise_panels": 3,
        "chordwise_spacing": "uniform",
        "spanwise_panel_width_m": SPANWISE_PANEL_WIDTH_M,
        "spanwise_spacing": "uniform",
        "root_chord_m": ROOT_CHORD_M,
    }
    wing_meshing.update(wing_meshing_changes)
    surfaces = []
    for side, outboard_y in (("Right", 1.0), ("Left", -1.0)):
        surfaces.append(
            {
                "name": f"{side} Fin",
                "outboard": [0.0, outboard_y, 0.0],
                "airfoil": "naca0012",
                "meshing": _tail_meshing(),
            }
        )
        surfaces.append(
            {
                "name": f"{side} Ruddervator",
                "outboard": [0.0, outboard_y, 0.0],
                "hinged_to": f"{side} Fin",
                "airfoil": "naca0012",
                "meshing": _tail_meshing(),
            }
        )
    surfaces.append(
        {
            "name": "Vertical Fin",
            "outboard": [0.0, 0.0, -1.0],
            "airfoil": "naca0012",
            "meshing": _tail_meshing(),
        }
    )
    cad_aerodynamics_fixture = {
        "drive_wings": [
            {"shape": "cad", "airfoil": "naca0012", "meshing": wing_meshing}
        ],
        "centerline_surfaces": ["Right Fin", "Left Fin"],
        "surfaces": surfaces,
    }
    return cad_aerodynamics_fixture


def _load(overlay_path: Path) -> robot_description.RobotDescription:
    """Loads a robot, quietly."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return robot_description.RobotDescription(overlay_path)


def _write_mirrored_folder(folder: Path) -> Path:
    """Writes the test robot with its drive's mirrored wing given parts and a wing
    block, and returns its overlay's path."""
    overlay_path = robot_description_fixtures.write_robot_folder_fixture(
        folder, with_rotor=True, with_wings=True
    )
    # The mirrored wing's parts, on the right: a leading edge outboard (+y) of the
    # shoulder with its least inertia along y, and a membrane aft (-x) with its greatest
    # inertia about z (its plane's normal).
    mjcf_path = folder / "cad" / "robot.xml"
    joint = '<joint name="mirrored_wing_hinge" type="hinge" axis="-1 0 0"/>'
    parts = (
        '<body name="mirrored_wing_leading_edge" pos="0 0.1 -0.03">'
        f'<inertial pos="0 0 0" mass="{robot_description_fixtures.CAD_LEADING_EDGE_MASS}" '
        'fullinertia="2e-4 3e-6 2e-4 0 0 0"/></body>'
        '<body name="mirrored_wing_membrane" pos="-0.05 0.15 -0.05">'
        f'<inertial pos="0 0 0" mass="{robot_description_fixtures.CAD_MEMBRANE_MASS}" '
        'fullinertia="1e-4 8e-5 1.6e-4 0 0 0"/></body>'
    )
    xml = mjcf_path.read_text(encoding="utf-8")
    assert xml.count(joint) == 1
    mjcf_path.write_text(xml.replace(joint, joint + parts), encoding="utf-8")
    overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    overlay["drives"][0]["wings"].append(
        {
            "joint": "mirrored_wing",
            "root_body": "mirrored_wing",
            "leading_edge": {
                "body": "mirrored_wing_leading_edge",
                "mass_source": "cad_shape",
            },
            "membrane": {"body": "mirrored_wing_membrane", "mass_source": "cad_shape"},
        }
    )
    overlay_path.write_text(json.dumps(overlay), encoding="utf-8")
    return overlay_path


def load_mirrored_robot_fixture() -> robot_description.RobotDescription:
    """This method loads the test robot with its one drive's mirrored wing given parts
    (a leading edge along the span and a membrane in the wing's plane) and a wing block,
    so both of its wings have root frames, as the FAAV's do.

    :return mirrored_robot_fixture: The RobotDescription.
    """
    folder = Path(tempfile.mkdtemp())
    try:
        mirrored_robot_fixture = _load(_write_mirrored_folder(folder))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return mirrored_robot_fixture


def _slab(corners: np.ndarray, normal: np.ndarray, thickness: float) -> np.ndarray:
    """Returns a flat polygon's corners offset half a thickness either way along its
    normal: the vertices of a thin slab, whose convex hull MuJoCo meshes."""
    offset = 0.5 * thickness * normal
    return np.vstack([corners + offset, corners - offset])


def _rotate(vector: np.ndarray, axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Returns a vector turned about a unit axis by an angle (Rodrigues' formula)."""
    angle = math.radians(angle_deg)
    return np.asarray(
        vector * math.cos(angle)
        + np.cross(axis, vector) * math.sin(angle)
        + axis * (axis @ vector) * (1.0 - math.cos(angle)),
        dtype=float,
    )


def tail_corners_fixture() -> dict[str, np.ndarray]:
    """This method returns the CAD robot's tail surfaces' corners (each a (4, 3)
    ndarray, in the body axes at the reference pose, in meters, root leading edge
    first), as the meshes are built from them.

    :return tail_corners_fixture: Each surface's corners, by its body's name.
    """
    aft = np.array([-1.0, 0.0, 0.0])
    tail_corners_fixture = {}
    for side, sign in (("right", 1.0), ("left", -1.0)):
        anhedral = math.radians(TAIL_ANHEDRAL_DEG)
        # Outboard and down (FRD's z is down) by the anhedral.
        span = np.array([0.0, sign * math.cos(anhedral), math.sin(anhedral)])
        root = FIN_ROOT * np.array([1.0, sign, 1.0])
        tail_corners_fixture[f"{side}_fin"] = np.array(
            [
                root,
                root + FIN_SPAN_M * span,
                root + FIN_SPAN_M * span + FIN_CHORD_M * aft,
                root + FIN_CHORD_M * aft,
            ]
        )
        # The ruddervator: from the fin's trailing edge, its chord turned about the
        # hinge (the fin's span) by the deflection, mirrored on the left.
        hinge_root = root + FIN_CHORD_M * aft
        chord = _rotate(aft, span, sign * RUDDERVATOR_DEFLECTION_DEG)
        tail_corners_fixture[f"{side}_ruddervator"] = np.array(
            [
                hinge_root,
                hinge_root + FIN_SPAN_M * span,
                hinge_root + FIN_SPAN_M * span + RUDDERVATOR_CHORD_M * chord,
                hinge_root + RUDDERVATOR_CHORD_M * chord,
            ]
        )
    up = np.array([0.0, 0.0, -1.0])
    tail_corners_fixture["vertical_fin"] = np.array(
        [
            VERTICAL_FIN_ROOT,
            VERTICAL_FIN_ROOT + VERTICAL_FIN_SPAN_M * up,
            VERTICAL_FIN_ROOT + VERTICAL_FIN_SPAN_M * up + VERTICAL_FIN_CHORD_M * aft,
            VERTICAL_FIN_ROOT + VERTICAL_FIN_CHORD_M * aft,
        ]
    )
    return tail_corners_fixture


def load_cad_robot_fixture(
    membrane_inboard_m: float = 0.0,
) -> robot_description.RobotDescription:
    """This method loads the mirrored wing test robot with meshes: each wing's parts a
    flat plate in its root frame (a spar along the leading edge and a tapered membrane,
    see the PLATE constants), and a tail of thin plates welded to the airframe (see
    tail_corners_fixture), so a Wing sliced from them has a known shape.

    The robot is loaded once to read each wing's root frame and parts' poses at the
    reference pose, so the plates can be written in each part's own frame.

    :param membrane_inboard_m: How far each membrane reaches inboard of its pivot, in
        meters: a tab at the root, its inboard edge slanting from the leading edge root
        back to 40 mm aft (as the FAAV's membrane reaches past its pivot). The default
        is 0.0 (no tab).
    :return cad_robot_fixture: The RobotDescription.
    """
    folder = Path(tempfile.mkdtemp())
    try:
        overlay_path = _write_mirrored_folder(folder)
        first = _load(overlay_path)
        model = first.model
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        drive = first.drives[0]
        meshes: dict[str, np.ndarray] = {}
        for key, (leading_edge_body, membrane_body) in drive.wing_part_bodies.items():
            # The wing's root frame at the reference pose: its origin and its axes'
            # world directions (the columns of its site's xmat: x aft, y outboard).
            site = model.site(drive.wing_root_sites[key]).id
            origin = data.site_xpos[site]
            axes = data.site_xmat[site].reshape(3, 3)
            spar = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, PLATE_SPAN_M, 0.0],
                    [0.002, PLATE_SPAN_M, 0.0],
                    [0.002, 0.0, 0.0],
                ]
            )
            membrane = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, PLATE_SPAN_M, 0.0],
                    [PLATE_TIP_CHORD_M, PLATE_SPAN_M, 0.0],
                    [PLATE_ROOT_CHORD_M, 0.0, 0.0],
                ]
            )
            if membrane_inboard_m > 0.0:
                # The tab inboard of the pivot, its corners on the slanted inboard edge
                # and along the trailing edge (the plate's convex hull is the mesh).
                membrane = np.vstack(
                    [
                        membrane,
                        [
                            [0.04, -membrane_inboard_m, 0.0],
                            [PLATE_ROOT_CHORD_M, -membrane_inboard_m, 0.0],
                        ],
                    ]
                )
            for body, corners in ((leading_edge_body, spar), (membrane_body, membrane)):
                slab_root = _slab(corners, np.array([0.0, 0.0, 1.0]), PLATE_THICKNESS_M)
                # From the root frame to world axes, then into the part's own frame.
                world = origin + slab_root @ axes.T
                body_id = model.body(body).id
                part_axes = data.xmat[body_id].reshape(3, 3)
                meshes[body] = (world - data.xpos[body_id]) @ part_axes
        # The tail's plates, in the airframe's frame (the world's at the reference pose:
        # the test robot's airframe isn't placed or turned).
        tail_bodies = ""
        for body, corners in tail_corners_fixture().items():
            normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
            meshes[body] = _slab(
                corners, normal / np.linalg.norm(normal), TAIL_THICKNESS_M
            )
            tail_bodies += (
                f'<body name="{body}" pos="0 0 0">'
                '<inertial pos="0 0 0" mass="1e-4" diaginertia="1e-9 1e-9 1e-9"/>'
                f'<geom type="mesh" mesh="{body}_mesh"/></body>'
            )
        mjcf_path = folder / "cad" / "robot.xml"
        xml = mjcf_path.read_text(encoding="utf-8")
        # The meshes as assets, each part's geom inside its body, and the tail's bodies
        # on the airframe, before its tail hinge body.
        assets = "".join(
            f'<mesh name="{body}_mesh" vertex="'
            + " ".join(f"{value:.17g}" for value in vertices.ravel())
            + '"/>'
            for body, vertices in meshes.items()
        )
        assert xml.count("<worldbody>") == 1 and "<asset>" not in xml
        xml = xml.replace("<worldbody>", f"<asset>{assets}</asset><worldbody>")
        for body in meshes:
            if body in tail_corners_fixture():
                continue
            start = xml.index(f'<body name="{body}"')
            end = xml.index(">", start) + 1
            xml = xml[:end] + f'<geom type="mesh" mesh="{body}_mesh"/>' + xml[end:]
        anchor = '<body name="tail" pos="-0.3 0 0">'
        assert xml.count(anchor) == 1
        xml = xml.replace(anchor, tail_bodies + anchor)
        mjcf_path.write_text(xml, encoding="utf-8")
        # The tail's surfaces' CAD bodies, by the names cad_aerodynamics_fixture uses.
        overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
        overlay["surfaces"] = [
            {"name": name, "bodies": [name.lower().replace(" ", "_")]}
            for name in (
                "Right Fin",
                "Right Ruddervator",
                "Left Fin",
                "Left Ruddervator",
                "Vertical Fin",
            )
        ]
        overlay_path.write_text(json.dumps(overlay), encoding="utf-8")
        cad_robot_fixture = _load(overlay_path)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return cad_robot_fixture


def load_sided_robot_fixture(
    sides: tuple[str, ...],
) -> robot_description.RobotDescription:
    """This method loads the sided test robot: one drive per given side, each flapping
    one wing, as the pterosaur's do.

    :param sides: The sides with a drive, from "left" and "right", in the drives' order.
    :return sided_robot_fixture: The RobotDescription.
    """
    folder = Path(tempfile.mkdtemp())
    try:
        sided_robot_fixture = _load(
            robot_flap_drives_fixtures.write_sided_robot_folder_fixture(folder, sides)
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return sided_robot_fixture
