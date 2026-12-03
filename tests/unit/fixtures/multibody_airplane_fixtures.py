"""This module contains functions to create robots and wing files for testing
multibody_airplane."""

import json
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

from pterasoftware import robot_description
from tests.unit.fixtures import robot_description_fixtures, robot_flap_drives_fixtures

# The test outline's scale: a 0.3 m reference length for two 150 mm wings, so one
# outline millimeter is one millimeter of wing.
SPAN_M = 0.15
SPANWISE_PANEL_WIDTH_M = 0.02
ROOT_CHORD_M = 0.005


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


def _load(overlay_path: Path) -> robot_description.RobotDescription:
    """Loads a robot, quietly."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return robot_description.RobotDescription(overlay_path)


def load_mirrored_robot_fixture() -> robot_description.RobotDescription:
    """This method loads the test robot with its one drive's mirrored wing given parts
    (a leading edge along the span and a membrane in the wing's plane) and a wing block,
    so both of its wings have root frames, as the FAAV's do.

    :return mirrored_robot_fixture: The RobotDescription.
    """
    folder = Path(tempfile.mkdtemp())
    try:
        overlay_path = robot_description_fixtures.write_robot_folder_fixture(
            folder, with_rotor=True, with_wings=True
        )
        # The mirrored wing's parts, on the right: a leading edge outboard (+y) of the
        # shoulder with its least inertia along y, and a membrane aft (-x) with its
        # greatest inertia about z (its plane's normal).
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
                "parameters_path": "wing.json",
                "root_body": "mirrored_wing",
                "leading_edge": {
                    "body": "mirrored_wing_leading_edge",
                    "mass_source": "cad_shape",
                },
                "membrane": {
                    "body": "mirrored_wing_membrane",
                    "mass_source": "cad_shape",
                },
            }
        )
        overlay_path.write_text(json.dumps(overlay), encoding="utf-8")
        mirrored_robot_fixture = _load(overlay_path)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return mirrored_robot_fixture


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
