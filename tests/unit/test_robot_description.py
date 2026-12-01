"""This module contains classes to test the RobotDescription class."""

import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from pterasoftware import robot_description
from tests.unit.fixtures import robot_description_fixtures as fixtures


class _TemporaryFolderTestCase(unittest.TestCase):
    """A TestCase with a fresh temporary folder for each test."""

    folder: Path

    def setUp(self) -> None:
        """Make the temporary folder."""
        self.folder = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        """Remove the temporary folder."""
        shutil.rmtree(self.folder, ignore_errors=True)

    def load(self, **kwargs: Any) -> robot_description.RobotDescription:
        """Writes a robot folder with the fixture's options and loads it."""
        overlay_path = fixtures.write_robot_folder_fixture(self.folder, **kwargs)
        return robot_description.RobotDescription(overlay_path)


class TestRobotDescriptionLoads(_TemporaryFolderTestCase):
    """This class contains methods for testing what a matching robot folder loads to."""

    def test_loads_without_warning(self) -> None:
        """Test that a CAD matching its crank linkage file loads with nothing snapped
        and no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            robot = self.load()
        self.assertEqual(robot.snaps, ())
        self.assertEqual(len(robot.drives), 1)

    def test_frees_the_base_and_welds_the_tail(self) -> None:
        """Test that the base body gets a free joint and the welded joint is gone."""
        model = self.load().model
        base = model.body("airframe").id
        joint_types = [
            model.jnt_type[j] for j in range(model.njnt) if model.jnt_bodyid[j] == base
        ]
        self.assertEqual(joint_types, [mujoco.mjtJoint.mjJNT_FREE])
        self.assertEqual(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tail_hinge"), -1
        )
        # The free joint (7) and the five mechanism hinges.
        self.assertEqual(model.nq, 12)

    def test_removes_the_listed_equality(self) -> None:
        """Test that the listed soft equality constraint is removed."""
        self.assertEqual(self.load().model.neq, 0)

    def test_drive_is_built_from_the_files(self) -> None:
        """Test that the drive's CrankLinkage comes from its files, and its joints are
        the overlay's, mapped for the left side."""
        drive = self.load().drives[0]
        self.assertEqual(drive.name, "flap")
        self.assertEqual(drive.side, "left")
        self.assertAlmostEqual(drive.linkage.gear_ratio, fixtures.GEAR_RATIO)
        self.assertEqual(
            drive.joints.joint_names,
            (
                "gearbox_crank_hinge",
                "link_on_wing_crank_hinge",
                "link_on_gearbox_crank_hinge",
                "wing_hinge",
                "mirrored_wing_hinge",
            ),
        )
        # The left side in FRD body axes maps the flap plane by a rotation, like the
        # FAAV's.
        self.assertEqual(drive.joints.handedness, 1.0)
        self.assertAlmostEqual(
            float(
                (drive.joints.reference_linkage_crank_angle_rad + np.pi) % (2.0 * np.pi)
                - np.pi
            ),
            float(fixtures.REFERENCE_LINKAGE_CRANK_ANGLE_RAD),
            places=9,
        )


class TestRobotDescriptionLinkageCheck(_TemporaryFolderTestCase):
    """This class contains methods for testing the CAD linkage's check against its crank
    linkage file."""

    def test_differences_of_a_micrometer_or_more_raise(self) -> None:
        """Test that a shoulder 0.15 mm from where the file puts it raises a ValueError
        naming the gearbox to shoulder offset."""
        with self.assertRaises(ValueError) as context:
            self.load(shoulder_error=0.00015)
        self.assertIn("gearbox to shoulder offset", str(context.exception))
        self.assertIn("0.1500 mm", str(context.exception))

    def test_float_noise_is_snapped_with_a_warning(self) -> None:
        """Test that a 0.3 micrometer difference in the link's length is snapped, with a
        warning, so the linkage is exact."""
        with self.assertWarns(UserWarning):
            robot = self.load(link_noise=3e-7)
        self.assertEqual(len(robot.snaps), 1)
        self.assertIn("flap", robot.snaps[0])
        # The snapped model passed MuJoCoCrankLinkageJoints's check (to 0.1 micrometer),
        # and its link is now exactly the file's length.
        model = robot.model
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        link_length = np.linalg.norm(
            data.xanchor[model.joint("link_on_gearbox_crank_hinge").id]
            - data.xanchor[model.joint("link_on_wing_crank_hinge").id]
        )
        self.assertAlmostEqual(float(link_length), fixtures.LINK_LENGTH, places=12)

    def test_snapping_keeps_the_wing_where_the_cad_has_it(self) -> None:
        """Test that snapping moves only the link, its end bearing, and the gearbox
        crank, never the wing."""
        reference = self.load()
        shutil.rmtree(self.folder)
        self.folder.mkdir()
        with self.assertWarns(UserWarning):
            snapped = self.load(link_noise=3e-7)
        positions = []
        for robot in (reference, snapped):
            data = mujoco.MjData(robot.model)
            mujoco.mj_kinematics(robot.model, data)
            positions.append(data.xpos.copy())
        for name in ("airframe", "wing", "mirrored_wing", "tail"):
            body = reference.model.body(name).id
            np.testing.assert_allclose(
                positions[1][body], positions[0][body], atol=1e-15
            )


class TestRobotDescriptionOverlayChecks(_TemporaryFolderTestCase):
    """This class contains methods for testing the overlay's validation."""

    def test_wrong_format_version_raises(self) -> None:
        """Test that an overlay with another format_version raises a ValueError."""
        with self.assertRaises(ValueError):
            self.load(overlay_changes={"format_version": 2})

    def test_missing_key_raises(self) -> None:
        """Test that an overlay without base_body raises a ValueError."""
        with self.assertRaises(ValueError):
            self.load(overlay_changes={"base_body": None})

    def test_cad_axes_other_than_frd_raise(self) -> None:
        """Test that cad_axes other than "FRD" raises a ValueError."""
        with self.assertRaises(ValueError):
            self.load(overlay_changes={"cad_axes": "FLU"})

    def test_missing_cad_export_raises(self) -> None:
        """Test that an mjcf_path that doesn't exist raises a ValueError."""
        with self.assertRaises(ValueError):
            self.load(overlay_changes={"mjcf_path": "cad/missing.xml"})

    def test_unknown_welded_joint_raises(self) -> None:
        """Test that welding a joint the export doesn't have raises a ValueError."""
        with self.assertRaises(ValueError):
            self.load(overlay_changes={"welded_joints": ["no_such_joint"]})

    def test_unknown_equality_raises(self) -> None:
        """Test that removing an equality the export doesn't have raises a
        ValueError."""
        with self.assertRaises(ValueError):
            self.load(overlay_changes={"removed_equalities": ["no_such_equality"]})

    def test_bad_side_raises(self) -> None:
        """Test that a side other than "left" or "right" raises a ValueError."""
        with self.assertRaises(ValueError):
            self.load(drive_changes={"side": "middle"})

    def test_unknown_drive_joint_raises(self) -> None:
        """Test that a drive naming a joint the export doesn't have raises a
        ValueError."""
        joints = {
            "gearbox_crank": "no_such_hinge",
            "link_on_wing_crank": "link_on_wing_crank_hinge",
            "link_on_gearbox_crank": "link_on_gearbox_crank_hinge",
            "wing": "wing_hinge",
        }
        with self.assertRaises(ValueError):
            self.load(drive_changes={"joints": joints})

    def test_wrong_side_raises(self) -> None:
        """Test that stating the right side for a left side linkage raises a ValueError
        (the shoulder isn't where the crank linkage file puts it)."""
        with self.assertRaises(ValueError):
            self.load(drive_changes={"side": "right"})


if __name__ == "__main__":
    unittest.main()
