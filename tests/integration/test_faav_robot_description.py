"""Integration tests that load the FAAV's MuJoCo robot model from its real CAD export.

The FAAV's CAD export (robots/faav/cad/) isn't in version control, since it is the
hardware's design and this repository is public. So these tests run only where the
export is present (a developer's machine with it in place) and are skipped everywhere
else, including CI. The unit tests in tests/unit/test_robot_description.py cover the
loader's logic on a small made up robot; these check the real FAAV against its overlay
and parameter files, and fail if a re-export or a parameter change makes them disagree.
"""

import unittest
import warnings
from pathlib import Path

import numpy as np

from pterasoftware import robot_description

# The FAAV's robot folder, from the repository root.
_FAAV_FOLDER = Path(__file__).resolve().parents[2] / "robots" / "faav"
_FAAV_OVERLAY = _FAAV_FOLDER / "faav_mujoco_overlay.json"
_FAAV_CAD_EXPORT = _FAAV_FOLDER / "cad" / "FAAV-Assembly.xml"


@unittest.skipUnless(
    _FAAV_CAD_EXPORT.is_file(),
    "needs the FAAV's CAD export in robots/faav/cad/ (not in version control)",
)
class TestFaavRobotDescription(unittest.TestCase):
    """This class contains methods for testing that the FAAV's real CAD export loads
    against its overlay and parameter files."""

    robot: robot_description.RobotDescription

    @classmethod
    def setUpClass(cls) -> None:
        """Load the FAAV's robot model.

        Any snap warning (the export's float precision) is recorded rather than shown,
        and checked below.
        """
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            cls.robot = robot_description.RobotDescription(_FAAV_OVERLAY)

    def test_has_one_drive_on_the_left(self) -> None:
        """Test that the FAAV has its one drive, on the left side, with the mirrored
        wing driven through the gear mesh and the motor's rotor as its own hinge."""
        self.assertEqual(len(self.robot.drives), 1)
        drive = self.robot.drives[0]
        self.assertEqual(drive.name, "flap")
        self.assertEqual(drive.side, "left")
        # The gearbox crank, the link's two hinges, the wing, the mirrored wing, and the
        # rotor.
        self.assertEqual(len(drive.joints.joint_names), 6)
        self.assertEqual(drive.rotor_joint, drive.joints.joint_names[-1])
        # The left side in FRD body axes maps the flap plane by a rotation.
        self.assertEqual(drive.joints.handedness, 1.0)

    def test_frees_the_base_and_welds_the_tail(self) -> None:
        """Test that the model has the free joint (7 qpos) and only the six mechanism
        hinges (the rotor's among them), so the tail is welded."""
        self.assertEqual(self.robot.model.nq, 13)
        self.assertEqual(self.robot.model.neq, 0)

    def test_snaps_only_float_precision(self) -> None:
        """Test that anything snapped was the export's float precision (the loader
        raises for 1 micrometer or more, so loading at all proves it, and each snap's
        message says so)."""
        for snap in self.robot.snaps:
            self.assertIn("float precision", snap)

    def test_cad_pose_is_within_the_stroke(self) -> None:
        """Test that the flap angle at the CAD pose lies within the crank linkage's
        stroke."""
        drive = self.robot.drives[0]
        min_angle_rad, max_angle_rad = drive.linkage.angle_range()
        reference_rad = drive.joints.reference_flap_angle_rad
        self.assertGreaterEqual(reference_rad, min_angle_rad)
        self.assertLessEqual(reference_rad, max_angle_rad)
        # Sanity check on the scale: the FAAV's stroke is about 60 deg.
        self.assertAlmostEqual(
            float(np.rad2deg(max_angle_rad - min_angle_rad)), 60.0, delta=1.0
        )


if __name__ == "__main__":
    unittest.main()
