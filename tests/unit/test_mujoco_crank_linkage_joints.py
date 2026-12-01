"""This module contains classes to test the MuJoCoCrankLinkageJoints class."""

import unittest
from typing import Any

import mujoco
import numpy as np

# noinspection PyProtectedMember
from pterasoftware import _mujoco_crank_linkage_joints
from tests.unit.fixtures import mujoco_crank_linkage_joints_fixtures as fixtures

# Gearbox crank joint angles over one full turn, in radians.
_JOINT_ANGLES_RAD = np.linspace(0.0, 2.0 * np.pi, 181)

# The flap plane maps to test: the FAAV's 180 degree rotation, the identity, a
# reflection, and a reflection with an odd rotation.
_MAPS = ((180.0, False), (0.0, False), (0.0, True), (37.0, True))


def _wrap(angle: np.ndarray | float) -> np.ndarray:
    """Returns angles wrapped to [-pi, pi)."""
    return np.asarray((np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi, dtype=float)


def _loop_gap(
    model: mujoco.MjModel,
    joints: _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints,
    joint_angle_rad: float,
) -> float:
    """Returns the distance between the link's end hinge and the gearbox crank's tip,
    with the mechanism's joints set in MuJoCo at a gearbox crank joint angle."""
    reference = mujoco.MjData(model)
    mujoco.mj_kinematics(model, reference)
    gearbox_crank = model.body("gearbox_crank").id
    link_end_hinge = model.joint("link_on_gearbox_crank_hinge").id
    tip_in_gearbox_crank = reference.xmat[gearbox_crank].reshape(3, 3).T @ (
        reference.xanchor[link_end_hinge] - reference.xpos[gearbox_crank]
    )
    data = mujoco.MjData(model)
    data.qpos[joints.qpos_indices] = joints.joint_angles(joint_angle_rad)
    mujoco.mj_kinematics(model, data)
    gearbox_crank_tip = (
        data.xpos[gearbox_crank]
        + data.xmat[gearbox_crank].reshape(3, 3) @ tip_in_gearbox_crank
    )
    return float(np.linalg.norm(data.xanchor[link_end_hinge] - gearbox_crank_tip))


def _finite_differences(
    joints: _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints,
    joint_angle_rad: float,
    h: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the joint angles' first and second derivatives by fourth order central
    differences."""
    q = [joints.joint_angles(joint_angle_rad + k * h) for k in (-2, -1, 0, 1, 2)]
    jacobian = (8.0 * _wrap(q[3] - q[1]) - _wrap(q[4] - q[0])) / (12.0 * h)
    hessian = (
        -_wrap(q[4] - q[2])
        + 16.0 * _wrap(q[3] - q[2])
        + 16.0 * _wrap(q[1] - q[2])
        - _wrap(q[0] - q[2])
    ) / (12.0 * h**2)
    return jacobian, hessian


class TestMuJoCoCrankLinkageJointsMaps(unittest.TestCase):
    """This class contains methods for testing MuJoCoCrankLinkageJoints under each flap
    plane map."""

    def test_finds_each_map_and_reference_pose(self) -> None:
        """Test that the handedness and the reference linkage crank angle are found for
        each map, and that a gearbox crank joint angle of zero gives every joint angle
        zero."""
        for rotation_deg, reflected in _MAPS:
            with self.subTest(rotation_deg=rotation_deg, reflected=reflected):
                model = fixtures.make_model_fixture(rotation_deg, reflected)
                joints = fixtures.make_mujoco_crank_linkage_joints_fixture(
                    model, rotation_deg=rotation_deg, reflected=reflected
                )
                self.assertEqual(joints.handedness, -1.0 if reflected else 1.0)
                self.assertAlmostEqual(
                    float(_wrap(joints.reference_linkage_crank_angle_rad)),
                    fixtures.REFERENCE_LINKAGE_CRANK_ANGLE_RAD,
                    places=12,
                )
                np.testing.assert_allclose(
                    joints.joint_angles(0.0), np.zeros(6, dtype=float), atol=1e-12
                )

    def test_flap_angle_follows_the_crank_linkage(self) -> None:
        """Test that the wing's joint angle is the CrankLinkage's flap angle change,
        turned into the model's flap plane, over a full turn, for each map."""
        linkage = fixtures.make_crank_linkage_fixture()
        for rotation_deg, reflected in _MAPS:
            with self.subTest(rotation_deg=rotation_deg, reflected=reflected):
                model = fixtures.make_model_fixture(rotation_deg, reflected)
                joints = fixtures.make_mujoco_crank_linkage_joints_fixture(
                    model, rotation_deg=rotation_deg, reflected=reflected
                )
                handedness = -1.0 if reflected else 1.0
                for joint_angle_rad in _JOINT_ANGLES_RAD:
                    angles = joints.joint_angles(joint_angle_rad)
                    # The gearbox crank hinge's axis is +x, so a positive joint angle
                    # turns the crank by handedness times it in CrankLinkage's flap
                    # plane.
                    linkage_crank_angle_rad = (
                        fixtures.REFERENCE_LINKAGE_CRANK_ANGLE_RAD
                        + handedness * joint_angle_rad
                    )
                    flap_change_rad = float(
                        linkage.wing_angle(linkage_crank_angle_rad)
                    ) - float(
                        linkage.wing_angle(fixtures.REFERENCE_LINKAGE_CRANK_ANGLE_RAD)
                    )
                    # The wing hinge's axis is -x.
                    expected_rad = -handedness * flap_change_rad
                    self.assertLess(abs(float(_wrap(angles[3] - expected_rad))), 1e-12)

    def test_the_loop_closes_for_each_map(self) -> None:
        """Test that the link's end hinge stays on the gearbox crank's tip over a full
        turn, with the joints set in MuJoCo, for each map."""
        for rotation_deg, reflected in _MAPS:
            with self.subTest(rotation_deg=rotation_deg, reflected=reflected):
                model = fixtures.make_model_fixture(rotation_deg, reflected)
                joints = fixtures.make_mujoco_crank_linkage_joints_fixture(
                    model, rotation_deg=rotation_deg, reflected=reflected
                )
                worst = max(
                    _loop_gap(model, joints, joint_angle_rad)
                    for joint_angle_rad in _JOINT_ANGLES_RAD
                )
                self.assertLess(worst, 1e-14)

    def test_derivatives_match_finite_differences_for_each_map(self) -> None:
        """Test that the analytical derivatives match finite differences over a full
        turn, for each map."""
        for rotation_deg, reflected in _MAPS:
            with self.subTest(rotation_deg=rotation_deg, reflected=reflected):
                model = fixtures.make_model_fixture(rotation_deg, reflected)
                joints = fixtures.make_mujoco_crank_linkage_joints_fixture(
                    model, rotation_deg=rotation_deg, reflected=reflected
                )
                for joint_angle_rad in _JOINT_ANGLES_RAD:
                    jacobian, hessian = joints.jacobian_and_hessian(joint_angle_rad)
                    expected_jacobian, expected_hessian = _finite_differences(
                        joints, joint_angle_rad
                    )
                    np.testing.assert_allclose(jacobian, expected_jacobian, atol=1e-8)
                    np.testing.assert_allclose(hessian, expected_hessian, atol=1e-5)


class TestMuJoCoCrankLinkageJointsFollowers(unittest.TestCase):
    """This class contains methods for testing the mirrored wing and the rotor."""

    joints: _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints

    @classmethod
    def setUpClass(cls) -> None:
        """Set up the shared test fixtures."""
        cls.joints = fixtures.make_mujoco_crank_linkage_joints_fixture()

    def test_the_link_end_bearing_turns_with_the_gearbox_crank(self) -> None:
        """Test that the link's end bearing keeps its reference orientation relative to
        the gearbox crank over a full turn (its inner ring on the gearbox crank's tip),
        with the joints set in MuJoCo."""
        model = fixtures.make_model_fixture()
        gearbox_crank = model.body("gearbox_crank").id
        link_end = model.body("link_end").id
        reference = mujoco.MjData(model)
        mujoco.mj_kinematics(model, reference)
        reference_relative = reference.xmat[gearbox_crank].reshape(
            3, 3
        ).T @ reference.xmat[link_end].reshape(3, 3)
        for joint_angle_rad in _JOINT_ANGLES_RAD:
            data = mujoco.MjData(model)
            data.qpos[self.joints.qpos_indices] = self.joints.joint_angles(
                joint_angle_rad
            )
            mujoco.mj_kinematics(model, data)
            relative = data.xmat[gearbox_crank].reshape(3, 3).T @ data.xmat[
                link_end
            ].reshape(3, 3)
            np.testing.assert_allclose(relative, reference_relative, atol=1e-12)

    def test_the_mirrored_wing_turns_opposite_the_wing(self) -> None:
        """Test that the mirrored wing turns the same amount the other way in the flap
        plane."""
        signs = self.joints.signs
        for joint_angle_rad in _JOINT_ANGLES_RAD:
            angles = self.joints.joint_angles(joint_angle_rad)
            self.assertAlmostEqual(
                signs[4] * angles[4], -signs[3] * angles[3], places=12
            )

    def test_the_rotor_turns_at_the_linkage_gear_ratio(self) -> None:
        """Test that the rotor turns the CrankLinkage's gear_ratio times the gearbox
        crank."""
        for joint_angle_rad in _JOINT_ANGLES_RAD:
            angles = self.joints.joint_angles(joint_angle_rad)
            self.assertAlmostEqual(angles[5], fixtures.GEAR_RATIO * angles[0], places=9)

    def test_reads_a_flipped_hinge_axis(self) -> None:
        """Test that a wing hinge whose axis points the other way still closes the loop,
        because each hinge's sign is read from the model."""
        model = fixtures.make_model_fixture(wing_axis_sign=1.0)
        joints = fixtures.make_mujoco_crank_linkage_joints_fixture(model)
        self.assertEqual(joints.signs[3], 1.0)
        for joint_angle_rad in _JOINT_ANGLES_RAD[::10]:
            self.assertLess(_loop_gap(model, joints, joint_angle_rad), 1e-14)

    def test_without_mirrored_wing_and_rotor(self) -> None:
        """Test a linkage with only its four required joints."""
        model = fixtures.make_model_fixture(
            include_mirrored_wing=False, include_rotor=False
        )
        joints = _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints(
            model,
            fixtures.make_crank_linkage_fixture(),
            gearbox_crank_joint="gearbox_crank_hinge",
            link_on_wing_crank_joint="link_on_wing_crank_hinge",
            link_on_gearbox_crank_joint="link_on_gearbox_crank_hinge",
            wing_joint="wing_hinge",
            outboard_direction=fixtures.directions()[0],
            up_direction=fixtures.directions()[1],
        )
        self.assertEqual(joints.joint_angles(1.0).shape, (4,))
        jacobian, hessian = joints.jacobian_and_hessian(1.0)
        self.assertEqual(jacobian.shape, (4,))
        self.assertEqual(hessian.shape, (4,))


class TestMuJoCoCrankLinkageJointsValidation(unittest.TestCase):
    """This class contains methods for testing MuJoCoCrankLinkageJoints's checks."""

    def test_different_dimensions_raise(self) -> None:
        """Test that a model whose linkage dimensions differ from the CrankLinkage's
        (here the shoulder 0.15 mm further from the gearbox) raises a ValueError."""
        linkage = fixtures.make_crank_linkage_fixture(
            gearbox_to_shoulder_y=fixtures.GEARBOX_TO_SHOULDER_Y + 0.00015
        )
        with self.assertRaises(ValueError):
            fixtures.make_mujoco_crank_linkage_joints_fixture(linkage=linkage)

    def test_other_branch_raises(self) -> None:
        """Test that a model with the link on the linkage's other branch raises a
        ValueError, since no map puts its reference pose on the CrankLinkage's."""
        model = fixtures.make_model_fixture(other_branch=True)
        with self.assertRaises(ValueError):
            fixtures.make_mujoco_crank_linkage_joints_fixture(model)

    def test_wrong_up_direction_raises(self) -> None:
        """Test that stating the directions of the reflected map for an unreflected
        model raises a ValueError."""
        with self.assertRaises(ValueError):
            fixtures.make_mujoco_crank_linkage_joints_fixture(
                fixtures.make_model_fixture(), reflected=True
            )

    def test_tilted_axis_raises(self) -> None:
        """Test that a hinge not parallel to the gearbox crank's raises a ValueError."""
        model = fixtures.make_model_fixture(tilted_link_axis=True)
        with self.assertRaises(ValueError):
            fixtures.make_mujoco_crank_linkage_joints_fixture(model)

    def test_missing_joint_raises(self) -> None:
        """Test that a joint name the model doesn't have raises a ValueError."""
        with self.assertRaises(ValueError):
            _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints(
                fixtures.make_model_fixture(),
                fixtures.make_crank_linkage_fixture(),
                gearbox_crank_joint="no_such_hinge",
                link_on_wing_crank_joint="link_on_wing_crank_hinge",
                link_on_gearbox_crank_joint="link_on_gearbox_crank_hinge",
                wing_joint="wing_hinge",
                outboard_direction=fixtures.directions()[0],
                up_direction=fixtures.directions()[1],
            )

    def test_not_a_crank_linkage_raises(self) -> None:
        """Test that a linkage that isn't a CrankLinkage raises a TypeError."""
        bad_linkage: Any = "not a CrankLinkage"
        with self.assertRaises(TypeError):
            _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints(
                fixtures.make_model_fixture(),
                bad_linkage,
                gearbox_crank_joint="gearbox_crank_hinge",
                link_on_wing_crank_joint="link_on_wing_crank_hinge",
                link_on_gearbox_crank_joint="link_on_gearbox_crank_hinge",
                wing_joint="wing_hinge",
                outboard_direction=fixtures.directions()[0],
                up_direction=fixtures.directions()[1],
            )

    def test_invalid_rotor_direction_raises(self) -> None:
        """Test that a rotor_direction other than 1.0 or -1.0 raises a ValueError."""
        with self.assertRaises(ValueError):
            _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints(
                fixtures.make_model_fixture(),
                fixtures.make_crank_linkage_fixture(),
                gearbox_crank_joint="gearbox_crank_hinge",
                link_on_wing_crank_joint="link_on_wing_crank_hinge",
                link_on_gearbox_crank_joint="link_on_gearbox_crank_hinge",
                wing_joint="wing_hinge",
                outboard_direction=fixtures.directions()[0],
                up_direction=fixtures.directions()[1],
                rotor_joint="rotor_hinge",
                rotor_direction=0.5,
            )


if __name__ == "__main__":
    unittest.main()
