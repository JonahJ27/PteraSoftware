"""This module contains classes to test the RobotDescription class."""

import json
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from pterasoftware import _transformations, robot_description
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


def _mass_properties(
    model: mujoco.MjModel,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Returns a model's total mass, center of mass, and inertia tensor about its center
    of mass (in world axes), at its reference pose, from the compiled bodies."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    masses = model.body_mass[1:]
    total = float(masses.sum())
    com = (masses[:, None] * data.xipos[1:]).sum(axis=0) / total
    tensor = np.zeros((3, 3), dtype=float)
    for body in range(1, model.nbody):
        frame = data.ximat[body].reshape(3, 3)
        offset = data.xipos[body] - com
        tensor += frame @ np.diag(model.body_inertia[body]) @ frame.T
        tensor += model.body_mass[body] * (
            offset @ offset * np.eye(3, dtype=float) - np.outer(offset, offset)
        )
    return total, com, tensor


def _body_tensor(
    model: mujoco.MjModel, name: str
) -> tuple[float, np.ndarray, np.ndarray]:
    """Returns a body's mass, center of mass, and inertia tensor about its center of
    mass (in world axes), at the reference pose."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    body = model.body(name).id
    frame = data.ximat[body].reshape(3, 3)
    return (
        float(model.body_mass[body]),
        data.xipos[body].copy(),
        frame @ np.diag(model.body_inertia[body]) @ frame.T,
    )


class TestRobotDescriptionRotor(_TemporaryFolderTestCase):
    """This class contains methods for testing the motor's split into a stator and a
    spinning rotor."""

    def load_quietly(self, **kwargs: Any) -> robot_description.RobotDescription:
        """Loads a fixture robot, recording the mass report's warning."""
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            return self.load(**kwargs)

    def test_rotor_turns_at_the_gear_ratio(self) -> None:
        """Test that the rotor's hinge joins the drive's joints and turns at the gear
        ratio times the gearbox crank."""
        joints = self.load_quietly(with_rotor=True).drives[0].joints
        self.assertEqual(joints.joint_names[-1], "flap_rotor_hinge")
        for joint_angle_rad in np.linspace(-np.pi, np.pi, 13):
            angles = joints.joint_angles(joint_angle_rad)
            self.assertAlmostEqual(
                angles[-1], fixtures.GEAR_RATIO * angles[0], places=9
            )

    def test_rotor_has_its_inertia_about_its_axis(self) -> None:
        """Test that the rotor's inertia about its own hinge is the powertrain file's,
        from MuJoCo's mass matrix (independent of how the rotor body was built)."""
        model = self.load_quietly(with_rotor=True).model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        M = np.zeros((model.nv, model.nv), dtype=float)
        mujoco.mj_fullM(model, data, M)
        dof = model.jnt_dofadr[model.joint("flap_rotor_hinge").id]
        self.assertAlmostEqual(M[dof, dof], fixtures.ROTOR_INERTIA, places=15)

    def test_split_keeps_the_robot_mass_properties(self) -> None:
        """Test that the stator and the rotor together have the CAD motor's mass, center
        of mass, and inertia, so the whole robot's are unchanged (the rotor counts
        once)."""
        without = _mass_properties(self.load_quietly().model)
        shutil.rmtree(self.folder)
        self.folder.mkdir()
        with_rotor = _mass_properties(self.load_quietly(with_rotor=True).model)
        self.assertAlmostEqual(with_rotor[0], without[0], places=15)
        np.testing.assert_allclose(with_rotor[1], without[1], atol=1e-15)
        np.testing.assert_allclose(with_rotor[2], without[2], atol=1e-15)

    def test_rotor_sits_at_its_offset_from_the_motor(self) -> None:
        """Test that the rotor's center of mass is the powertrain file's offset along
        the motor's axis from the CAD motor's center of mass, positive toward the output
        (the gearbox body, at +x here), so the file's -2 mm puts it at -x."""
        motor_com = _body_tensor(self.load_quietly().model, "motor")[1]
        shutil.rmtree(self.folder)
        self.folder.mkdir()
        model = self.load_quietly(with_rotor=True).model
        rotor_com = _body_tensor(model, "flap_rotor")[1]
        np.testing.assert_allclose(
            rotor_com,
            motor_com + fixtures.ROTOR_OFFSET * np.array([1.0, 0.0, 0.0]),
            atol=1e-15,
        )

    def test_without_rotor_mass_the_motor_keeps_its_mass(self) -> None:
        """Test that with no rotor mass in the powertrain file the stator keeps the
        motor's whole mass, and the report says so."""
        robot = self.load_quietly(with_rotor=True, rotor_mass=None)
        self.assertAlmostEqual(
            float(robot.model.body_mass[robot.model.body("motor").id]),
            fixtures.MOTOR_MASS,
            places=15,
        )
        self.assertTrue(any("no rotor_mass_kg" in line for line in robot.mass_report))

    def test_rotor_heavier_than_the_motor_raises(self) -> None:
        """Test that a rotor heavier than the CAD motor raises a ValueError."""
        with self.assertRaises(ValueError):
            self.load_quietly(with_rotor=True, rotor_mass=0.05)


class TestRobotDescriptionWingMasses(_TemporaryFolderTestCase):
    """This class contains methods for testing the wing parts' mass sources and the mass
    report."""

    def load_quietly(self, **kwargs: Any) -> robot_description.RobotDescription:
        """Loads a fixture robot, recording the mass report's warning."""
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            return self.load(**kwargs)

    def reload(self, **kwargs: Any) -> robot_description.RobotDescription:
        """Loads a fixture robot in a fresh folder."""
        shutil.rmtree(self.folder)
        self.folder.mkdir()
        return self.load_quietly(**kwargs)

    def test_cad_keeps_the_cad_masses(self) -> None:
        """Test that the "cad" source leaves each part's mass as the CAD's."""
        model = self.load_quietly(
            with_wings=True, leading_edge_source="cad", membrane_source="cad"
        ).model
        self.assertAlmostEqual(
            _body_tensor(model, "wing_leading_edge")[0], fixtures.CAD_LEADING_EDGE_MASS
        )
        self.assertAlmostEqual(
            _body_tensor(model, "wing_membrane")[0], fixtures.CAD_MEMBRANE_MASS
        )

    def test_cad_shape_scales_mass_and_inertia_and_keeps_the_shape(self) -> None:
        """Test that the "cad_shape" source gives each part the file's mass, keeps its
        center of mass, and scales its inertia tensor by the mass ratio."""
        cad = self.load_quietly(
            with_wings=True, leading_edge_source="cad", membrane_source="cad"
        ).model
        scaled = self.reload(with_wings=True).model
        for body, cad_mass, file_mass in (
            (
                "wing_leading_edge",
                fixtures.CAD_LEADING_EDGE_MASS,
                fixtures.FILE_LEADING_EDGE_MASS,
            ),
            ("wing_membrane", fixtures.CAD_MEMBRANE_MASS, fixtures.FILE_MEMBRANE_MASS),
        ):
            mass_cad, com_cad, tensor_cad = _body_tensor(cad, body)
            mass_scaled, com_scaled, tensor_scaled = _body_tensor(scaled, body)
            self.assertAlmostEqual(mass_scaled, file_mass, places=15)
            np.testing.assert_allclose(com_scaled, com_cad, atol=1e-15)
            np.testing.assert_allclose(
                tensor_scaled, tensor_cad * file_mass / cad_mass, atol=1e-15
            )

    def test_mass_report_is_a_warning_and_a_property(self) -> None:
        """Test that the mass report is shown as a warning on load and kept as a
        property, with a line for the rotor and each wing part."""
        with self.assertWarns(UserWarning) as context:
            robot = self.load(with_rotor=True, with_wings=True)
        self.assertIn("masses", str(context.warning))
        self.assertEqual(len(robot.mass_report), 3)
        self.assertTrue(any("leading_edge" in line for line in robot.mass_report))
        self.assertTrue(any("membrane" in line for line in robot.mass_report))

    def test_bad_mass_source_raises(self) -> None:
        """Test that a mass source other than "cad" or "cad_shape" raises a
        ValueError."""
        with self.assertRaises(ValueError):
            self.load_quietly(with_wings=True, membrane_source="parameters")

    def test_inertia_about_an_axis_matches_a_hand_computation(self) -> None:
        """Test that the inertia about an axis line (the mass report's hinge inertias)
        is the body's own inertia about the parallel line through its center of mass
        plus the parallel axis term, for a body turned relative to world axes."""
        # A 2 kg body 0.2 m along y, its principal axes turned 90 degrees about z (so
        # its principal x axis is along world y), with principal moments 1, 2, and 3.
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body pos="0 0.2 0" euler="0 0 90">'
            '<inertial pos="0 0 0" mass="2" diaginertia="1 2 3"/>'
            '<joint type="free"/></body></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        cases = [
            # About world x (the body's principal y, moment 2) through the origin, so
            # the moment plus the mass times 0.2 squared.
            (np.zeros(3), np.array([1.0, 0.0, 0.0]), 2.0 + 2.0 * 0.04),
            # The same line through a point further along it: unchanged.
            (np.array([5.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 2.0 + 2.0 * 0.04),
            # About world y (the body's principal x, moment 1) through the origin: the
            # center of mass is on the line, so no parallel axis term.
            (np.zeros(3), np.array([0.0, 1.0, 0.0]), 1.0),
            # About world z (moment 3) through the origin, so the moment plus the mass
            # times 0.2 squared.
            (np.zeros(3), np.array([0.0, 0.0, 1.0]), 3.0 + 2.0 * 0.04),
        ]
        for point, direction, expected in cases:
            with self.subTest(point=point, direction=direction):
                self.assertAlmostEqual(
                    robot_description._inertia_about_axis(
                        model, data, 1, point, direction
                    ),
                    expected,
                    places=12,
                )

    def test_nan_file_mass_with_cad_keeps_the_cad_mass(self) -> None:
        """Test that a "cad" part whose file mass is NaN loads with the CAD's mass and
        inertia, and that the report gives the file's mass as not given."""
        cad = self.load_quietly(
            with_wings=True, leading_edge_source="cad", membrane_source="cad"
        ).model
        robot = self.reload(
            with_wings=True,
            membrane_source="cad",
            wing_file_changes={"membrane": {"mass_kg": float("nan")}},
        )
        # The membrane keeps the CAD's mass, center of mass, and tensor.
        mass_cad, com_cad, tensor_cad = _body_tensor(cad, "wing_membrane")
        mass, com, tensor = _body_tensor(robot.model, "wing_membrane")
        self.assertAlmostEqual(mass, mass_cad, places=15)
        np.testing.assert_allclose(com, com_cad, atol=1e-15)
        np.testing.assert_allclose(tensor, tensor_cad, atol=1e-15)
        # The leading edge ("cad_shape") still takes the file's mass.
        self.assertAlmostEqual(
            _body_tensor(robot.model, "wing_leading_edge")[0],
            fixtures.FILE_LEADING_EDGE_MASS,
            places=15,
        )
        membrane_line = next(line for line in robot.mass_report if " membrane " in line)
        self.assertIn("file no mass", membrane_line)

    def test_nan_file_mass_with_cad_shape_raises(self) -> None:
        """Test that a "cad_shape" part whose file mass is NaN raises a ValueError,
        rather than quietly keeping the CAD's mass."""
        with self.assertRaisesRegex(ValueError, "no mass to scale to"):
            self.load_quietly(
                with_wings=True,
                wing_file_changes={"membrane": {"mass_kg": float("nan")}},
            )

    def test_nan_file_inertia_is_reported_as_not_given(self) -> None:
        """Test that a NaN file flap inertia loads and is reported as no inertia."""
        robot = self.load_quietly(
            with_wings=True,
            wing_file_changes={"leading_edge": {"flap_inertia_kg_m2": float("nan")}},
        )
        leading_edge_line = next(
            line for line in robot.mass_report if " leading_edge " in line
        )
        self.assertIn("no inertia", leading_edge_line)

    def test_bad_file_mass_or_inertia_raises(self) -> None:
        """Test that a file mass or flap inertia that is neither a positive number nor
        NaN raises a ValueError."""
        for key in ("mass_kg", "flap_inertia_kg_m2"):
            for value in (0.0, -1e-3, float("inf"), True):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        self.reload(
                            with_wings=True,
                            wing_file_changes={"membrane": {key: value}},
                        )

    def test_unknown_part_body_raises(self) -> None:
        """Test that a wing part naming a body the export doesn't have raises a
        ValueError."""
        wings: list[dict[str, Any]] = [
            {
                "joint": "wing",
                "root_body": "wing",
                "leading_edge": {"body": "no_such_body", "mass_source": "cad"},
                "membrane": {"body": "wing_membrane", "mass_source": "cad"},
            }
        ]
        with self.assertRaises(ValueError):
            self.load_quietly(drive_changes={"wings": wings})

    def test_unknown_wing_joint_raises(self) -> None:
        """Test that a wing block's joint other than the drive's "wing" or
        "mirrored_wing" raises a ValueError."""
        wings: list[dict[str, Any]] = [
            {
                "joint": "tail",
                "root_body": "wing",
                "leading_edge": {"body": "wing_leading_edge", "mass_source": "cad"},
                "membrane": {"body": "wing_membrane", "mass_source": "cad"},
            }
        ]
        with self.assertRaises(ValueError):
            self.load_quietly(drive_changes={"wings": wings})


class TestRobotDescriptionMarkers(_TemporaryFolderTestCase):
    """This class contains methods for testing the wing root markers and CgP1."""

    robot: robot_description.RobotDescription

    def setUp(self) -> None:
        """Make the temporary folder and load the fixture robot with everything."""
        super().setUp()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            self.robot = self.load(with_rotor=True, with_wings=True)

    def test_wing_root_bodies(self) -> None:
        """Test that the wing's root body is the overlay's, and its root frame is a site
        named after the drive and the wing."""
        drive = self.robot.drives[0]
        self.assertEqual(drive.wing_root_bodies, {"wing": "wing"})
        self.assertEqual(drive.wing_root_sites, {"wing": "ptera_flap_wing_root"})

    @staticmethod
    def _wing_block(**root: Any) -> list[dict[str, Any]]:
        """Returns the fixture's wing block with the given root frame entries."""
        return [
            {
                "joint": "wing",
                "root_body": "wing",
                **root,
                "leading_edge": {"body": "wing_leading_edge", "mass_source": "cad"},
                "membrane": {"body": "wing_membrane", "mass_source": "cad"},
            }
        ]

    def _reload(self, **root: Any) -> robot_description.RobotDescription:
        """Reloads the fixture robot with the wing block's root frame entries."""
        shutil.rmtree(self.folder, ignore_errors=True)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            return self.load(
                with_rotor=True,
                with_wings=True,
                drive_changes={"wings": self._wing_block(**root)},
            )

    def test_root_frame_is_placed_by_its_offset_and_angles(self) -> None:
        """Test that the root frame's site sits at its offset from the root body's
        origin (in the root body's axes), with its axes turned by its angles, checked at
        the reference pose against elemental rotations."""
        offset_m = [0.01, 0.002, -0.003]
        angles_deg = [5.0, -3.0, 170.0]
        robot = self._reload(root_offset_m=offset_m, root_angles_izyx_deg=angles_deg)
        model = robot.model
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        body_id = model.body("wing").id
        site_id = model.site(robot.drives[0].wing_root_sites["wing"]).id
        R_pas_body_to_world = data.xmat[body_id].reshape(3, 3)

        # The origin: the body's origin plus the offset turned into world axes.
        np.testing.assert_allclose(
            data.site_xpos[site_id],
            data.xpos[body_id] + R_pas_body_to_world @ np.array(offset_m),
            atol=1e-15,
        )
        # The axes: the body's turned by the angles (columns in world axes).
        np.testing.assert_allclose(
            data.site_xmat[site_id].reshape(3, 3),
            R_pas_body_to_world @ _active_izyx(angles_deg),
            atol=1e-14,
        )

    @staticmethod
    def _fixture_tensor_world(
        data: mujoco.MjData, body_id: int, full_inertia: list[float]
    ) -> np.ndarray:
        """Returns a fixture part's inertia tensor in world axes, built from the
        fullinertia its MJCF gives (Ixx, Iyy, Izz, Ixy, Ixz, Iyz, in its body's axes)
        and its body's axes, independently of MuJoCo's principal axes."""
        ixx, iyy, izz, ixy, ixz, iyz = full_inertia
        tensor_body = np.array(
            [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float
        )
        R_pas_body_to_world = data.xmat[body_id].reshape(3, 3)
        return np.asarray(
            R_pas_body_to_world @ tensor_body @ R_pas_body_to_world.T, dtype=float
        )

    def test_root_frame_is_derived_from_the_parts(self) -> None:
        """Test that, without root angles, the root frame's y axis is the leading edge's
        least inertia axis pointed outboard, its x axis lies in the membrane's plane
        (perpendicular to the membrane's greatest inertia axis) pointed aft, and the
        axes are a right handed orthonormal set.

        The parts' tensors come from the fixture's MJCF (cad_shape scales them, which
        keeps their axes). The root frame is checked on the wing's hinge body (whose
        axes are the world's at the reference pose) and on its leading edge body (which
        the fixture turns), so the frame must be turned into its root body's axes.
        """
        for root_body in ("wing", "wing_leading_edge"):
            with self.subTest(root_body=root_body):
                self._check_derived_root_frame(root_body)

    def _check_derived_root_frame(self, root_body: str) -> None:
        """Checks the derived root frame on a root body (see the test above)."""
        blocks = self._wing_block()
        blocks[0]["root_body"] = root_body
        blocks[0]["leading_edge"]["mass_source"] = "cad_shape"
        blocks[0]["membrane"]["mass_source"] = "cad_shape"
        shutil.rmtree(self.folder, ignore_errors=True)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            robot = self.load(
                with_rotor=True, with_wings=True, drive_changes={"wings": blocks}
            )
        model = robot.model
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        site_id = model.site(robot.drives[0].wing_root_sites["wing"]).id
        R_pas_root_to_world = data.site_xmat[site_id].reshape(3, 3)
        xAxis_world = R_pas_root_to_world[:, 0]
        yAxis_world = R_pas_root_to_world[:, 1]

        # The leading edge's least inertia axis, and the membrane's greatest.
        _, leading_edge_axes = np.linalg.eigh(
            self._fixture_tensor_world(
                data,
                model.body("wing_leading_edge").id,
                [2e-4, 3e-6, 2e-4, 1e-7, 0.0, 2e-8],
            )
        )
        _, membrane_axes = np.linalg.eigh(
            self._fixture_tensor_world(
                data,
                model.body("wing_membrane").id,
                [1e-4, 8e-5, 1.6e-4, 5e-6, 1e-7, 2e-7],
            )
        )
        self.assertAlmostEqual(
            abs(float(yAxis_world @ leading_edge_axes[:, 0])), 1.0, places=12
        )
        self.assertAlmostEqual(float(xAxis_world @ membrane_axes[:, 2]), 0.0, places=12)
        # Outboard (the fixture's wing is on the left, its leading edge swept 15 deg,
        # which turns x with it) and aft.
        self.assertGreater(float(yAxis_world @ [0.0, -1.0, 0.0]), 0.95)
        self.assertGreater(float(xAxis_world @ [-1.0, 0.0, 0.0]), 0.95)
        # A right handed orthonormal set.
        np.testing.assert_allclose(
            R_pas_root_to_world.T @ R_pas_root_to_world, np.eye(3), atol=1e-14
        )
        self.assertAlmostEqual(
            float(np.linalg.det(R_pas_root_to_world)), 1.0, places=14
        )

    def test_root_frame_from_a_part_without_a_clear_axis_raises(self) -> None:
        """Test that deriving the root frame from a leading edge with no clear least
        inertia axis (the wing's hinge body, whose inertia is the same about every axis)
        raises a ValueError, rather than giving a frame turned by round off."""
        wings = [
            {
                "joint": "wing",
                "root_body": "wing",
                "leading_edge": {"body": "wing", "mass_source": "cad"},
                "membrane": {"body": "wing_membrane", "mass_source": "cad"},
            }
        ]
        shutil.rmtree(self.folder, ignore_errors=True)
        with self.assertRaisesRegex(ValueError, "no clear least inertia axis"):
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                self.load(
                    with_rotor=True, with_wings=True, drive_changes={"wings": wings}
                )

    def _cross_check_warnings(self, **root: Any) -> list[str]:
        """Reloads the fixture robot with the wing block's root frame entries and
        returns the root frame cross check's warnings."""
        shutil.rmtree(self.folder, ignore_errors=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.load(
                with_rotor=True,
                with_wings=True,
                drive_changes={"wings": self._wing_block(**root)},
            )
        return [
            str(warning.message)
            for warning in caught
            if "derived from its parts" in str(warning.message)
        ]

    def test_given_root_angles_are_cross_checked_against_the_parts(self) -> None:
        """Test that given root angles equal to the derived axes don't warn, that the
        same angles turned 0.5 deg (inside the 1 deg tolerance) don't warn, and that
        turned 2 deg about each axis they warn, with the given axes still used.

        It runs on the wing's hinge body (whose axes are the world's at the reference
        pose) and on its leading edge body (which the fixture turns), so the given axes
        must be turned into world axes before they are compared.
        """
        for root_body in ("wing", "wing_leading_edge"):
            with self.subTest(root_body=root_body):
                self._check_cross_check(root_body)

    def _check_cross_check(self, root_body: str) -> None:
        """Checks the root frame cross check on a root body (see the test above)."""
        # The derived axes, as angles relative to the root body's axes: the site's
        # orientation has the root frame's axes as columns in the body's axes, the
        # passive rotation from the root frame's axes to the body's.
        robot = self._reload(root_body=root_body)
        model = robot.model
        site_id = model.site(robot.drives[0].wing_root_sites["wing"]).id
        R_pas_root_to_body = np.zeros(9)
        mujoco.mju_quat2Mat(R_pas_root_to_body, model.site_quat[site_id])
        derived_deg = _transformations.R_to_angles_izyx(
            R_pas_root_to_body.reshape(3, 3).T
        )

        self.assertEqual(
            self._cross_check_warnings(
                root_body=root_body, root_angles_izyx_deg=list(derived_deg)
            ),
            [],
        )
        for axis in range(3):
            for turn_deg, warns in ((0.5, False), (2.0, True)):
                with self.subTest(axis=axis, turn_deg=turn_deg):
                    turned_deg = np.array(derived_deg, dtype=float)
                    turned_deg[axis] += turn_deg
                    found = self._cross_check_warnings(
                        root_body=root_body, root_angles_izyx_deg=list(turned_deg)
                    )
                    self.assertEqual(len(found), 1 if warns else 0)

        # The given axes are used, not the derived ones.
        turned_deg = np.array(derived_deg, dtype=float)
        turned_deg[0] += 2.0
        robot = self._reload(root_body=root_body, root_angles_izyx_deg=list(turned_deg))
        mujoco.mju_quat2Mat(R_pas_root_to_body, robot.model.site_quat[site_id])
        np.testing.assert_allclose(
            R_pas_root_to_body.reshape(3, 3), _active_izyx(list(turned_deg)), atol=1e-14
        )

    def test_given_root_angles_load_without_parts_with_clear_axes(self) -> None:
        """Test that given root angles load with a leading edge that has no clear least
        inertia axis (so the cross check is skipped), where deriving would raise."""
        wings = [
            {
                "joint": "wing",
                "root_body": "wing",
                "root_angles_izyx_deg": [0.0, 0.0, 180.0],
                "leading_edge": {"body": "wing", "mass_source": "cad"},
                "membrane": {"body": "wing_membrane", "mass_source": "cad"},
            }
        ]
        shutil.rmtree(self.folder, ignore_errors=True)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            robot = self.load(
                with_rotor=True, with_wings=True, drive_changes={"wings": wings}
            )
        self.assertIn("wing", robot.drives[0].wing_root_sites)

    def test_turned_root_frame_raises(self) -> None:
        """Test that a root frame whose x axis isn't aft or whose y axis isn't outboard
        (the wing body's own axes, or turned 90 deg too far) raises a ValueError."""
        for angles_deg in ([0.0, 0.0, 0.0], [0.0, 0.0, 90.0], [90.0, 0.0, 180.0]):
            with self.subTest(angles_deg=angles_deg):
                with self.assertRaisesRegex(ValueError, "root frame"):
                    self._reload(root_angles_izyx_deg=angles_deg)

    def test_bad_root_entries_raise(self) -> None:
        """Test that a root offset or angles that aren't 3 finite numbers raise a
        ValueError."""
        for key in ("root_offset_m", "root_angles_izyx_deg"):
            for value in ([0.0, 0.0], [0.0, 0.0, float("nan")], "zero"):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        self._reload(**{key: value})

    def test_level_crank_angle_levels_the_wings(self) -> None:
        """Test that the level gearbox crank joint angle gives a flap angle of zero."""
        drive = self.robot.drives[0]
        self.assertAlmostEqual(
            drive.joints.flap_angle_rad(drive.level_gearbox_crank_joint_angle_rad),
            0.0,
            places=12,
        )

    def test_level_crank_angle_is_on_the_upstroke(self) -> None:
        """Test that of the two gearbox crank joint angles that level the wings in a
        turn, the one chosen is on the upstroke: the flap angle rises as the linkage
        crank angle rises there (by a finite difference, independent of the Jacobian),
        and it matches CrankLinkage's own upstroke inverse kinematics."""
        drive = self.robot.drives[0]
        joints = drive.joints
        level_rad = drive.level_gearbox_crank_joint_angle_rad
        linkage_rad = joints.linkage_crank_angle_rad(level_rad)

        # The flap angle rises with the linkage crank angle (a central difference).
        step_rad = 1e-6
        rise = joints.linkage.wing_angle(
            linkage_rad + step_rad
        ) - joints.linkage.wing_angle(linkage_rad - step_rad)
        self.assertGreater(float(rise), 0.0)

        # The same linkage crank angle as CrankLinkage's upstroke solution at a flap
        # angle of zero (both wrapped to one turn).
        expected_rad = float(joints.linkage.crank_angles(0.0, upstroke=True))
        difference_rad = np.angle(np.exp(1j * (linkage_rad - expected_rad)))
        self.assertAlmostEqual(float(difference_rad), 0.0, places=9)

        # Two level crossings per turn, so the choice isn't trivial.
        samples_rad = np.linspace(-np.pi, np.pi, 3601)
        flaps_rad = np.array([joints.flap_angle_rad(q) for q in samples_rad])
        self.assertEqual(int(np.sum(flaps_rad[:-1] * flaps_rad[1:] < 0.0)), 2)

    def test_level_crank_angle_needs_exactly_one_upstroke_crossing(self) -> None:
        """Test that a drive whose wings are never level, or level more than once on the
        upstroke, raises a ValueError, using stand in drives whose flap angle is a given
        function of the joint angle (the linkage crank angle is the joint angle, and the
        Jacobian is the function's derivative)."""

        class _StandInLinkage:
            def __init__(self, derivative: Any) -> None:
                self.derivative = derivative

            def wing_angle_jacobian(self, crank_angle: float) -> float:
                return float(self.derivative(crank_angle))

        class _StandInJoints:
            def __init__(self, flap: Any, derivative: Any) -> None:
                self.flap = flap
                self.linkage = _StandInLinkage(derivative)

            def flap_angle_rad(self, joint_angle: float) -> float:
                return float(self.flap(joint_angle))

            def linkage_crank_angle_rad(self, joint_angle: float) -> float:
                return joint_angle

        cases = [
            # Never level.
            (lambda q: np.sin(q) + 2.0, np.cos, "0 times"),
            # Level twice going up and twice going down (two flaps per turn), shifted so
            # no zero falls on the sampled turn's ends.
            (
                lambda q: np.sin(2.0 * q + 0.3),
                lambda q: 2.0 * np.cos(2.0 * q + 0.3),
                "2 times",
            ),
        ]
        for flap, derivative, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    robot_description._level_joint_angle_rad(
                        _StandInJoints(flap, derivative)  # type: ignore[arg-type]
                    )

    def test_cgP1_is_the_center_of_mass_with_the_wings_level(self) -> None:
        """Test that CgP1 is the robot's center of mass with the wings level, computed
        here from MuJoCo's own subtree center of mass."""
        model = self.robot.model
        drive = self.robot.drives[0]
        data = mujoco.MjData(model)
        data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
            drive.level_gearbox_crank_joint_angle_rad
        )
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        np.testing.assert_allclose(
            self.robot.cgP1_world_worldOrigin, data.subtree_com[0], atol=1e-15
        )


def _active_izyx(angles_deg: list[float]) -> np.ndarray:
    """Returns the sensor's axes in its part's axes (as columns) for angles describing
    the orientation of the sensor's axes relative to the part's axes using an intrinsic
    zy'x" sequence: the part's axes turned about z, then the new y, then the newest x.

    Built from elemental rotations, independently of _transformations.
    """
    angleX, angleY, angleZ = np.deg2rad(angles_deg)
    cx, sx, cy, sy, cz, sz = (
        np.cos(angleX),
        np.sin(angleX),
        np.cos(angleY),
        np.sin(angleY),
        np.cos(angleZ),
        np.sin(angleZ),
    )
    turn_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    turn_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    turn_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return np.asarray(turn_z @ turn_y @ turn_x, dtype=float)


class TestRobotDescriptionSensors(_TemporaryFolderTestCase):
    """This class contains methods for testing the sensors' placements and readings."""

    robot: robot_description.RobotDescription
    report: list[str]

    def setUp(self) -> None:
        """Make the temporary folder and load the fixture robot with its sensors."""
        super().setUp()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.robot = self.load(
                with_rotor=True, with_wings=True, sensors=fixtures.SENSORS
            )
        self.report = [str(warning.message) for warning in caught]

    def _held_data(
        self,
        gravity_world: list[float],
        velocity_world: list[float],
        omegaRad_base: list[float],
    ) -> mujoco.MjData:
        """Returns a MjData whose sensors are computed with the robot in a tilted pose,
        moving rigidly (the base's linear velocity of its origin in world axes and
        angular velocity in its own axes, the mechanism still) with zero acceleration,
        as if held.

        mj_inverse computes the sensors from the given accelerations.
        """
        model = self.robot.model
        model.opt.gravity[:] = gravity_world
        data = mujoco.MjData(model)
        drive = self.robot.drives[0]
        data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(0.7)
        quat_wxyz = np.array([0.9, 0.1, 0.3, -0.2])
        data.qpos[3:7] = quat_wxyz / np.linalg.norm(quat_wxyz)
        data.qvel[0:3] = velocity_world
        data.qvel[3:6] = omegaRad_base
        data.qacc[:] = 0.0
        mujoco.mj_inverse(model, data)
        return data

    def _sensor(self, name: str) -> robot_description.RobotSensor:
        """Returns the robot's sensor with this name."""
        return next(sensor for sensor in self.robot.sensors if sensor.name == name)

    def test_sites_are_at_the_placements(self) -> None:
        """Test that each sensor's site is at its offset from its part's origin (in the
        part's axes) and turned by its angles (intrinsic zy'x") from its part's axes, in
        a pose with the wing turned."""
        model = self.robot.model
        data = self._held_data([0.0, 0.0, 0.0], [0.0] * 3, [0.0] * 3)
        for entry in fixtures.SENSORS:
            body = model.body(entry["body"]).id
            site = model.site(entry["name"]).id
            body_xmat = data.xmat[body].reshape(3, 3)
            np.testing.assert_allclose(
                data.site_xpos[site],
                data.xpos[body] + body_xmat @ np.array(entry["offset_m"]),
                atol=1e-15,
            )
            np.testing.assert_allclose(
                data.site_xmat[site].reshape(3, 3),
                body_xmat @ _active_izyx(entry["angles_izyx_deg"]),
                atol=1e-14,
            )

    def test_zero_placement_is_the_parts_frame(self) -> None:
        """Test that a sensor with zero offset and angles has its part's origin and
        axes."""
        model = self.robot.model
        data = self._held_data([0.0, 0.0, 0.0], [0.0] * 3, [0.0] * 3)
        body = model.body("airframe").id
        site = model.site("imu").id
        np.testing.assert_allclose(data.site_xpos[site], data.xpos[body], atol=1e-15)
        np.testing.assert_allclose(data.site_xmat[site], data.xmat[body], atol=1e-15)

    def test_each_type_gets_its_readings(self) -> None:
        """Test that an IMU reads a gyro, an accelerometer, and a framequat, and a GPS a
        framepos and a framelinvel, with the sizes MuJoCo gives them, under the sensors'
        names."""
        data = self._held_data([0.0, 0.0, 0.0], [0.0] * 3, [0.0] * 3)
        sizes = {
            "gyro": 3,
            "accelerometer": 3,
            "framequat": 4,
            "framepos": 3,
            "framelinvel": 3,
        }
        for sensor in self.robot.sensors:
            readings = sensor.readings(data)
            expected = (
                ["gyro", "accelerometer", "framequat"]
                if sensor.type == "imu"
                else ["framepos", "framelinvel"]
            )
            self.assertEqual(list(readings), expected)
            for reading, value in readings.items():
                self.assertEqual(value.shape, (sizes[reading],))
                self.assertEqual(
                    sensor.sensor_names[reading], f"{sensor.name}_{reading}"
                )

    def test_imu_at_rest_reads_gravity_up(self) -> None:
        """Test that a held IMU's accelerometer reads the gravity's opposite (the
        support's push) in its own axes, its gyro reads zero, and its framequat is its
        site's orientation."""
        gravity_world = np.array([0.0, 0.0, 9.80665])
        data = self._held_data(list(gravity_world), [0.0] * 3, [0.0] * 3)
        for name in ("wing_imu", "imu"):
            site_xmat = data.site_xmat[self.robot.model.site(name).id].reshape(3, 3)
            readings = self._sensor(name).readings(data)
            np.testing.assert_allclose(
                readings["accelerometer"], site_xmat.T @ -gravity_world, atol=1e-12
            )
            np.testing.assert_allclose(readings["gyro"], np.zeros(3), atol=1e-15)
            quat_wxyz = np.zeros(4)
            mujoco.mju_mat2Quat(quat_wxyz, site_xmat.ravel())
            np.testing.assert_allclose(
                np.abs(readings["framequat"] @ quat_wxyz), 1.0, atol=1e-12
            )

    def test_imu_spinning_reads_rate_and_centripetal_acceleration(self) -> None:
        """Test that an IMU on a robot spinning steadily (no gravity) reads the angular
        velocity in its own axes and the centripetal acceleration omega x (omega x r) at
        its lever arm r from the base's origin, in its own axes."""
        model = self.robot.model
        omegaRad_base = np.array([0.4, -0.7, 1.1])
        data = self._held_data([0.0, 0.0, 0.0], [1.0, 2.0, 3.0], list(omegaRad_base))
        base = model.body("airframe").id
        omegaRad_world = data.xmat[base].reshape(3, 3) @ omegaRad_base
        for name in ("wing_imu", "imu"):
            site = model.site(name).id
            site_xmat = data.site_xmat[site].reshape(3, 3)
            lever_world = data.site_xpos[site] - data.xpos[base]
            readings = self._sensor(name).readings(data)
            np.testing.assert_allclose(
                readings["gyro"], site_xmat.T @ omegaRad_world, atol=1e-14
            )
            np.testing.assert_allclose(
                readings["accelerometer"],
                site_xmat.T
                @ np.cross(omegaRad_world, np.cross(omegaRad_world, lever_world)),
                atol=1e-14,
            )
        # The wing IMU is off the base's origin, so the check isn't vacuous there.
        self.assertGreater(
            np.linalg.norm(self._sensor("wing_imu").readings(data)["accelerometer"]),
            0.05,
        )

    def test_gps_reads_position_and_velocity_in_world_axes(self) -> None:
        """Test that a GPS reads its site's position and its velocity v + omega x r in
        world axes."""
        model = self.robot.model
        velocity_world = np.array([1.0, 2.0, 3.0])
        omegaRad_base = np.array([0.4, -0.7, 1.1])
        data = self._held_data(
            [0.0, 0.0, 9.80665], list(velocity_world), list(omegaRad_base)
        )
        base = model.body("airframe").id
        site = model.site("gps").id
        omegaRad_world = data.xmat[base].reshape(3, 3) @ omegaRad_base
        readings = self._sensor("gps").readings(data)
        np.testing.assert_allclose(
            readings["framepos"], data.site_xpos[site], atol=1e-15
        )
        np.testing.assert_allclose(
            readings["framelinvel"],
            velocity_world
            + np.cross(omegaRad_world, data.site_xpos[site] - data.xpos[base]),
            atol=1e-14,
        )

    def test_places_from_cgP1_and_the_report(self) -> None:
        """Test that each sensor's place from CgP1 is its site's position with the wings
        level minus CgP1, and that the load warns with one line per sensor."""
        model = self.robot.model
        drive = self.robot.drives[0]
        data = mujoco.MjData(model)
        data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
            drive.level_gearbox_crank_joint_angle_rad
        )
        mujoco.mj_kinematics(model, data)
        for sensor in self.robot.sensors:
            np.testing.assert_allclose(
                sensor.sensorOrigin_world_cgP1,
                data.site_xpos[model.site(sensor.name).id]
                - self.robot.cgP1_world_worldOrigin,
                atol=1e-15,
            )
        self.assertEqual(len(self.robot.sensor_report), 3)
        self.assertIn('imu "wing_imu" (1000 Hz) on wing', self.robot.sensor_report[0])
        self.assertTrue(
            any(
                message.startswith("The robot model's sensors")
                for message in self.report
            )
        )

    def test_properties(self) -> None:
        """Test the sensors' properties, and the model's zeroed gravity."""
        self.assertEqual(self.robot.sensors_path, self.folder / "sensors.json")
        wing_imu = self._sensor("wing_imu")
        self.assertEqual(wing_imu.body, "wing")
        self.assertEqual(wing_imu.sample_rate_hz, 1000.0)
        np.testing.assert_array_equal(
            wing_imu.sensorOrigin_part_partOrigin, [0.01, -0.05, 0.002]
        )
        np.testing.assert_array_equal(
            wing_imu.angles_part_to_sensor_izyx, [30.0, -20.0, 45.0]
        )
        np.testing.assert_array_equal(self.load().model.opt.gravity, np.zeros(3))

    def test_no_sensors_file(self) -> None:
        """Test that a robot without a sensors file has no sensors."""
        robot = self.load()
        self.assertIsNone(robot.sensors_path)
        self.assertEqual(robot.sensors, ())
        self.assertEqual(robot.model.nsensor, 0)

    def test_bad_sensors_raise(self) -> None:
        """Test that each kind of bad sensor entry raises a ValueError naming it."""
        good = fixtures.SENSORS[0]
        cases = [
            ({**good, "body": "no_such_body"}, "no body named"),
            ({**good, "type": "lidar"}, '"type" must be one of'),
            ({**good, "offset_m": [0.0, 0.0]}, '"offset_m" must be a list'),
            ({**good, "angles_izyx_deg": [0.0, "1", 0.0]}, '"angles_izyx_deg"'),
            ({**good, "sample_rate_hz": 0}, '"sample_rate_hz" must be a positive'),
            ({**good, "sample_rate_hz": True}, '"sample_rate_hz" must be a positive'),
            ({**good, "name": ""}, '"name" is empty'),
            (
                {key: value for key, value in good.items() if key != "offset_m"},
                "offset_m",
            ),
        ]
        for entry, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.load(sensors=[entry])
        with self.assertRaisesRegex(ValueError, "two sensors named"):
            self.load(sensors=[good, good])

    def test_missing_sensors_file_raises(self) -> None:
        """Test that an overlay pointing to a missing sensors file raises."""
        with self.assertRaisesRegex(ValueError, "sensors file .* doesn't exist"):
            self.load(overlay_changes={"sensors_path": "missing.json"})


class TestRobotDescriptionDatum(_TemporaryFolderTestCase):
    """This class contains methods for testing the robot's datum, the move that makes it
    the world origin, its mesh check, and the places reported from it."""

    # A datum on the datum part, which the CAD turns 90 degrees about z in the
    # airframe's frame: the angles turn it back, so the datum's axes are the airframe's
    # (FRD), and the offset moves its origin off the part's.
    DATUM: dict[str, Any] = {
        "body": "datum_part",
        "offset_m": [0.002, -0.001, 0.003],
        "angles_izyx_deg": [0.0, 0.0, -90.0],
    }
    DATUM_PART_EULER_DEG = [0.0, 0.0, 90.0]

    # A CAD tool's placement of the whole assembly: moved and turned in its world.
    CAD_PLACEMENT = ([0.5, -0.2, 0.1], [20.0, -35.0, 60.0])

    def load_with_datum(self, **kwargs: Any) -> robot_description.RobotDescription:
        """Loads the fixture robot with the datum part, DATUM, its wings, and its
        sensors, recording the reports' warnings."""
        options: dict[str, Any] = {
            "with_wings": True,
            "sensors": fixtures.SENSORS,
            "with_datum_part": True,
            "datum_part_euler_deg": self.DATUM_PART_EULER_DEG,
            "overlay_changes": {"datum": self.DATUM},
        }
        options.update(kwargs)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            return self.load(**options)

    def reload_with_datum(self, **kwargs: Any) -> robot_description.RobotDescription:
        """Loads as load_with_datum does, in a fresh folder."""
        shutil.rmtree(self.folder)
        self.folder.mkdir()
        return self.load_with_datum(**kwargs)

    @staticmethod
    def _reference_data(
        robot: robot_description.RobotDescription,
    ) -> mujoco.MjData:
        """Returns the robot's MjData at the reference pose, with its kinematics run."""
        data = mujoco.MjData(robot.model)
        mujoco.mj_kinematics(robot.model, data)
        return data

    def test_without_a_datum_block_it_is_the_base_body(self) -> None:
        """Test that without a datum block, the datum is the base body's origin and
        axes, the robot stays where the CAD puts it, and CgP1 from the datum is CgP1
        from the base body's origin."""
        robot = self.load()
        self.assertEqual(robot.datum_body, "airframe")
        np.testing.assert_array_equal(robot.datumOrigin_part_partOrigin, np.zeros(3))
        np.testing.assert_array_equal(robot.angles_part_to_datum_izyx, np.zeros(3))
        # The fixture's airframe sits at the world origin with the world's axes.
        data = self._reference_data(robot)
        np.testing.assert_array_equal(data.xpos[robot.model.body("airframe").id], 0.0)
        np.testing.assert_allclose(
            robot.cgP1_datum_datum, robot.cgP1_world_worldOrigin, atol=1e-15
        )

    def test_the_datum_is_the_world_origin(self) -> None:
        """Test that with a datum block, the ptera_datum site is at the world origin
        with the world's axes at the reference pose, so CgP1 from the datum is CgP1 in
        world axes."""
        robot = self.load_with_datum()
        data = self._reference_data(robot)
        site = robot.model.site("ptera_datum").id
        np.testing.assert_allclose(data.site_xpos[site], np.zeros(3), atol=1e-15)
        np.testing.assert_allclose(
            data.site_xmat[site].reshape(3, 3), np.eye(3), atol=1e-15
        )
        np.testing.assert_allclose(
            robot.cgP1_datum_datum, robot.cgP1_world_worldOrigin, atol=1e-15
        )

    def test_the_move_is_rigid_and_puts_the_datum_where_placed(self) -> None:
        """Test that the move only shifts the robot by the datum's place: every body's
        and every geom's position at the reference pose is its position without a datum
        block minus the datum's origin there (the datum's axes are the airframe's), and
        that origin is the datum part's position plus its turn applied to the offset.

        The base body itself is left out: its own frame becomes the datum's (see the
        next test), while its geom, which is its shape, is in.
        """
        unmoved = self.load_with_datum(overlay_changes={})
        moved = self.reload_with_datum()
        unmoved_data = self._reference_data(unmoved)
        moved_data = self._reference_data(moved)
        # The datum's origin in the unmoved model: the part's position, plus the offset
        # turned by the part's orientation (90 degrees about z).
        part_axes = _active_izyx([0.0, 0.0, 90.0])
        datum_origin = np.array(fixtures.DATUM_PART_POS) + part_axes @ np.array(
            self.DATUM["offset_m"]
        )
        base_id = unmoved.model.body(unmoved.base_body).id
        for body_id in range(1, unmoved.model.nbody):
            if body_id == base_id:
                continue
            with self.subTest(body=unmoved.model.body(body_id).name):
                np.testing.assert_allclose(
                    moved_data.xpos[body_id],
                    unmoved_data.xpos[body_id] - datum_origin,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    moved_data.xmat[body_id], unmoved_data.xmat[body_id], atol=1e-12
                )
        np.testing.assert_allclose(
            moved_data.geom_xpos, unmoved_data.geom_xpos - datum_origin, atol=1e-12
        )
        np.testing.assert_allclose(
            moved_data.geom_xmat, unmoved_data.geom_xmat, atol=1e-12
        )

    def test_move_with_a_datum_turned_against_its_base_body(self) -> None:
        """Test the move on its own, with the datum's axes turned against the base
        body's (and the base body placed with euler angles, which the move must
        override): the datum ends at the world origin with the world's axes, the base
        body's own frame becomes the datum's, and everything keeps its place relative to
        the datum: the part, the base body's geom, and the base body's center of mass
        and inertia tensor (given as diaginertia with its own orientation, which the
        move must rewrite)."""
        spec = mujoco.MjSpec.from_string(
            '<mujoco><worldbody><body name="base" pos="0.3 -0.1 0.2" '
            'euler="30 -20 50"><freejoint/>'
            '<inertial pos="0.01 -0.02 0.03" quat="0.9 0.1 0.3 0.2" mass="1" '
            'diaginertia="1 2 2.5"/>'
            '<geom name="base_box" type="box" size="0.03 0.02 0.01" '
            'pos="0.02 0.01 -0.005" euler="5 10 15" mass="0"/>'
            '<body name="part" pos="0.05 0.02 -0.01" euler="-40 15 70">'
            '<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>'
            '<site name="ptera_datum" pos="0.004 -0.002 0.001" '
            'euler="10 -25 35"/></body></body></worldbody></mujoco>'
        )

        def from_datum(
            data: mujoco.MjData, axes: np.ndarray, point: np.ndarray
        ) -> np.ndarray:
            # A pose in the datum's frame, as a (4, 4) transformation.
            datum_axes = data.site_xmat[0].reshape(3, 3)
            transform = np.eye(4)
            transform[:3, :3] = datum_axes.T @ axes.reshape(3, 3)
            transform[:3, 3] = datum_axes.T @ (point - data.site_xpos[0])
            return transform

        def tensor_in_datum(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
            # The base body's tensor about its center of mass, in the datum's axes.
            principal = data.ximat[1].reshape(3, 3)
            datum_axes = data.site_xmat[0].reshape(3, 3)
            tensor_world = principal @ np.diag(model.body_inertia[1]) @ principal.T
            return np.asarray(datum_axes.T @ tensor_world @ datum_axes)

        before_model = spec.compile()
        before_data = mujoco.MjData(before_model)
        mujoco.mj_kinematics(before_model, before_data)
        robot_description._move_world_to_datum(spec, "base", "part")
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)

        # The datum, and the base body's own frame, at the world origin with the world's
        # axes.
        np.testing.assert_allclose(data.site_xpos[0], np.zeros(3), atol=1e-14)
        np.testing.assert_allclose(
            data.site_xmat[0].reshape(3, 3), np.eye(3), atol=1e-14
        )
        np.testing.assert_allclose(data.xpos[1], np.zeros(3), atol=1e-14)
        np.testing.assert_allclose(data.xmat[1].reshape(3, 3), np.eye(3), atol=1e-14)

        # Everything else where it was relative to the datum.
        for name, axes, point in (
            ("part", "xmat", "xpos"),
            ("base's geom", "geom_xmat", "geom_xpos"),
        ):
            index = 2 if name == "part" else 0
            with self.subTest(name=name):
                np.testing.assert_allclose(
                    from_datum(
                        data, getattr(data, axes)[index], getattr(data, point)[index]
                    ),
                    from_datum(
                        before_data,
                        getattr(before_data, axes)[index],
                        getattr(before_data, point)[index],
                    ),
                    atol=1e-14,
                )
        np.testing.assert_allclose(
            from_datum(data, np.eye(3), data.xipos[1])[:3, 3],
            from_datum(before_data, np.eye(3), before_data.xipos[1])[:3, 3],
            atol=1e-14,
        )
        np.testing.assert_allclose(
            tensor_in_datum(model, data),
            tensor_in_datum(before_model, before_data),
            atol=1e-14,
        )
        self.assertEqual(model.body_mass[1], before_model.body_mass[1])

    def test_move_refuses_a_body_equality_on_the_base_body(self) -> None:
        """Test that the move raises a ValueError for an equality constraint (a connect
        or a weld) given on the base body, whose anchor is in the base body's frame and
        so wouldn't follow the re-frame, and accepts one given between sites or between
        two other bodies."""

        def spec_with(equality: str) -> mujoco.MjSpec:
            # A base body with the datum's part and a second part, both welded to it,
            # each with a site, and the given equality.
            return mujoco.MjSpec.from_string(
                '<mujoco><worldbody><body name="base" pos="0.3 -0.1 0.2" '
                'euler="30 -20 50"><freejoint/>'
                '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
                '<site name="base_site" pos="0.01 0 0"/>'
                '<body name="part" pos="0.05 0.02 -0.01" euler="-40 15 70">'
                '<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>'
                '<site name="ptera_datum" pos="0.004 -0.002 0.001"/></body>'
                '<body name="other" pos="-0.05 0 0">'
                '<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>'
                '<site name="other_site" pos="0 0.01 0"/></body>'
                "</body></worldbody>"
                f"<equality>{equality}</equality></mujoco>"
            )

        for equality in (
            '<connect name="on_base" body1="base" body2="other" anchor="0 0 0"/>',
            '<connect name="on_base" body1="other" body2="base" anchor="0 0 0"/>',
            '<weld name="on_base" body1="base" body2="other"/>',
        ):
            with self.subTest(equality=equality):
                with self.assertRaisesRegex(
                    ValueError, '"on_base" is on the base body'
                ):
                    robot_description._move_world_to_datum(
                        spec_with(equality), "base", "part"
                    )

        for equality in (
            '<connect name="sites" site1="base_site" site2="other_site"/>',
            '<weld name="bodies" body1="part" body2="other"/>',
        ):
            with self.subTest(equality=equality):
                spec = spec_with(equality)
                robot_description._move_world_to_datum(spec, "base", "part")
                spec.compile()

    def test_independent_of_the_cad_placement(self) -> None:
        """Test that with a datum block, moving and turning the whole assembly in the
        CAD's world changes nothing the loader gives: CgP1, the sensors' places, and
        every body's pose at the reference pose."""
        plain = self.load_with_datum()
        placed = self.reload_with_datum(cad_placement=self.CAD_PLACEMENT)
        np.testing.assert_allclose(
            placed.cgP1_world_worldOrigin, plain.cgP1_world_worldOrigin, atol=1e-12
        )
        for plain_sensor, placed_sensor in zip(plain.sensors, placed.sensors):
            np.testing.assert_allclose(
                placed_sensor.sensorOrigin_datum_datum,
                plain_sensor.sensorOrigin_datum_datum,
                atol=1e-12,
            )
        plain_data = self._reference_data(plain)
        placed_data = self._reference_data(placed)
        np.testing.assert_allclose(placed_data.xpos, plain_data.xpos, atol=1e-12)
        np.testing.assert_allclose(placed_data.xmat, plain_data.xmat, atol=1e-12)

    def test_a_placed_cad_without_a_datum_raises(self) -> None:
        """Test that a CAD assembly turned in its world, loaded without a datum block,
        raises a ValueError: the linkage's directions are read in world axes, which
        aren't FRD there.

        This is what the datum's move prevents.
        """
        with self.assertRaises(ValueError):
            self.load_with_datum(overlay_changes={}, cad_placement=self.CAD_PLACEMENT)

    def test_sensors_from_the_datum(self) -> None:
        """Test that each sensor's place from the datum is its place from CgP1 plus
        CgP1's place from the datum (the datum's axes are the world's)."""
        robot = self.load_with_datum()
        for sensor in robot.sensors:
            with self.subTest(sensor=sensor.name):
                np.testing.assert_allclose(
                    sensor.sensorOrigin_datum_datum,
                    robot.cgP1_datum_datum + sensor.sensorOrigin_world_cgP1,
                    atol=1e-15,
                )

    def test_report_is_a_warning_and_a_property(self) -> None:
        """Test that a datum block makes the datum report a warning, with a line for
        CgP1, the wing's leading edge root, and each sensor."""
        with self.assertWarnsRegex(UserWarning, "places from its datum") as context:
            robot = self.load(
                with_wings=True,
                sensors=fixtures.SENSORS,
                with_datum_part=True,
                datum_part_euler_deg=self.DATUM_PART_EULER_DEG,
                overlay_changes={"datum": self.DATUM},
            )
        self.assertIn('on "datum_part"', str(context.warning))
        self.assertEqual(len(robot.datum_report), 2 + len(fixtures.SENSORS))
        self.assertTrue(robot.datum_report[0].startswith("CgP1"))
        self.assertTrue(any("leading edge root" in line for line in robot.datum_report))
        for entry in fixtures.SENSORS:
            self.assertTrue(
                any(f'"{entry["name"]}"' in line for line in robot.datum_report)
            )

    def test_mesh_check_passes_for_the_datum_part(self) -> None:
        """Test that the mesh check passes, and is reported, for a datum part whose
        frame matches its shape, also with the assembly placed in the CAD's world."""
        datum = {
            "body": "datum_part",
            "offset_m": [0.0, 0.0, 0.0],
            "angles_izyx_deg": [0.0, 0.0, 0.0],
            "mesh_extents_m": fixtures.DATUM_PART_EXTENTS,
        }
        for placement in (None, self.CAD_PLACEMENT):
            with self.subTest(placement=placement):
                robot = self.reload_with_datum(
                    datum_part_euler_deg=None,
                    overlay_changes={"datum": datum},
                    cad_placement=placement,
                )
                self.assertIn("checked", robot.datum_report[0])

    def test_mesh_check_catches_a_wrong_frame(self) -> None:
        """Test that the mesh check raises a ValueError for a datum part whose frame
        doesn't match its shape (turned or flipped in the export), for swapped expected
        extents, for expected extents with a wrong lowest coordinate only, for an offset
        datum, and for a datum body with no mesh."""
        datum = {
            "body": "datum_part",
            "offset_m": [0.0, 0.0, 0.0],
            "angles_izyx_deg": [0.0, 0.0, 0.0],
            "mesh_extents_m": fixtures.DATUM_PART_EXTENTS,
        }
        x, y, z = fixtures.DATUM_PART_EXTENTS
        cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
            ("flipped", datum, {"datum_part_mesh_euler_deg": [180.0, 0.0, 0.0]}),
            ("turned", datum, {"datum_part_mesh_euler_deg": [0.0, 0.0, 90.0]}),
            ("half turned", datum, {"datum_part_mesh_euler_deg": [0.0, 0.0, 180.0]}),
            ("swapped", {**datum, "mesh_extents_m": [y, x, z]}, {}),
            (
                "wrong lowest",
                {**datum, "mesh_extents_m": [x, [-y[1], y[1]], z]},
                {},
            ),
            ("offset", {**datum, "offset_m": [0.002, 0.0, 0.0]}, {}),
            ("no mesh", {**datum, "body": "airframe"}, {}),
        ]
        for name, case_datum, fixture_options in cases:
            with self.subTest(case=name):
                with self.assertRaisesRegex(ValueError, "mesh"):
                    self.reload_with_datum(
                        datum_part_euler_deg=None,
                        overlay_changes={"datum": case_datum},
                        **fixture_options,
                    )

    def test_bad_datums_raise(self) -> None:
        """Test that a datum on a body that moves relative to the base body, on a
        missing body, or with a bad placement, tolerance, or mesh extents raises a
        ValueError."""
        cases: list[tuple[dict[str, Any], str]] = [
            ({**self.DATUM, "body": "wing"}, "isn't fixed to the base body"),
            ({**self.DATUM, "body": "no_such_body"}, "no body named"),
            ({**self.DATUM, "offset_m": [0.0, 0.0]}, "offset_m"),
            ({**self.DATUM, "angles_izyx_deg": [0.0, float("nan"), 0.0]}, "angles"),
            ({"offset_m": [0.0] * 3, "angles_izyx_deg": [0.0] * 3}, "body"),
            (
                {
                    **self.DATUM,
                    "mesh_extents_m": fixtures.DATUM_PART_EXTENTS,
                    "mesh_tolerance_m": -1.0,
                },
                "mesh_tolerance_m",
            ),
            (
                {**self.DATUM, "mesh_extents_m": [0.03, 0.02, 0.01]},
                "mesh_extents_m",
            ),
            (
                {**self.DATUM, "mesh_extents_m": [[0.03, -0.012], [0, 1], [0, 1]]},
                "mesh_extents_m",
            ),
            (
                {
                    **self.DATUM,
                    "mesh_extents_m": [[0.0, float("nan")], [0, 1], [0, 1]],
                },
                "mesh_extents_m",
            ),
        ]
        for datum, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.reload_with_datum(overlay_changes={"datum": datum})


class TestRobotSensorNoise(_TemporaryFolderTestCase):
    """This class contains methods for testing the sensors' noise: its parameters from
    the sensors file, and RobotSensorNoise's white noise, constant biases, random walk
    biases, seeding, and save and restore, against their statistics."""

    # The number of samples the statistics use, and their relative tolerance (about six
    # standard errors of a standard deviation estimated from this many samples).
    SAMPLES = 20000
    TOLERANCE = 0.03

    def load_with_noise(
        self, imu_noise: dict[str, Any] | None, gps_noise: dict[str, Any] | None
    ) -> robot_description.RobotDescription:
        """Loads the fixture robot with its sensors, the airframe IMU and the GPS given
        these noise blocks (None for none)."""
        sensors = [dict(entry) for entry in fixtures.SENSORS]
        for entry in sensors:
            if entry["name"] == "imu" and imu_noise is not None:
                entry["noise"] = imu_noise
            if entry["name"] == "gps" and gps_noise is not None:
                entry["noise"] = gps_noise
        shutil.rmtree(self.folder)
        self.folder.mkdir()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            return self.load(sensors=sensors)

    @staticmethod
    def _sensor(
        robot: robot_description.RobotDescription, name: str
    ) -> robot_description.RobotSensor:
        """Returns the robot's sensor with this name."""
        return next(sensor for sensor in robot.sensors if sensor.name == name)

    @staticmethod
    def _imu_truth() -> dict[str, np.ndarray]:
        """Returns a set of true IMU readings."""
        return {
            "gyro": np.array([0.1, -0.2, 0.3]),
            "accelerometer": np.array([0.0, 0.0, -9.80665]),
            "framequat": np.array([1.0, 0.0, 0.0, 0.0]),
        }

    @staticmethod
    def _gps_truth() -> dict[str, np.ndarray]:
        """Returns a set of true GPS readings."""
        return {
            "framepos": np.array([10.0, -5.0, 2.0]),
            "framelinvel": np.array([3.0, 0.5, -0.1]),
        }

    def _samples(
        self,
        noise: robot_description.RobotSensorNoise,
        truth: dict[str, np.ndarray],
        reading: str,
    ) -> np.ndarray:
        """Returns SAMPLES samples of one reading's error (noisy minus true)."""
        return np.array(
            [noise.apply(truth)[reading] - truth[reading] for _ in range(self.SAMPLES)]
        )

    def test_without_a_noise_block_readings_are_unchanged(self) -> None:
        """Test that a sensor without a noise block has no noise parameters and gets
        copies of its true readings."""
        robot = self.load_with_noise(None, None)
        sensor = self._sensor(robot, "imu")
        self.assertIsNone(sensor.noise_parameters)
        noise = robot_description.RobotSensorNoise(sensor, seed=1)
        truth = self._imu_truth()
        noisy = noise.apply(truth)
        for reading, value in truth.items():
            np.testing.assert_array_equal(noisy[reading], value)
            self.assertIsNot(noisy[reading], value)

    def test_imu_white_noise_has_the_density_times_root_rate(self) -> None:
        """Test that an IMU's white noise has zero mean and a standard deviation per
        sample of the density times the square root of the sample rate, on each axis,
        and that its framequat stays noiseless."""
        gyro_density, accelerometer_density = 0.002, 0.0015
        robot = self.load_with_noise(
            {
                "gyro_noise_density_rad_s_per_sqrt_hz": gyro_density,
                "accelerometer_noise_density_m_s2_per_sqrt_hz": accelerometer_density,
            },
            None,
        )
        sensor = self._sensor(robot, "imu")
        root_rate = np.sqrt(sensor.sample_rate_hz)
        truth = self._imu_truth()
        for reading, density in (
            ("gyro", gyro_density),
            ("accelerometer", accelerometer_density),
        ):
            with self.subTest(reading=reading):
                noise = robot_description.RobotSensorNoise(sensor, seed=7)
                errors = self._samples(noise, truth, reading)
                expected = density * root_rate
                np.testing.assert_allclose(
                    errors.std(axis=0), expected, rtol=self.TOLERANCE
                )
                np.testing.assert_allclose(
                    errors.mean(axis=0),
                    0.0,
                    atol=6.0 * expected / np.sqrt(self.SAMPLES),
                )
        noise = robot_description.RobotSensorNoise(sensor, seed=7)
        np.testing.assert_array_equal(
            noise.apply(truth)["framequat"], truth["framequat"]
        )

    def test_constant_bias_is_drawn_once_per_run(self) -> None:
        """Test that a constant bias stays the same for every sample of a run, and that
        across runs (seeds) it has the given standard deviation."""
        bias_std = 0.05
        robot = self.load_with_noise({"gyro_bias_std_rad_s": bias_std}, None)
        sensor = self._sensor(robot, "imu")
        truth = self._imu_truth()
        noise = robot_description.RobotSensorNoise(sensor, seed=3)
        bias = noise.constant_biases["gyro"]
        for _ in range(20):
            np.testing.assert_allclose(
                noise.apply(truth)["gyro"] - truth["gyro"], bias, atol=1e-15
            )
        biases = np.array(
            [
                robot_description.RobotSensorNoise(sensor, seed=seed).constant_biases[
                    "gyro"
                ]
                for seed in range(self.SAMPLES // 4)
            ]
        )
        np.testing.assert_allclose(
            biases.std(axis=0), bias_std, rtol=2 * self.TOLERANCE
        )

    def test_random_walk_steps_with_the_root_period(self) -> None:
        """Test that a random walk bias starts at zero and steps once per sample with a
        standard deviation of the random walk times the square root of the sample
        period, and that random_walk_biases is the walk so far."""
        walk = 0.004
        robot = self.load_with_noise(
            {"accelerometer_bias_random_walk_m_s2_per_sqrt_s": walk}, None
        )
        sensor = self._sensor(robot, "imu")
        truth = self._imu_truth()
        noise = robot_description.RobotSensorNoise(sensor, seed=11)
        errors = self._samples(noise, truth, "accelerometer")
        # The first sample has no walk yet.
        np.testing.assert_array_equal(errors[0], np.zeros(3))
        steps = np.diff(errors, axis=0)
        np.testing.assert_allclose(
            steps.std(axis=0),
            walk * np.sqrt(1.0 / sensor.sample_rate_hz),
            rtol=self.TOLERANCE,
        )
        # random_walk_biases is the walk so far: the next sample's error, exactly.
        walk_so_far = noise.random_walk_biases["accelerometer"]
        np.testing.assert_allclose(
            noise.apply(truth)["accelerometer"] - truth["accelerometer"],
            walk_so_far,
            rtol=0.0,
            atol=1e-12,
        )
        # The gyro has no random walk.
        np.testing.assert_array_equal(noise.random_walk_biases["gyro"], 0.0)

    def test_gps_noise_and_bias_per_axis(self) -> None:
        """Test that a GPS's position and velocity white noise and its constant position
        bias have the given standard deviation on each axis."""
        position_std = np.array([0.5, 0.7, 1.5])
        velocity_std = np.array([0.05, 0.08, 0.2])
        bias_std = np.array([1.0, 2.0, 3.0])
        robot = self.load_with_noise(
            None,
            {
                "position_noise_std_m": position_std.tolist(),
                "velocity_noise_std_m_s": velocity_std.tolist(),
                "position_bias_std_m": bias_std.tolist(),
            },
        )
        sensor = self._sensor(robot, "gps")
        truth = self._gps_truth()
        noise = robot_description.RobotSensorNoise(sensor, seed=5)
        position_errors = self._samples(noise, truth, "framepos")
        # The white noise, about the run's constant bias.
        np.testing.assert_allclose(
            (position_errors - noise.constant_biases["framepos"]).std(axis=0),
            position_std,
            rtol=self.TOLERANCE,
        )
        noise = robot_description.RobotSensorNoise(sensor, seed=5)
        np.testing.assert_allclose(
            self._samples(noise, truth, "framelinvel").std(axis=0),
            velocity_std,
            rtol=self.TOLERANCE,
        )
        np.testing.assert_array_equal(noise.constant_biases["framelinvel"], 0.0)
        biases = np.array(
            [
                robot_description.RobotSensorNoise(sensor, seed=seed).constant_biases[
                    "framepos"
                ]
                for seed in range(self.SAMPLES // 4)
            ]
        )
        np.testing.assert_allclose(
            biases.std(axis=0), bias_std, rtol=2 * self.TOLERANCE
        )

    def test_seeds_repeat_and_differ(self) -> None:
        """Test that the same seed repeats a run exactly, another seed doesn't, and a
        seed that isn't an int raises a TypeError."""
        robot = self.load_with_noise(
            {
                "gyro_noise_density_rad_s_per_sqrt_hz": 0.002,
                "gyro_bias_std_rad_s": 0.01,
                "gyro_bias_random_walk_rad_s_per_sqrt_s": 0.001,
            },
            None,
        )
        sensor = self._sensor(robot, "imu")
        truth = self._imu_truth()

        def run(seed: int) -> np.ndarray:
            noise = robot_description.RobotSensorNoise(sensor, seed=seed)
            return np.array([noise.apply(truth)["gyro"] for _ in range(50)])

        np.testing.assert_array_equal(run(42), run(42))
        self.assertFalse(np.array_equal(run(42), run(43)))
        for seed in (1.0, True, None):
            with self.subTest(seed=seed):
                with self.assertRaises(TypeError):
                    robot_description.RobotSensorNoise(
                        sensor, seed=seed  # type: ignore[arg-type]
                    )

    def test_save_and_restore_repeat_the_samples(self) -> None:
        """Test that restoring a saved state repeats the samples after it bit for bit,
        random walk included, as a coupling trial's rewind needs."""
        robot = self.load_with_noise(
            {
                "gyro_noise_density_rad_s_per_sqrt_hz": 0.002,
                "gyro_bias_random_walk_rad_s_per_sqrt_s": 0.001,
                "accelerometer_noise_density_m_s2_per_sqrt_hz": 0.001,
            },
            None,
        )
        sensor = self._sensor(robot, "imu")
        truth = self._imu_truth()
        noise = robot_description.RobotSensorNoise(sensor, seed=9)
        for _ in range(10):
            noise.apply(truth)
        state = noise.save_state()
        first = [noise.apply(truth) for _ in range(5)]
        noise.restore_state(state)
        second = [noise.apply(truth) for _ in range(5)]
        for a, b in zip(first, second):
            for reading in a:
                np.testing.assert_array_equal(a[reading], b[reading])

    def test_apply_leaves_the_true_readings_alone(self) -> None:
        """Test that apply doesn't change the readings it's given."""
        robot = self.load_with_noise({"gyro_bias_std_rad_s": 0.1}, None)
        noise = robot_description.RobotSensorNoise(self._sensor(robot, "imu"), seed=2)
        truth = self._imu_truth()
        before = {reading: value.copy() for reading, value in truth.items()}
        noise.apply(truth)
        for reading in truth:
            np.testing.assert_array_equal(truth[reading], before[reading])

    def test_bad_noise_blocks_raise(self) -> None:
        """Test that an unknown key, another type's key, and bad values raise a
        ValueError."""
        cases: list[tuple[dict[str, Any] | None, dict[str, Any] | None, str]] = [
            ({"gyro_noise_density": 0.1}, None, "unknown key"),
            ({"position_noise_std_m": [1.0, 1.0, 1.0]}, None, "unknown key"),
            (None, {"gyro_bias_std_rad_s": 0.1}, "unknown key"),
            ({"gyro_bias_std_rad_s": -0.1}, None, "non negative"),
            ({"gyro_bias_std_rad_s": True}, None, "non negative"),
            ({"gyro_bias_std_rad_s": float("nan")}, None, "non negative"),
            ({"gyro_bias_std_rad_s": [0.1, 0.1, 0.1]}, None, "non negative"),
            (None, {"position_noise_std_m": [1.0, 1.0]}, "3 finite numbers"),
            (None, {"position_noise_std_m": [1.0, -1.0, 1.0]}, "non negative"),
        ]
        for imu_noise, gps_noise, message in cases:
            with self.subTest(imu=imu_noise, gps=gps_noise):
                with self.assertRaisesRegex(ValueError, message):
                    self.load_with_noise(imu_noise, gps_noise)

    def test_noise_parameters_are_read_only(self) -> None:
        """Test that the noise parameters can't be changed through the property."""
        robot = self.load_with_noise(None, {"position_noise_std_m": [1.0, 2.0, 3.0]})
        sensor = self._sensor(robot, "gps")
        parameters = sensor.noise_parameters
        assert parameters is not None
        parameters["position_noise_std_m"] = np.zeros(3)
        values = sensor.noise_parameters
        assert values is not None
        np.testing.assert_array_equal(values["position_noise_std_m"], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            values["position_noise_std_m"][0] = 0.0  # type: ignore[index]


class TestRobotDescriptionWingsFile(_TemporaryFolderTestCase):
    """This is a class with functions to test the overlay's "wings_path": the wings file
    whose "drive_wings" entries give each drive's wings' masses."""

    def test_wings_path_is_kept(self) -> None:
        """Test that the wings file's path is kept, relative to the overlay's folder."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            robot = self.load(with_rotor=True, with_wings=True)
        self.assertEqual(robot.wings_path, self.folder / "wings.json")

    def test_missing_wings_path_raises(self) -> None:
        """Test that a drive with wings and no "wings_path" raises a ValueError."""
        with self.assertRaisesRegex(ValueError, "wings_path"):
            self.load(with_wings=True, overlay_changes={"wings_path": None})

    def test_missing_drive_entry_raises(self) -> None:
        """Test that a wings file with no entry for a drive raises a ValueError."""
        overlay_path = fixtures.write_robot_folder_fixture(self.folder, with_wings=True)
        (self.folder / "wings.json").write_text(
            json.dumps({"drive_wings": []}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "one entry per drive"):
            robot_description.RobotDescription(overlay_path)


class TestRobotDescriptionSurfaces(_TemporaryFolderTestCase):
    """This is a class with functions to test the overlay's "surfaces": each CAD
    surface's name and CAD bodies, which RobotDescription.surface_bodies gives."""

    def _load_with_surfaces(self, surfaces: Any) -> robot_description.RobotDescription:
        """Writes the test robot with the overlay's "surfaces" set and loads it."""
        overlay_path = fixtures.write_robot_folder_fixture(self.folder)
        overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
        overlay["surfaces"] = surfaces
        overlay_path.write_text(json.dumps(overlay), encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return robot_description.RobotDescription(overlay_path)

    def test_surfaces_are_loaded(self) -> None:
        """Test that each surface's bodies are kept by its name, in the overlay's order,
        and that an overlay without surfaces gives none."""
        robot = self._load_with_surfaces(
            [
                {"name": "Tail", "bodies": ["tail"]},
                {"name": "Frame", "bodies": ["airframe", "gearbox"]},
            ]
        )
        self.assertEqual(
            robot.surface_bodies,
            {"Tail": ("tail",), "Frame": ("airframe", "gearbox")},
        )
        self.assertEqual(list(robot.surface_bodies), ["Tail", "Frame"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(self.load().surface_bodies, {})

    def test_bad_surfaces_raise(self) -> None:
        """Test that a missing body, a repeated name, and malformed entries raise a
        ValueError."""
        cases = {
            "no body named": [{"name": "Tail", "bodies": ["no_such_body"]}],
            "twice": [
                {"name": "Tail", "bodies": ["tail"]},
                {"name": "Tail", "bodies": ["airframe"]},
            ],
            "must be a list": {"name": "Tail", "bodies": ["tail"]},
            "list of body names": [{"name": "Tail", "bodies": []}],
            "JSON object": ["tail"],
        }
        for message, surfaces in cases.items():
            with self.subTest(case=message):
                with self.assertRaisesRegex(ValueError, message):
                    self._load_with_surfaces(surfaces)


if __name__ == "__main__":
    unittest.main()
