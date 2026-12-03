"""This module contains classes to test multibody_airplane."""

import json
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import numpy.testing as npt

import pterasoftware as ps
from pterasoftware import _robot_dynamics, _robot_loads
from pterasoftware import multibody_airplane as mba
from tests.unit.fixtures import multibody_airplane_fixtures as fixtures

# Geometry axes are the body axes (here the world axes at the reference pose) turned 180
# deg about y.
_WORLD_TO_G = np.diag([-1.0, 1.0, -1.0])


def _station_ys(sections: list[Any]) -> np.ndarray:
    """Returns WingCrossSections' stations along the span, from their offsets (m)."""
    return np.cumsum([section.Lp_Wcsp_Lpp[1] for section in sections])


def _root_G(robot: Any, site: str) -> np.ndarray:
    """Returns a root site's place with the wings level, relative to CgP1 in geometry
    axes, worked out here: the site's world position minus CgP1's, turned 180 deg about
    y (the test robots have no datum block, so their body axes are the world axes at the
    reference pose)."""
    model = robot.model
    data = mujoco.MjData(model)
    for drive in robot.drives:
        data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
            drive.level_gearbox_crank_joint_angle_rad
        )
    mujoco.mj_kinematics(model, data)
    return np.asarray(
        _WORLD_TO_G
        @ (data.site_xpos[model.site(site).id] - robot.cgP1_world_worldOrigin),
        dtype=float,
    )


class TestOutlineWingCrossSections(unittest.TestCase):
    """This is a class with functions to test outline_wing_cross_sections."""

    def test_uniform_stations_trace_the_outline(self) -> None:
        """Test that uniform spacing puts a station at each outline point, gives each
        section its width over the panel width in panels (at least one), and raises the
        tip's zero chord to the root chord."""
        sections = mba.outline_wing_cross_sections(fixtures.wing_parameters_fixture())
        npt.assert_allclose(
            _station_ys(sections), [0.0, 0.1, 0.14, 0.15], rtol=0.0, atol=1e-12
        )
        # Widths 100, 40, and 10 mm at 20 mm panels: 5, 2, and 1 (0.5 rounds to 0,
        # raised to 1).
        self.assertEqual(
            [section.num_spanwise_panels for section in sections], [5, 2, 1, None]
        )
        npt.assert_allclose(
            [section.chord for section in sections],
            [0.06, 0.06, 0.03, fixtures.ROOT_CHORD_M],
            rtol=0.0,
            atol=1e-12,
        )
        self.assertEqual(
            [section.spanwise_spacing for section in sections],
            ["uniform", "uniform", "uniform", None],
        )

    def test_leading_edge_points_merge_within_the_tolerance(self) -> None:
        """Test that a leading edge point within the merge tolerance of a trailing edge
        point shares its station, and one farther away gets its own."""
        for y_mm, expected in ((100.5, 4), (120.0, 5)):
            with self.subTest(y_mm=y_mm):
                parameters = fixtures.wing_parameters_fixture()
                parameters["leading_edge_x_mm"] = [0.0, 0.0, 0.0]
                parameters["leading_edge_y_mm"] = [0.0, y_mm, 150.0]
                sections = mba.outline_wing_cross_sections(parameters)
                self.assertEqual(len(sections), expected)

    def test_cosine_stations_cluster_at_the_root_and_tip(self) -> None:
        """Test that cosine spacing puts the span over the panel width (rounded)
        sections on a cosine over the whole span, one panel each, with the chords
        interpolated from the outline."""
        sections = mba.outline_wing_cross_sections(
            fixtures.wing_parameters_fixture(spanwise_spacing="cosine")
        )
        count = round(fixtures.SPAN_M / fixtures.SPANWISE_PANEL_WIDTH_M)
        expected_ys = (
            fixtures.SPAN_M * (1.0 - np.cos(np.pi * np.arange(count + 1) / count)) / 2.0
        )
        npt.assert_allclose(_station_ys(sections), expected_ys, rtol=0.0, atol=1e-12)
        self.assertEqual(
            [section.num_spanwise_panels for section in sections], [1] * count + [None]
        )
        # The chord at each station: the trailing edge interpolated along the outline
        # (the leading edge is at x = 0), at least the root chord.
        expected_chords = np.maximum(
            np.interp(
                expected_ys * 1e3, [0.0, 100.0, 140.0, 150.0], [60.0, 60.0, 30.0, 0.0]
            )
            * 1e-3,
            fixtures.ROOT_CHORD_M,
        )
        npt.assert_allclose(
            [section.chord for section in sections],
            expected_chords,
            rtol=0.0,
            atol=1e-12,
        )

    def test_reads_a_wing_file_path(self) -> None:
        """Test that a wing file's path gives the same sections as its contents."""
        parameters = fixtures.wing_parameters_fixture()
        folder = Path(tempfile.mkdtemp())
        try:
            path = folder / "wing.json"
            path.write_text(json.dumps(parameters), encoding="utf-8")
            from_path = mba.outline_wing_cross_sections(path)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        from_dict = mba.outline_wing_cross_sections(parameters)
        npt.assert_allclose(
            [section.chord for section in from_path],
            [section.chord for section in from_dict],
        )

    def test_control_surface_symmetry_type_is_passed_on(self) -> None:
        """Test that each section gets the given control surface symmetry type."""
        sections = mba.outline_wing_cross_sections(
            fixtures.wing_parameters_fixture(),
            control_surface_symmetry_type="symmetric",
        )
        self.assertTrue(
            all(
                section.control_surface_symmetry_type == "symmetric"
                for section in sections
            )
        )

    def test_rejects_a_bad_meshing_block(self) -> None:
        """Test that a missing block or key, a bad panel count or width, or an unknown
        spacing raises a ValueError."""
        no_block = fixtures.wing_parameters_fixture()
        del no_block["meshing"]
        no_key = fixtures.wing_parameters_fixture()
        del no_key["meshing"]["spanwise_spacing"]
        cases = [
            no_block,
            no_key,
            fixtures.wing_parameters_fixture(num_chordwise_panels=0),
            fixtures.wing_parameters_fixture(num_chordwise_panels=True),
            fixtures.wing_parameters_fixture(spanwise_panel_width_m=0.0),
            fixtures.wing_parameters_fixture(root_chord_m=-1.0),
            fixtures.wing_parameters_fixture(spanwise_spacing="sine"),
            fixtures.wing_parameters_fixture(chordwise_spacing="linear"),
        ]
        for index, parameters in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(ValueError):
                    mba.outline_wing_cross_sections(parameters)


class TestBuildMultibodyAirplaneMirroredDrive(unittest.TestCase):
    """This is a class with functions to test build_multibody_airplane on a drive that
    flaps two wings (a mirrored wing through a gear mesh), as the FAAV's does."""

    robot: Any
    built: Any

    @classmethod
    def setUpClass(cls) -> None:
        """Load the robot and build its Airplane once."""
        cls.robot = fixtures.load_mirrored_robot_fixture()
        cls.built = mba.build_multibody_airplane(
            cls.robot, [fixtures.wing_parameters_fixture()], flap_angles_deg=[12.0]
        )

    def test_one_symmetric_wing_and_its_reflection(self) -> None:
        """Test that the drive gives one symmetric Wing followed by its reflection,
        flapped by the drive, each on its own root body (the right one first)."""
        wings = self.built.airplane.wings
        self.assertEqual(len(wings), 2)
        self.assertFalse(wings[0].mirror_only)
        self.assertTrue(wings[1].mirror_only)
        self.assertEqual(self.built.drive_wing_indices, ((0, 1),))
        drive = self.robot.drives[0]
        right_key = max(
            ("wing", "mirrored_wing"),
            key=lambda key: _root_G(self.robot, drive.wing_root_sites[key])[1],
        )
        left_key = "wing" if right_key == "mirrored_wing" else "mirrored_wing"
        self.assertEqual(
            self.built.wing_bodies,
            (drive.wing_root_bodies[right_key], drive.wing_root_bodies[left_key]),
        )

    def test_leading_edge_root_is_the_right_root_frame(self) -> None:
        """Test that the symmetric Wing's leading edge root is its root frame's origin
        with the wings level, relative to CgP1 in geometry axes, and the drive's flap
        angle turns its wing axes."""
        drive = self.robot.drives[0]
        right = max(
            (_root_G(self.robot, site) for site in drive.wing_root_sites.values()),
            key=lambda point: point[1],
        )
        wing = self.built.airplane.wings[0]
        npt.assert_allclose(wing.Ler_Gs_Cgs, right, rtol=0.0, atol=1e-12)
        self.assertEqual(wing.angles_Gs_to_Wn_ixyz[0], 12.0)

    def test_symmetry_plane_is_midway_between_the_roots(self) -> None:
        """Test that the plane of symmetry is midway between the two roots, not through
        CgP1."""
        drive = self.robot.drives[0]
        ys = [_root_G(self.robot, site)[1] for site in drive.wing_root_sites.values()]
        self.assertAlmostEqual(
            self.built.symmetryPoint_G_Cg[1], 0.5 * (max(ys) + min(ys)), places=12
        )
        self.assertNotAlmostEqual(self.built.symmetryPoint_G_Cg[1], 0.0, places=6)

    def test_extra_wings_are_on_the_base_body(self) -> None:
        """Test that extra Wings follow the drives', on the base body, a symmetric one's
        reflection included."""
        extra = ps.geometry.wing.Wing(
            wing_cross_sections=mba.outline_wing_cross_sections(
                fixtures.wing_parameters_fixture(),
                control_surface_symmetry_type="symmetric",
            ),
            name="Tail",
            # Off its plane of symmetry, so Ptera Software adds its reflection as a
            # second Wing (a root on the plane would make one Wing across it).
            Ler_Gs_Cgs=(0.3, 0.01, 0.0),
            angles_Gs_to_Wn_ixyz=(0.0, 0.0, 0.0),
            symmetric=True,
            mirror_only=False,
            symmetryNormal_G=(0.0, 1.0, 0.0),
            symmetryPoint_G_Cg=(0.0, 0.0, 0.0),
            num_chordwise_panels=2,
            chordwise_spacing="uniform",
        )
        built = mba.build_multibody_airplane(
            self.robot, [fixtures.wing_parameters_fixture()], extra_wings=[extra]
        )
        self.assertEqual(len(built.airplane.wings), 4)
        self.assertEqual(built.wing_bodies[2:], (None, None))
        self.assertEqual(built.drive_wing_indices, ((0, 1),))

    def test_airplane_movement_flaps_only_the_drives_wings(self) -> None:
        """Test that the movement gives the drive's Wings flap driven movements and
        every other Wing a still one, in the Airplane's order."""
        movement = self.built.airplane_movement()
        self.assertEqual(len(movement.wing_movements), 2)
        for wing_movement in movement.wing_movements:
            self.assertIsInstance(
                wing_movement,
                ps.movements.flap_driven_aeroelastic_wing_movement.FlapDrivenAeroelasticWingMovement,
            )

    def test_rejects_bad_inputs(self) -> None:
        """Test that a robot that isn't a RobotDescription, the wrong number of wing
        files, or a flap angle that isn't finite or within 90 deg raises."""
        parameters = fixtures.wing_parameters_fixture()
        with self.assertRaises(TypeError):
            mba.build_multibody_airplane("robot", [parameters])  # type: ignore[arg-type]
        for wing_parameters, flap_angles in (
            ([parameters, parameters], None),
            ([parameters], [95.0]),
            ([parameters], [float("nan")]),
            ([parameters], [1.0, 2.0]),
        ):
            with self.subTest(wings=len(wing_parameters), flap_angles=flap_angles):
                with self.assertRaises(ValueError):
                    mba.build_multibody_airplane(
                        self.robot, wing_parameters, flap_angles_deg=flap_angles
                    )


class TestBuildMultibodyAirplaneOneWingDrives(unittest.TestCase):
    """This is a class with functions to test build_multibody_airplane on drives that
    each flap one wing, as the pterosaur's do."""

    def test_left_wing_is_mirrored_across_the_centerline(self) -> None:
        """Test that a right drive gives a plain Wing on its root, a left drive a mirror
        only Wing at its root's reflection across the centerline (midway between the two
        roots), and each Wing is flapped by its own drive."""
        robot = fixtures.load_sided_robot_fixture(("left", "right"))
        parameters = fixtures.wing_parameters_fixture()
        built = mba.build_multibody_airplane(robot, [parameters, parameters])
        left_root = _root_G(robot, robot.drives[0].wing_root_sites["wing"])
        right_root = _root_G(robot, robot.drives[1].wing_root_sites["wing"])
        center_y = 0.5 * (left_root[1] + right_root[1])
        self.assertAlmostEqual(built.symmetryPoint_G_Cg[1], center_y, places=12)
        left_wing, right_wing = built.airplane.wings
        self.assertTrue(left_wing.mirror_only)
        self.assertFalse(right_wing.mirror_only)
        reflected = left_root.copy()
        reflected[1] = 2.0 * center_y - left_root[1]
        npt.assert_allclose(left_wing.Ler_Gs_Cgs, reflected, rtol=0.0, atol=1e-12)
        npt.assert_allclose(right_wing.Ler_Gs_Cgs, right_root, rtol=0.0, atol=1e-12)
        self.assertEqual(built.drive_wing_indices, ((0,), (1,)))
        self.assertEqual(built.wing_bodies, ("wing_left", "wing_right"))

    def test_one_sided_robot_mirrors_about_the_datum(self) -> None:
        """Test that with all its wings on one side, the centerline is the datum's xz
        plane."""
        robot = fixtures.load_sided_robot_fixture(("left",))
        built = mba.build_multibody_airplane(
            robot, [fixtures.wing_parameters_fixture()]
        )
        datum = _root_G(robot, "ptera_datum")
        self.assertAlmostEqual(built.symmetryPoint_G_Cg[1], datum[1], places=12)
        self.assertTrue(built.airplane.wings[0].mirror_only)

    def test_wings_sit_on_the_robots_wings_through_the_stroke(self) -> None:
        """Test that, built at each drive's flap angle, each Wing's leading edge root
        and flap axis are on its robot wing's root frame and hinge (RobotLoads' geometry
        check), the left one through its reflection too."""
        robot = fixtures.load_sided_robot_fixture(("left", "right"))
        parameters = fixtures.wing_parameters_fixture()
        loads = _robot_loads.RobotLoads(robot, ["wing_left", "wing_right"])
        dynamics = _robot_dynamics.RobotDynamics(robot)
        for angle_rad in np.linspace(-np.pi, np.pi, 5, endpoint=False):
            with self.subTest(angle_deg=np.rad2deg(angle_rad)):
                flaps = [
                    float(np.rad2deg(drive.joints.flap_angle_rad(float(angle_rad))))
                    for drive in robot.drives
                ]
                built = mba.build_multibody_airplane(
                    robot, [parameters, parameters], flap_angles_deg=flaps
                )
                dynamics.set_state(
                    np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                    np.zeros(6),
                    [float(angle_rad)] * 2,
                    [0.0, 0.0],
                )
                for index, wing in enumerate(built.airplane.wings):
                    T, rotation_point, flap_axis = _robot_loads.ptera_wing_root(
                        wing, np.zeros(3)
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        errors = loads.check_wing_geometry(
                            dynamics.data, index, T, rotation_point, flap_axis
                        )
                    self.assertLess(errors.ler_distance_m, 1e-9)
                    self.assertLess(errors.rotation_point_distance_m, 1e-9)
                    self.assertLess(errors.flap_axis_angle_deg, 1e-6)


if __name__ == "__main__":
    unittest.main()
