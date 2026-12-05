"""This module contains classes to test multibody_airplane."""

import json
import shutil
import tempfile
import unittest
import warnings
from collections.abc import Sequence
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


def _station_ys(sections: Sequence[Any]) -> np.ndarray:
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
            cls.robot, fixtures.outline_aerodynamics_fixture(), flap_angles_deg=[12.0]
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
            self.robot, fixtures.outline_aerodynamics_fixture(), extra_wings=[extra]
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
        """Test that a robot that isn't a RobotDescription, a drive wings list of the
        wrong length, an entry with an unknown shape or an outline without a wing file,
        or a flap angle that isn't finite or within 90 deg raises."""
        aerodynamics = fixtures.outline_aerodynamics_fixture()
        with self.assertRaises(TypeError):
            mba.build_multibody_airplane("robot", aerodynamics)  # type: ignore[arg-type]
        cases: list[tuple[dict[str, Any], Any]] = [
            (fixtures.outline_aerodynamics_fixture(2), None),
            ({"drive_wings": [{"shape": "mesh"}]}, None),
            ({"drive_wings": [{"shape": "outline"}]}, None),
            ({}, None),
            (aerodynamics, [95.0]),
            (aerodynamics, [float("nan")]),
            (aerodynamics, [1.0, 2.0]),
        ]
        for index, (case, flap_angles) in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(ValueError):
                    mba.build_multibody_airplane(
                        self.robot, case, flap_angles_deg=flap_angles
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
        built = mba.build_multibody_airplane(
            robot, fixtures.outline_aerodynamics_fixture(2)
        )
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
            robot, fixtures.outline_aerodynamics_fixture()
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
                    robot,
                    fixtures.outline_aerodynamics_fixture(2),
                    flap_angles_deg=flaps,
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


class TestCadSlicing(unittest.TestCase):
    """This is a class with functions to test the CAD slicing helpers on hand built
    triangles."""

    def test_slice_finds_the_edges_of_a_plate(self) -> None:
        """Test that slicing two triangles forming a trapezoid (chord 60 mm at the root
        to 30 mm at 150 mm) gives its leading and trailing edges at a station, and
        nothing past its tip."""
        corners = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.15, 0.0], [0.03, 0.15, 0.0], [0.06, 0.0, 0.0]]
        )
        triangles = np.array([corners[[0, 1, 2]], corners[[0, 2, 3]]])
        origin = np.zeros(3)
        chord = np.array([1.0, 0.0, 0.0])
        span = np.array([0.0, 1.0, 0.0])
        cut = mba._slice_edges(triangles, origin, chord, span, 0.05)
        assert cut is not None
        self.assertAlmostEqual(cut[0], 0.0, places=12)
        self.assertAlmostEqual(cut[1], 0.05, places=12)
        self.assertIsNone(mba._slice_edges(triangles, origin, chord, span, 0.2))

    def test_leading_edges_follow_the_outline(self) -> None:
        """Test that each station's leading edge is where the outline's is, and that the
        root station's is returned (where the Wing's leading edge root goes): on a plate
        whose leading edge starts 2 mm forward of the origin and runs straight back to
        it at the tip, the stations' leading edges are on that line."""
        corners = np.array(
            [[-0.002, 0.0, 0.0], [0.0, 0.15, 0.0], [0.03, 0.15, 0.0], [0.06, 0.0, 0.0]]
        )
        triangles = np.array([corners[[0, 1, 2]], corners[[0, 2, 3]]])
        origin = np.zeros(3)
        chord = np.array([1.0, 0.0, 0.0])
        span = np.array([0.0, 1.0, 0.0])
        meshing = {
            "spanwise_panel_width_m": 0.05,
            "spanwise_spacing": "uniform",
            "root_chord_m": 0.001,
        }
        sections, root_leading_edge = mba._cad_cross_sections(
            lambda station: mba._slice_edges(triangles, origin, chord, span, station),
            0.15,
            meshing,
            "naca0012",
            "plate",
        )
        leading_edges = root_leading_edge + np.cumsum(
            [section.Lp_Wcsp_Lpp[0] for section in sections]
        )
        probes = np.array([1e-5, 0.05, 0.1, 0.15 - 1e-5])
        npt.assert_allclose(leading_edges, -0.002 + 0.002 * probes / 0.15, atol=1e-12)

    def test_refinement_adds_no_strip_narrower_than_half_a_panel(self) -> None:
        """Test that refining a sharply curved outline adds stations where it bends but
        none closer together than half the panel width, however tight the tolerance (a
        narrower strip makes the bound system poorly conditioned)."""
        width = 0.02

        def cut_at(station: float) -> tuple[float, float]:
            # A trailing edge that curves sharply near the tip, as the FAAV's does.
            return 0.0, 0.1 * np.sqrt(max(0.1 - station, 0.0) / 0.1)

        for tolerance in (5e-4, 1e-6):
            with self.subTest(tolerance=tolerance):
                stations = mba._refined_stations(
                    np.linspace(0.0, 0.1, 6),
                    cut_at,
                    tolerance,
                    mba._NARROWEST_STRIP_FRACTION * width,
                )
                self.assertGreater(len(stations), 6)
                self.assertGreaterEqual(
                    float(np.min(np.diff(stations))), 0.5 * width - 1e-12
                )

    def test_a_spar_ahead_of_a_root_cutout_is_not_the_leading_edge(self) -> None:
        """Test that a wing's leading edge is its spar's only where the spar touches the
        membrane (within 3 mm): at a station where the membrane starts 100 mm aft (a
        cutout at the root) the leading edge is the membrane's, and where it starts 2 mm
        aft of the spar's back, the spar's."""

        def plate(leading_edge: float, trailing_edge: float) -> np.ndarray:
            # A plate spanning 0 to 0.1 m with straight edges, as two triangles.
            corners = np.array(
                [
                    [leading_edge, 0.0, 0.0],
                    [leading_edge, 0.1, 0.0],
                    [trailing_edge, 0.1, 0.0],
                    [trailing_edge, 0.0, 0.0],
                ]
            )
            return np.array([corners[[0, 1, 2]], corners[[0, 2, 3]]])

        spar = plate(0.0, 0.002)
        origin = np.zeros(3)
        chord = np.array([1.0, 0.0, 0.0])
        span = np.array([0.0, 1.0, 0.0])
        for membrane_start, expected in ((0.1, 0.1), (0.004, 0.0)):
            with self.subTest(membrane_start=membrane_start):
                cut = mba._wing_cut(
                    spar, plate(membrane_start, 0.2), origin, chord, span, 0.05
                )
                assert cut is not None
                self.assertAlmostEqual(cut[0], expected, places=12)
                self.assertAlmostEqual(cut[1], 0.2, places=12)

    def test_span_stations(self) -> None:
        """Test that the stations are the span over the panel width, rounded, panels,
        equally spaced or on a cosine."""
        meshing: dict[str, Any] = {
            "spanwise_panel_width_m": 0.02,
            "spanwise_spacing": "uniform",
        }
        npt.assert_allclose(
            mba._span_stations(0.15, meshing), np.linspace(0.0, 0.15, 9), atol=1e-15
        )
        meshing["spanwise_spacing"] = "cosine"
        npt.assert_allclose(
            mba._span_stations(0.15, meshing),
            0.15 * (1.0 - np.cos(np.pi * np.arange(9) / 8)) / 2.0,
            atol=1e-15,
        )


class TestCadShapes(unittest.TestCase):
    """This is a class with functions to test build_multibody_airplane's CAD shapes:

    each wing sliced from its plate in its root frame, and the tail's surfaces measured
    from theirs (see multibody_airplane_fixtures.load_cad_robot_fixture).
    """

    robot: Any
    built: Any

    @classmethod
    def setUpClass(cls) -> None:
        """Load the CAD robot and build its Airplane once."""
        cls.robot = fixtures.load_cad_robot_fixture()
        cls.built = mba.build_multibody_airplane(
            cls.robot, fixtures.cad_aerodynamics_fixture(), flap_angles_deg=[10.0]
        )

    def _wing(self, name: str) -> Any:
        """Returns the built Airplane's Wing of a name."""
        return next(wing for wing in self.built.airplane.wings if wing.name == name)

    def test_each_wing_traces_its_plate(self) -> None:
        """Test that each wing's sections trace its plate: stations at every panel width
        (uniformly), a straight leading edge, and the chord tapering from the root's to
        the tip's."""
        for wing in self.built.airplane.wings[:2]:
            with self.subTest(wing=wing.name):
                sections = wing.wing_cross_sections
                stations = _station_ys(sections)
                npt.assert_allclose(
                    stations, np.linspace(0.0, fixtures.PLATE_SPAN_M, 9), atol=1e-9
                )
                # Straight to MuJoCo's single precision mesh vertices.
                npt.assert_allclose(
                    [section.Lp_Wcsp_Lpp[0] for section in sections], 0.0, atol=1e-7
                )
                # Each station's chord, at the probe a hundredth of a millimeter inside
                # the root and the tip.
                probes = np.clip(stations, 1e-5, fixtures.PLATE_SPAN_M - 1e-5)
                expected = fixtures.PLATE_ROOT_CHORD_M + (
                    fixtures.PLATE_TIP_CHORD_M - fixtures.PLATE_ROOT_CHORD_M
                ) * (probes / fixtures.PLATE_SPAN_M)
                npt.assert_allclose(
                    [section.chord for section in sections], expected, atol=1e-6
                )
                self.assertEqual(wing.angles_Gs_to_Wn_ixyz[0], 10.0)

    def test_each_side_is_its_own_wing_on_its_root(self) -> None:
        """Test that the right wing is a plain Wing on its root frame and the left one a
        mirror only Wing at its root's reflection across the centerline, each on its own
        root body, the right first."""
        drive = self.robot.drives[0]
        roots = {
            key: _root_G(self.robot, site)
            for key, site in drive.wing_root_sites.items()
        }
        right_key = max(roots, key=lambda key: roots[key][1])
        left_key = min(roots, key=lambda key: roots[key][1])
        right, left = self.built.airplane.wings[:2]
        self.assertFalse(right.mirror_only)
        self.assertTrue(left.mirror_only)
        center_y = 0.5 * (roots[right_key][1] + roots[left_key][1])
        reflected = roots[left_key].copy()
        reflected[1] = 2.0 * center_y - reflected[1]
        # To MuJoCo's single precision mesh vertices, which the root's slice reads.
        npt.assert_allclose(right.Ler_Gs_Cgs, roots[right_key], atol=1e-7)
        npt.assert_allclose(left.Ler_Gs_Cgs, reflected, atol=1e-7)
        self.assertEqual(
            self.built.wing_bodies[:2],
            (drive.wing_root_bodies[right_key], drive.wing_root_bodies[left_key]),
        )
        self.assertEqual(self.built.drive_wing_indices, ((0, 1),))

    def test_cosine_spacing_over_the_whole_span(self) -> None:
        """Test that cosine spacing puts each wing's stations on a cosine over its
        span."""
        built = mba.build_multibody_airplane(
            self.robot, fixtures.cad_aerodynamics_fixture(spanwise_spacing="cosine")
        )
        expected = (
            fixtures.PLATE_SPAN_M * (1.0 - np.cos(np.pi * np.arange(9) / 8)) / 2.0
        )
        npt.assert_allclose(
            _station_ys(built.airplane.wings[0].wing_cross_sections),
            expected.tolist(),
            atol=1e-9,
        )

    def test_tail_surfaces_are_turned_as_built(self) -> None:
        """Test that each tail surface's wing axes are turned as its plate is: the fins
        and ruddervators by the anhedral about x (raising the tip is positive, so down
        is negative), each ruddervator by its deflection about its hinge, and the
        vertical fin 90 deg up."""
        anhedral = fixtures.TAIL_ANHEDRAL_DEG
        deflection = fixtures.RUDDERVATOR_DEFLECTION_DEG
        for name, expected in (
            ("Right Fin", (-anhedral, 0.0)),
            ("Left Fin", (-anhedral, 0.0)),
            ("Right Ruddervator", (-anhedral, deflection)),
            ("Left Ruddervator", (-anhedral, deflection)),
            ("Vertical Fin", (90.0, 0.0)),
        ):
            with self.subTest(surface=name):
                npt.assert_allclose(
                    self._wing(name).angles_Gs_to_Wn_ixyz[:2], expected, atol=1e-5
                )

    def test_tail_surfaces_sit_on_their_plates(self) -> None:
        """Test that each right or vertical surface's leading edge root is its plate's,
        each left one is its plate's reflected across the fins' centerline (so the
        mirrored fixture's left surface lands on the right one), and every tail Wing is
        on the base body."""
        corners = fixtures.tail_corners_fixture()
        cgP1 = self.robot.cgP1_world_worldOrigin
        # The plates' thickness puts the measured root on one of its faces, up to half
        # the thickness from the plate's middle.
        tolerance = fixtures.TAIL_THICKNESS_M
        for name, body in (
            ("Right Fin", "right_fin"),
            ("Right Ruddervator", "right_ruddervator"),
            ("Vertical Fin", "vertical_fin"),
        ):
            with self.subTest(surface=name):
                npt.assert_allclose(
                    self._wing(name).Ler_Gs_Cgs,
                    _WORLD_TO_G @ (corners[body][0] - cgP1),
                    atol=tolerance,
                )
        for left, right in (
            ("Left Fin", "Right Fin"),
            ("Left Ruddervator", "Right Ruddervator"),
        ):
            with self.subTest(surface=left):
                self.assertTrue(self._wing(left).mirror_only)
                npt.assert_allclose(
                    self._wing(left).Ler_Gs_Cgs,
                    self._wing(right).Ler_Gs_Cgs,
                    atol=2.0 * tolerance,
                )
        self.assertEqual(self.built.wing_bodies[2:], (None,) * 5)

    def test_tail_chords_and_panels(self) -> None:
        """Test that each tail surface's chord is its plate's and its panels follow its
        meshing block (the span over 10 mm, 2 chordwise)."""
        for name, chord, span in (
            ("Right Fin", fixtures.FIN_CHORD_M, fixtures.FIN_SPAN_M),
            ("Right Ruddervator", fixtures.RUDDERVATOR_CHORD_M, fixtures.FIN_SPAN_M),
            (
                "Vertical Fin",
                fixtures.VERTICAL_FIN_CHORD_M,
                fixtures.VERTICAL_FIN_SPAN_M,
            ),
        ):
            with self.subTest(surface=name):
                wing = self._wing(name)
                npt.assert_allclose(
                    [section.chord for section in wing.wing_cross_sections],
                    chord,
                    atol=1e-4,
                )
                self.assertEqual(wing.panels.shape, (2, round(span / 0.01)))

    def test_a_wing_without_meshes_raises(self) -> None:
        """Test that a CAD shape on a robot whose wing parts have no meshes raises a
        ValueError."""
        robot = fixtures.load_mirrored_robot_fixture()
        aerodynamics = fixtures.cad_aerodynamics_fixture()
        del aerodynamics["surfaces"]
        with self.assertRaises(ValueError):
            mba.build_multibody_airplane(robot, aerodynamics)

    def test_bad_surfaces_raise(self) -> None:
        """Test that a cad drive wings entry without an airfoil, a surface hinged to one
        listed after it, a centerline that doesn't name two surfaces, or a surface the
        robot's overlay doesn't name raises a ValueError."""
        no_airfoil = fixtures.cad_aerodynamics_fixture()
        del no_airfoil["drive_wings"][0]["airfoil"]
        hinged_first = fixtures.cad_aerodynamics_fixture()
        surfaces = hinged_first["surfaces"]
        surfaces[0], surfaces[1] = surfaces[1], surfaces[0]
        bad_centerline = fixtures.cad_aerodynamics_fixture()
        bad_centerline["centerline_surfaces"] = ["Right Fin"]
        unnamed = fixtures.cad_aerodynamics_fixture()
        unnamed["surfaces"][4]["name"] = "Ventral Fin"
        for index, aerodynamics in enumerate(
            (no_airfoil, hinged_first, bad_centerline, unnamed)
        ):
            with self.subTest(case=index):
                with self.assertRaises(ValueError):
                    mba.build_multibody_airplane(self.robot, aerodynamics)


class TestCadWingInboardOfItsPivot(unittest.TestCase):
    """This is a class with functions to test a CAD wing whose membrane reaches inboard
    of its pivot: its Wing starts at the membrane's inboard edge (no nearer the
    centerline than the gap) and flaps about its hinge through its rotation point."""

    INBOARD_M = 0.01

    robot: Any

    @classmethod
    def setUpClass(cls) -> None:
        """Load the CAD robot with a 10 mm membrane tab inboard of each pivot."""
        cls.robot = fixtures.load_cad_robot_fixture(membrane_inboard_m=cls.INBOARD_M)

    def _aerodynamics(self, **entry_changes: Any) -> dict[str, Any]:
        """The CAD robot's aerodynamics without the tail, with its drive wings entry's
        keys replaced."""
        aerodynamics = fixtures.cad_aerodynamics_fixture()
        del aerodynamics["surfaces"]
        aerodynamics["drive_wings"][0].update(entry_changes)
        return aerodynamics

    def _span_G(self, key: str) -> np.ndarray:
        """A wing's root frame's y axis (its span, outboard) in geometry axes, with the
        wings level."""
        model = self.robot.model
        data = mujoco.MjData(model)
        for drive in self.robot.drives:
            data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
                drive.level_gearbox_crank_joint_angle_rad
            )
        mujoco.mj_kinematics(model, data)
        site = model.site(self.robot.drives[0].wing_root_sites[key]).id
        return np.asarray(
            _WORLD_TO_G @ data.site_xmat[site].reshape(3, 3)[:, 1], dtype=float
        )

    def _span_offset(self, built: Any, index: int, key: str) -> float:
        """A Wing's rotation point offset's part along its span (outboard), which is how
        far inboard of its pivot it starts."""
        span_G = self._span_G(key)
        if index == 1:
            # The left Wing is given as its reflection.
            span_G[1] = -span_G[1]
        return float(built.rotation_point_offsets[index] @ span_G)

    def test_starts_at_the_membranes_inboard_edge(self) -> None:
        """Test that each Wing starts 10 mm inboard of its pivot, where its membrane
        does (the gap's limit is farther in), that its rotation point (its level root
        plus its offset) is its pivot, and that its first station's chord is the
        tab's."""
        built = mba.build_multibody_airplane(self.robot, self._aerodynamics())
        movement = built.airplane_movement()
        drive = self.robot.drives[0]
        center_y = float(built.symmetryPoint_G_Cg[1])
        for index, key in enumerate(("mirrored_wing", "wing")):
            with self.subTest(wing=key):
                self.assertAlmostEqual(
                    self._span_offset(built, index, key), self.INBOARD_M, places=6
                )
                pivot = _root_G(self.robot, drive.wing_root_sites[key])
                if index == 1:
                    pivot[1] = 2.0 * center_y - pivot[1]
                level_root = movement.wing_movements[index].base_wing.Ler_Gs_Cgs
                npt.assert_allclose(
                    level_root + built.rotation_point_offsets[index], pivot, atol=1e-6
                )
        # The tab's root chord: from its slanted edge (40 mm aft at the tab's inboard
        # edge, moving forward 4 mm per mm outboard) to the trailing edge, cut a
        # hundredth of a millimeter inside the edge.
        slanted_edge = 0.04 - 0.04 * 1e-5 / self.INBOARD_M
        npt.assert_allclose(
            built.airplane.wings[0].wing_cross_sections[0].chord,
            fixtures.PLATE_ROOT_CHORD_M - slanted_edge,
            atol=1e-6,
        )

    def test_a_larger_gap_stops_the_wing_short(self) -> None:
        """Test that a centerline gap larger than the tab leaves puts each Wing's root
        that far from the centerline: with 4 mm of the 10 mm tab left, the Wing starts 4
        mm inboard of its pivot."""
        built = mba.build_multibody_airplane(self.robot, self._aerodynamics())
        drive = self.robot.drives[0]
        root = _root_G(self.robot, drive.wing_root_sites["mirrored_wing"])
        center_y = float(built.symmetryPoint_G_Cg[1])
        # The pivot's distance from the centerline along the right wing's span.
        pivot_distance = abs((root[1] - center_y) / self._span_G("mirrored_wing")[1])
        short = mba.build_multibody_airplane(
            self.robot, self._aerodynamics(centerline_gap_m=pivot_distance - 0.004)
        )
        self.assertAlmostEqual(
            self._span_offset(short, 0, "mirrored_wing"), 0.004, places=6
        )

    def test_flaps_about_its_hinge(self) -> None:
        """Test that, built at each drive flap angle, each Wing's rotation point is on
        its robot wing's hinge and its leading edge root in its root frame's plane
        (RobotLoads' geometry check), and its movement takes the same rotation point and
        starts level."""
        aerodynamics = self._aerodynamics()
        built = mba.build_multibody_airplane(self.robot, aerodynamics)
        loads = _robot_loads.RobotLoads(self.robot, list(built.wing_bodies))
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        drive = self.robot.drives[0]
        for angle_rad in np.linspace(-np.pi, np.pi, 5, endpoint=False):
            with self.subTest(angle_deg=np.rad2deg(angle_rad)):
                flap = float(np.rad2deg(drive.joints.flap_angle_rad(float(angle_rad))))
                flapped = mba.build_multibody_airplane(
                    self.robot, aerodynamics, flap_angles_deg=[flap]
                )
                dynamics.set_state(
                    np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                    np.zeros(6),
                    [float(angle_rad)],
                    [0.0],
                )
                for index, wing in enumerate(flapped.airplane.wings):
                    T, rotation_point, flap_axis = _robot_loads.ptera_wing_root(
                        wing, flapped.rotation_point_offsets[index]
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        errors = loads.check_wing_geometry(
                            dynamics.data, index, T, rotation_point, flap_axis
                        )
                    self.assertLess(errors.rotation_point_distance_m, 1e-6)
                    self.assertLess(errors.ler_distance_m, 1e-6)
                    self.assertLess(errors.flap_axis_angle_deg, 1e-6)
        movement = built.airplane_movement()
        for index, wing_movement in enumerate(movement.wing_movements):
            npt.assert_allclose(
                wing_movement.rotationPointOffset_Gs_Ler,
                built.rotation_point_offsets[index],
            )
            npt.assert_allclose(wing_movement.base_wing.angles_Gs_to_Wn_ixyz, 0.0)

    def test_rejects_a_bad_gap(self) -> None:
        """Test that a centerline gap that isn't a positive number raises."""
        for gap in (0.0, -0.001, True, "5 mm"):
            with self.subTest(gap=gap):
                with self.assertRaises(ValueError):
                    mba.build_multibody_airplane(
                        self.robot, self._aerodynamics(centerline_gap_m=gap)
                    )


if __name__ == "__main__":
    unittest.main()
