"""This module contains classes to test the RobotLoads class."""

import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

import pterasoftware as ps
from pterasoftware import (
    _robot_dynamics,
    _robot_loads,
    _transformations,
    robot_description,
)
from tests.unit.fixtures import (
    geometry_fixtures,
    robot_description_fixtures,
    robot_flap_drives_fixtures,
)

# The passive rotation from geometry axes to body axes, written here by hand: x and z
# flip (aft to forward and up to down).
_R_PAS_G_TO_B = np.diag([-1.0, 1.0, -1.0])


def _load(overlay_path: Path) -> robot_description.RobotDescription:
    """Loads a robot folder, keeping its reports' warnings quiet."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return robot_description.RobotDescription(overlay_path)


def _posed_dynamics(
    robot: robot_description.RobotDescription, seed: int
) -> _robot_dynamics.RobotDynamics:
    """Returns a RobotDynamics posed away from the reference pose: the base moved and
    turned by a random rotation, and each drive's gearbox crank at a random angle."""
    rng = np.random.default_rng(seed)
    quat_wxyz = rng.normal(size=4)
    quat_wxyz /= np.linalg.norm(quat_wxyz)
    dynamics = _robot_dynamics.RobotDynamics(robot)
    dynamics.set_state(
        np.concatenate([rng.uniform(-0.5, 0.5, size=3), quat_wxyz]),
        np.zeros(6),
        rng.uniform(-np.pi, np.pi, size=len(robot.drives)),
        np.zeros(len(robot.drives)),
    )
    return dynamics


class _TwoDriveRobotTestCase(unittest.TestCase):
    """A TestCase with the two drive fixture robot (a drive per side) loaded fresh for
    each test, posed away from the reference pose."""

    folder: Path
    robot: robot_description.RobotDescription
    dynamics: _robot_dynamics.RobotDynamics
    data: mujoco.MjData

    def setUp(self) -> None:
        """Write and load the robot, and pose it."""
        self.folder = Path(tempfile.mkdtemp())
        self.robot = _load(
            robot_flap_drives_fixtures.write_sided_robot_folder_fixture(
                self.folder, ("left", "right")
            )
        )
        self.dynamics = _posed_dynamics(self.robot, seed=3)
        self.data = self.dynamics.data

    def tearDown(self) -> None:
        """Remove the temporary folder."""
        shutil.rmtree(self.folder, ignore_errors=True)


class TestRobotLoadsWrenches(_TwoDriveRobotTestCase):
    """This class contains methods for testing the body wrenches."""

    # Five Wings: one on each wing's hinge body, one on the airframe, a second one on
    # the left wing's hinge body (a body's Wings' loads add), and one on the right
    # wing's membrane body. The membrane's center of mass is off its body's origin, so a
    # moment taken about the origin instead would show.
    WING_BODIES = ("wing_left", "wing_right", None, "wing_left", "wing_membrane_right")

    def _random_loads(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns random Wing forces (N) and moments about CgP1 (N*m), in geometry
        axes."""
        rng = np.random.default_rng(seed)
        count = len(self.WING_BODIES)
        return rng.normal(size=(count, 3)), rng.normal(size=(count, 3))

    def _cgP1_and_rotation_by_hand(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns CgP1's place (in world axes, relative to the world origin) and the
        passive rotation from geometry axes to world axes, found by hand: the fixture's
        airframe is at the world origin with the world's axes at the reference pose, so
        its body axes are its own axes, and CgP1 is fixed on it."""
        base_id = self.robot.model.body("airframe").id
        R_pas_base_to_world = self.data.xmat[base_id].reshape(3, 3)
        cgP1_world_worldOrigin = (
            self.data.xpos[base_id]
            + R_pas_base_to_world @ self.robot.cgP1_world_worldOrigin
        )
        return cgP1_world_worldOrigin, R_pas_base_to_world @ _R_PAS_G_TO_B

    def test_generalized_forces_match_the_loads_at_cgP1(self) -> None:
        """Test that the body wrenches, applied as MuJoCo applies xfrc_applied (at each
        body's center of mass, in world axes), give the same generalized forces as each
        Wing's force and moment applied at CgP1 to its body with mj_applyFT."""
        loads = _robot_loads.RobotLoads(self.robot, self.WING_BODIES)
        stackWingForces_GP1, stackWingMoments_GP1_CgP1 = self._random_loads(seed=7)
        wrenches = loads.body_wrenches(
            self.data, stackWingForces_GP1, stackWingMoments_GP1_CgP1
        )
        model = self.robot.model
        self.assertEqual(
            set(wrenches),
            {"wing_left", "wing_right", "airframe", "wing_membrane_right"},
        )

        # Ours: the wrenches turned into world axes by each body's orientation, as
        # RobotDynamics does, and MuJoCo's smooth forces at rest with no gravity, which
        # are then the xfrc_applied's generalized forces alone.
        ours = mujoco.MjData(model)
        ours.qpos[:] = self.data.qpos
        for name, (force_body, moment_body) in wrenches.items():
            body_id = model.body(name).id
            R_pas_body_to_world = self.data.xmat[body_id].reshape(3, 3)
            ours.xfrc_applied[body_id, :3] = R_pas_body_to_world @ force_body
            ours.xfrc_applied[body_id, 3:] = R_pas_body_to_world @ moment_body
        mujoco.mj_forward(model, ours)

        # The oracle: each Wing's force and moment, turned into world axes by hand,
        # applied at CgP1's place to its body.
        cgP1_world_worldOrigin, R_pas_GP1_to_world = self._cgP1_and_rotation_by_hand()
        oracle = np.zeros(model.nv)
        for body_name, forces_GP1, moments_GP1_CgP1 in zip(
            self.WING_BODIES, stackWingForces_GP1, stackWingMoments_GP1_CgP1
        ):
            body_id = model.body(body_name or "airframe").id
            mujoco.mj_applyFT(
                model,
                self.data,
                R_pas_GP1_to_world @ forces_GP1,
                R_pas_GP1_to_world @ moments_GP1_CgP1,
                cgP1_world_worldOrigin,
                body_id,
                oracle,
            )
        np.testing.assert_allclose(ours.qfrc_smooth, oracle, rtol=0.0, atol=1e-13)

    def test_totals_shift_back_to_the_airplanes(self) -> None:
        """Test that the bodies' forces sum to the Wings' total force, and their moments
        moved back to CgP1 sum to the Wings' total moment about it."""
        loads = _robot_loads.RobotLoads(self.robot, self.WING_BODIES)
        stackWingForces_GP1, stackWingMoments_GP1_CgP1 = self._random_loads(seed=11)
        wrenches = loads.body_wrenches(
            self.data, stackWingForces_GP1, stackWingMoments_GP1_CgP1
        )
        cgP1_world_worldOrigin, R_pas_GP1_to_world = self._cgP1_and_rotation_by_hand()
        force_world = np.zeros(3)
        moment_world = np.zeros(3)
        for name, (force_body, moment_body) in wrenches.items():
            body_id = self.robot.model.body(name).id
            R_pas_body_to_world = self.data.xmat[body_id].reshape(3, 3)
            bodyCom_world_cgP1 = self.data.xipos[body_id] - cgP1_world_worldOrigin
            force_world += R_pas_body_to_world @ force_body
            moment_world += R_pas_body_to_world @ moment_body + np.cross(
                bodyCom_world_cgP1, R_pas_body_to_world @ force_body
            )
        np.testing.assert_allclose(
            force_world,
            R_pas_GP1_to_world @ stackWingForces_GP1.sum(axis=0),
            atol=1e-14,
        )
        np.testing.assert_allclose(
            moment_world,
            R_pas_GP1_to_world @ stackWingMoments_GP1_CgP1.sum(axis=0),
            atol=1e-14,
        )

    def test_engine_takes_the_wrenches(self) -> None:
        """Test that RobotDynamics, given the wrenches, applies the same xfrc_applied as
        the test above, so its accelerations come from these loads."""
        loads = _robot_loads.RobotLoads(self.robot, self.WING_BODIES)
        stackWingForces_GP1, stackWingMoments_GP1_CgP1 = self._random_loads(seed=13)
        wrenches = loads.body_wrenches(
            self.data, stackWingForces_GP1, stackWingMoments_GP1_CgP1
        )
        self.dynamics.set_body_wrenches(wrenches)
        # set_state evaluates at the state, which applies the wrenches.
        self.dynamics.set_state(
            self.dynamics.base_qpos,
            self.dynamics.base_qvel,
            self.dynamics.gearbox_crank_joint_angles_rad,
            self.dynamics.gearbox_crank_joint_rates_rad,
        )
        model = self.robot.model
        for name, (force_body, moment_body) in wrenches.items():
            body_id = model.body(name).id
            R_pas_body_to_world = self.data.xmat[body_id].reshape(3, 3)
            np.testing.assert_allclose(
                self.data.xfrc_applied[body_id],
                np.concatenate(
                    [
                        R_pas_body_to_world @ force_body,
                        R_pas_body_to_world @ moment_body,
                    ]
                ),
                atol=1e-15,
            )

    def test_bad_inputs_raise(self) -> None:
        """Test that a body the model doesn't have, or loads of the wrong shape, raise a
        ValueError."""
        with self.assertRaises(ValueError):
            _robot_loads.RobotLoads(self.robot, ["no_such_body"])
        loads = _robot_loads.RobotLoads(self.robot, self.WING_BODIES)
        for shape in ((3, 3), (4, 2), (4,)):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    loads.body_wrenches(self.data, np.zeros(shape), np.zeros(shape))


class TestRobotLoadsAxes(unittest.TestCase):
    """This class contains methods for testing the axes and CgP1 at a pose, on a robot
    whose datum is turned against its base body and whose CAD assembly is placed away
    from the CAD's origin."""

    def test_body_axes_are_the_datums_and_cgP1_rides_the_airframe(self) -> None:
        """Test that, at a pose away from the reference pose, the geometry axes are the
        datum's axes (its site's) turned 180 deg about y, and CgP1 stays where the datum
        puts it."""
        folder = Path(tempfile.mkdtemp())
        try:
            robot = _load(
                robot_description_fixtures.write_robot_folder_fixture(
                    folder,
                    with_wings=True,
                    with_datum_part=True,
                    datum_part_euler_deg=[0.0, 0.0, 90.0],
                    cad_placement=([0.5, -0.2, 0.1], [20.0, -35.0, 60.0]),
                    overlay_changes={
                        "datum": {
                            "body": "datum_part",
                            "offset_m": [0.002, -0.001, 0.003],
                            "angles_izyx_deg": [0.0, 0.0, -90.0],
                        }
                    },
                )
            )
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        data = _posed_dynamics(robot, seed=5).data
        loads = _robot_loads.RobotLoads(robot, [None])

        # The datum's axes and origin now, from its site.
        datum_id = robot.model.site("ptera_datum").id
        R_pas_datum_to_world = data.site_xmat[datum_id].reshape(3, 3)
        np.testing.assert_allclose(
            loads.R_pas_GP1_to_world(data),
            R_pas_datum_to_world @ _R_PAS_G_TO_B,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            loads.cgP1_world_worldOrigin(data),
            data.site_xpos[datum_id] + R_pas_datum_to_world @ robot.cgP1_datum_datum,
            atol=1e-14,
        )
        # A point's place relative to CgP1, in geometry axes.
        point_world_worldOrigin = np.array([0.1, 0.2, -0.3])
        np.testing.assert_allclose(
            loads.point_GP1_CgP1(data, point_world_worldOrigin),
            _R_PAS_G_TO_B
            @ R_pas_datum_to_world.T
            @ (point_world_worldOrigin - loads.cgP1_world_worldOrigin(data)),
            atol=1e-14,
        )

    def test_body_axes_ride_a_base_body_turned_at_the_reference_pose(self) -> None:
        """Test that the body axes are the world axes at the reference pose carried by
        the base body, not the base body's own axes, on a stand in robot whose base body
        is turned there (as the FAAV's carbon frame is): turning the base by a known
        rotation turns the geometry axes by the same rotation."""
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="base" pos="0.3 -0.1 0.2" '
            'euler="30 -20 50"><freejoint/>'
            '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
            "</body></worldbody></mujoco>"
        )
        cgP1_world_worldOrigin = np.array([0.25, -0.05, 0.22])
        stand_in = type(
            "StandInRobot",
            (),
            {
                "model": model,
                "base_body": "base",
                "drives": (),
                "cgP1_world_worldOrigin": cgP1_world_worldOrigin,
            },
        )()
        loads = _robot_loads.RobotLoads(stand_in, [None])

        # At the reference pose, the geometry axes are FRD's flipped, whatever the base
        # body's own axes, and CgP1 is the given point.
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(
            loads.R_pas_GP1_to_world(data), _R_PAS_G_TO_B, atol=1e-15
        )
        np.testing.assert_allclose(
            loads.cgP1_world_worldOrigin(data), cgP1_world_worldOrigin, atol=1e-15
        )

        # Turn the base by a known rotation (in world axes, about the world origin) and
        # move it, so the geometry axes and CgP1 turn and move with it.
        turn_wxyz = np.array([0.8, 0.2, -0.4, 0.4])
        turn_wxyz /= np.linalg.norm(turn_wxyz)
        turn_flat = np.zeros(9)
        mujoco.mju_quat2Mat(turn_flat, turn_wxyz)
        turn = turn_flat.reshape(3, 3)
        shift = np.array([1.0, -2.0, 0.5])
        quat_wxyz = np.zeros(4)
        mujoco.mju_mulQuat(quat_wxyz, turn_wxyz, data.qpos[3:7].copy())
        data.qpos[:3] = turn @ data.qpos[:3] + shift
        data.qpos[3:7] = quat_wxyz
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(
            loads.R_pas_GP1_to_world(data), turn @ _R_PAS_G_TO_B, atol=1e-14
        )
        np.testing.assert_allclose(
            loads.cgP1_world_worldOrigin(data),
            turn @ cgP1_world_worldOrigin + shift,
            atol=1e-14,
        )


class TestRobotLoadsGeometryCheck(_TwoDriveRobotTestCase):
    """This class contains methods for testing the geometry check, with Wing poses built
    from the robot's own wings and then moved by known amounts."""

    WING_BODIES = ("wing_left", "wing_right", None)

    def _matching_wing(
        self, loads: _robot_loads.RobotLoads, wing_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns a Wing pose that matches the robot's wing exactly: the root frame's
        origin and axes (with the wing axes' z axis completing them as the Wing's own
        would, up), the hinge's anchor as the rotation point, and the hinge's axis as
        the flap axis, all in geometry axes, relative to CgP1."""
        model, data = self.robot.model, self.data
        R_pas_GP1_to_world = loads.R_pas_GP1_to_world(data)
        side = ("left", "right")[wing_index]
        site_id = model.site(f"ptera_{side}_flap_wing_root").id
        R_pas_root_to_world = data.site_xmat[site_id].reshape(3, 3)
        xAxis_GP1 = R_pas_GP1_to_world.T @ R_pas_root_to_world[:, 0]
        yAxis_GP1 = R_pas_GP1_to_world.T @ R_pas_root_to_world[:, 1]
        T_pas_Wn_Ler_to_GP1_CgP1 = np.eye(4)
        T_pas_Wn_Ler_to_GP1_CgP1[:3, 0] = xAxis_GP1
        T_pas_Wn_Ler_to_GP1_CgP1[:3, 1] = yAxis_GP1
        T_pas_Wn_Ler_to_GP1_CgP1[:3, 2] = np.cross(xAxis_GP1, yAxis_GP1)
        T_pas_Wn_Ler_to_GP1_CgP1[:3, 3] = loads.point_GP1_CgP1(
            data, data.site_xpos[site_id]
        )
        hinge_id = model.joint(f"wing_hinge_{side}").id
        rotationPoint_GP1_CgP1 = loads.point_GP1_CgP1(data, data.xanchor[hinge_id])
        flapAxis_GP1 = R_pas_GP1_to_world.T @ data.xaxis[hinge_id]
        return T_pas_Wn_Ler_to_GP1_CgP1, rotationPoint_GP1_CgP1, flapAxis_GP1

    def test_matching_wings_have_no_errors_and_no_warning(self) -> None:
        """Test that Wings matching the robot's wings give errors at round off and no
        warning, on both sides."""
        loads = _robot_loads.RobotLoads(self.robot, self.WING_BODIES)
        for wing_index in (0, 1):
            with self.subTest(wing_index=wing_index):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    errors = loads.check_wing_geometry(
                        self.data, wing_index, *self._matching_wing(loads, wing_index)
                    )
                self.assertLess(max(errors), 1e-12)

    def test_planted_errors_are_measured(self) -> None:
        """Test that each planted error is measured at its size: the leading edge root
        moved 2 mm off the root frame's plane (and 50 mm along its x axis and 30 mm
        along its y axis, in the plane, which isn't an error), the wing axes turned 1
        deg about their z axis, the rotation point moved 3 mm off the hinge (and 5 mm
        along it, which isn't an error), and the flap axis turned 2 deg (and reversed,
        which isn't an error)."""
        loads = _robot_loads.RobotLoads(self.robot, self.WING_BODIES)
        T, rotationPoint_GP1_CgP1, flapAxis_GP1 = self._matching_wing(loads, 0)
        # A unit vector perpendicular to the flap axis.
        sideways_GP1 = np.cross(flapAxis_GP1, [0.0, 0.0, 1.0])
        sideways_GP1 /= np.linalg.norm(sideways_GP1)
        # The matching Wing's x and y axes are the root frame's, in geometry axes, and
        # the plane's unit normal.
        xAxisRoot_GP1 = T[:3, 0] / np.linalg.norm(T[:3, 0])
        yAxisRoot_GP1 = T[:3, 1] / np.linalg.norm(T[:3, 1])
        normalRoot_GP1 = np.cross(xAxisRoot_GP1, yAxisRoot_GP1)
        normalRoot_GP1 /= np.linalg.norm(normalRoot_GP1)

        moved = T.copy()
        moved[:3, 3] += (
            0.002 * normalRoot_GP1 + 0.05 * xAxisRoot_GP1 + 0.03 * yAxisRoot_GP1
        )
        errors = loads.wing_geometry_errors(
            self.data, 0, moved, rotationPoint_GP1_CgP1, flapAxis_GP1
        )
        self.assertAlmostEqual(errors.ler_distance_m, 0.002, places=12)

        # The wing axes turned 1 deg about their own z axis.
        turned = T.copy()
        turn = _transformations.generate_rot_T(
            np.array([0.0, 0.0, 1.0]), passive=False, intrinsic=False, order="xyz"
        )[:3, :3]
        turned[:3, :3] = T[:3, :3] @ turn
        errors = loads.wing_geometry_errors(
            self.data, 0, turned, rotationPoint_GP1_CgP1, flapAxis_GP1
        )
        self.assertAlmostEqual(errors.x_axis_angle_deg, 1.0, places=9)
        self.assertAlmostEqual(errors.y_axis_angle_deg, 1.0, places=9)

        point = rotationPoint_GP1_CgP1 + 0.003 * sideways_GP1 + 0.005 * flapAxis_GP1
        errors = loads.wing_geometry_errors(self.data, 0, T, point, flapAxis_GP1)
        self.assertAlmostEqual(errors.rotation_point_distance_m, 0.003, places=12)

        # The flap axis turned 2 deg toward the sideways direction, and reversed.
        angle_rad = np.deg2rad(2.0)
        tilted_GP1 = np.cos(angle_rad) * flapAxis_GP1 + np.sin(angle_rad) * sideways_GP1
        errors = loads.wing_geometry_errors(
            self.data, 0, T, rotationPoint_GP1_CgP1, tilted_GP1
        )
        self.assertAlmostEqual(errors.flap_axis_angle_deg, 2.0, places=9)
        errors = loads.wing_geometry_errors(
            self.data, 0, T, rotationPoint_GP1_CgP1, -flapAxis_GP1
        )
        self.assertLess(errors.flap_axis_angle_deg, 1e-9)

    def test_warns_only_over_the_tolerances(self) -> None:
        """Test that a 0.9 mm or 0.4 deg error passes quietly, and a 1.1 mm or 0.6 deg
        error warns with the numbers."""
        loads = _robot_loads.RobotLoads(self.robot, self.WING_BODIES)
        T, rotationPoint_GP1_CgP1, flapAxis_GP1 = self._matching_wing(loads, 1)
        sideways_GP1 = np.cross(flapAxis_GP1, [0.0, 0.0, 1.0])
        sideways_GP1 /= np.linalg.norm(sideways_GP1)

        def tilted(angle_deg: float) -> np.ndarray:
            angle_rad = np.deg2rad(angle_deg)
            return np.asarray(
                np.cos(angle_rad) * flapAxis_GP1 + np.sin(angle_rad) * sideways_GP1
            )

        quiet: list[tuple[Any, ...]] = [
            (T, rotationPoint_GP1_CgP1 + 0.0009 * sideways_GP1, flapAxis_GP1),
            (T, rotationPoint_GP1_CgP1, tilted(0.4)),
        ]
        loud: list[tuple[Any, ...]] = [
            (T, rotationPoint_GP1_CgP1 + 0.0011 * sideways_GP1, flapAxis_GP1),
            (T, rotationPoint_GP1_CgP1, tilted(0.6)),
        ]
        for arguments in quiet:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                loads.check_wing_geometry(self.data, 1, *arguments)
        for arguments in loud:
            with self.assertWarnsRegex(UserWarning, "doesn't match the robot's wing"):
                loads.check_wing_geometry(self.data, 1, *arguments)

    def test_wing_off_the_drives_raises(self) -> None:
        """Test that checking a Wing on the airframe (no root frame or hinge) raises a
        ValueError."""
        loads = _robot_loads.RobotLoads(self.robot, self.WING_BODIES)
        with self.assertRaises(ValueError):
            loads.wing_geometry_errors(self.data, 2, np.eye(4), np.zeros(3), np.ones(3))


class TestPteraWingRoot(unittest.TestCase):
    """This class contains methods for testing ptera_wing_root on a built Airplane's
    Wings: a type 5 Wing split into a Wing and its mirror only reflection."""

    def test_pose_rotation_point_and_flap_axis(self) -> None:
        """Test that each Wing's transformation is its own, its rotation point is its
        offset from its leading edge root in its wing axes, and its flap axis is the
        geometry axes' x axis, reflected about the symmetry plane for the mirror only
        Wing.

        The symmetry plane's normal, (0.6, 0.8, 0.0), has an x component, so the
        reflection turns the x axis to (0.28, -0.96, 0.0).
        """
        root = geometry_fixtures.make_root_wing_cross_section_fixture()
        root.control_surface_symmetry_type = "symmetric"
        tip = (
            geometry_fixtures.make_tip_wing_cross_section_with_control_surface_fixture()
        )
        wing = ps.geometry.wing.Wing(
            wing_cross_sections=[root, tip],
            Ler_Gs_Cgs=[1.0, 0.0, 0.5],
            angles_Gs_to_Wn_ixyz=[0.0, 5.0, 0.0],
            symmetric=True,
            mirror_only=False,
            symmetryNormal_G=[0.6, 0.8, 0.0],
            symmetryPoint_G_Cg=[0.5, 0.0, 0.0],
            num_chordwise_panels=2,
        )
        airplane = ps.geometry.airplane.Airplane(
            wings=[wing], Cg_GP1_CgP1=[0.0, 0.0, 0.0], weight=10.0
        )
        self.assertEqual([w.mirror_only for w in airplane.wings], [False, True])
        offset = np.array([0.01, -0.02, 0.03])
        for built in airplane.wings:
            with self.subTest(mirror_only=built.mirror_only):
                T, rotationPoint_GP1_CgP1, flapAxis_GP1 = _robot_loads.ptera_wing_root(
                    built, offset
                )
                np.testing.assert_array_equal(T, built.T_pas_Wn_Ler_to_G_Cg)
                np.testing.assert_allclose(
                    rotationPoint_GP1_CgP1, T[:3, :3] @ offset + T[:3, 3], atol=1e-15
                )
                expected_GP1 = (
                    np.array([0.28, -0.96, 0.0])
                    if built.mirror_only
                    else np.array([1.0, 0.0, 0.0])
                )
                np.testing.assert_allclose(flapAxis_GP1, expected_GP1, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
