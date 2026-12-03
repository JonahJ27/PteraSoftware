"""This module contains classes to test the RobotWorld class."""

import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import mujoco
import numpy as np

from pterasoftware import (
    _robot_dynamics,
    _robot_world,
    _transformations,
    robot_description,
)
from tests.unit.fixtures import robot_description_fixtures

# The map from Earth axes to MuJoCo's world axes, written here by hand: north stays,
# east becomes west, and down becomes up.
_R_PAS_E_TO_WORLD = np.diag([1.0, -1.0, -1.0])

# Standard gravity, down in Earth axes.
_GRAVITY_E = np.array([0.0, 0.0, 9.80665])


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Returns a random proper rotation matrix, from a random unit quaternion."""
    quat_wxyz = rng.normal(size=4)
    quat_wxyz /= np.linalg.norm(quat_wxyz)
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quat_wxyz)
    return matrix.reshape(3, 3)


class TestRobotWorld(unittest.TestCase):
    """This class contains methods for testing RobotWorld on a robot whose datum (its
    body axes) is turned against its base body and whose CAD assembly is placed and
    turned away from the CAD's origin, so the body axes, the base body's axes, and the
    world axes all differ."""

    robot: robot_description.RobotDescription
    world: _robot_world.RobotWorld

    @classmethod
    def setUpClass(cls) -> None:
        """Write and load the robot once."""
        folder = Path(tempfile.mkdtemp())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cls.robot = robot_description.RobotDescription(
                    robot_description_fixtures.write_robot_folder_fixture(
                        folder,
                        with_rotor=True,
                        with_wings=True,
                        sensors=robot_description_fixtures.SENSORS,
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
        cls.world = _robot_world.RobotWorld(cls.robot)

    def _state(
        self, seed: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns a random first Airplane state: CgP1's position (in Earth axes), the
        passive rotation from body axes to Earth axes, CgP1's velocity (in Earth axes),
        and the body axes' angular velocity (in body axes, rad/s)."""
        rng = np.random.default_rng(seed)
        return (
            rng.uniform(-5.0, 5.0, size=3),
            _random_rotation(rng),
            rng.uniform(-3.0, 3.0, size=3),
            rng.uniform(-10.0, 10.0, size=3),
        )

    def _dynamics(
        self, seed: int, crank_rate_rad: float = 0.0
    ) -> tuple[_robot_dynamics.RobotDynamics, tuple[np.ndarray, ...]]:
        """Returns a RobotDynamics set from a random state through the map, with the
        drive at its level angle, and the state."""
        state = self._state(seed)
        base_qpos, base_qvel = self.world.base_state(*state)
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        dynamics.set_state(
            base_qpos,
            base_qvel,
            [self.robot.drives[0].level_gearbox_crank_joint_angle_rad],
            [crank_rate_rad],
        )
        return dynamics, state

    def test_map_is_north_west_up(self) -> None:
        """Test that the map is diag(1, -1, -1), and that gravity down in Earth axes is
        down (-z) in world axes."""
        np.testing.assert_array_equal(self.world.R_pas_E_to_world, _R_PAS_E_TO_WORLD)
        np.testing.assert_array_equal(
            self.world.gravity_world(_GRAVITY_E), [0.0, 0.0, -9.80665]
        )
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        self.world.set_gravity(dynamics.model, _GRAVITY_E)
        np.testing.assert_array_equal(dynamics.model.opt.gravity, [0.0, 0.0, -9.80665])
        # The RobotDescription's own model keeps zero gravity.
        np.testing.assert_array_equal(self.robot.model.opt.gravity, np.zeros(3))

    def test_earth_state_inverts_base_state(self) -> None:
        """Test that earth_state gives back the state base_state was given, for random
        states."""
        for seed in range(10):
            with self.subTest(seed=seed):
                state = self._state(seed)
                back = self.world.earth_state(*self.world.base_state(*state))
                for given, returned in zip(state, back):
                    np.testing.assert_allclose(returned, given, atol=1e-12)

    def test_datum_is_placed_by_the_state(self) -> None:
        """Test that the datum's site (whose axes are the body axes, and which sits at
        cgP1_datum_datum's opposite from CgP1) is where the state puts it, in world
        axes: its axes are the body axes turned into Earth axes and then by the map, and
        its origin is CgP1 plus its offset turned the same way.

        With the body axes level (the identity), the datum's z axis (down) points along
        world -z.
        """
        for seed in range(5):
            with self.subTest(seed=seed):
                dynamics, (cgP1_E_Eo, R_pas_BP1_to_E, _, _) = self._dynamics(seed)
                data = dynamics.data
                site = dynamics.model.site("ptera_datum").id
                np.testing.assert_allclose(
                    data.site_xmat[site].reshape(3, 3),
                    _R_PAS_E_TO_WORLD @ R_pas_BP1_to_E,
                    atol=1e-12,
                )
                # The datum's origin relative to CgP1, in body axes (the datum's axes).
                datum_BP1_CgP1 = -self.robot.cgP1_datum_datum
                np.testing.assert_allclose(
                    data.site_xpos[site],
                    _R_PAS_E_TO_WORLD @ (cgP1_E_Eo + R_pas_BP1_to_E @ datum_BP1_CgP1),
                    atol=1e-12,
                )

        # Level and facing north: the datum's x axis (forward) is north, world +x; its y
        # axis (right) is east, world -y; and its z axis (down) is world -z.
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        base_qpos, base_qvel = self.world.base_state(
            np.zeros(3), np.eye(3), np.zeros(3), np.zeros(3)
        )
        dynamics.set_state(base_qpos, base_qvel, [0.0], [0.0])
        site = dynamics.model.site("ptera_datum").id
        np.testing.assert_allclose(
            dynamics.data.site_xmat[site].reshape(3, 3), _R_PAS_E_TO_WORLD, atol=1e-12
        )

    def test_yaw_pitch_and_roll_point_the_datum_as_worked_out_by_hand(self) -> None:
        """Test that a combined yaw, pitch, and roll, given as Ptera Software's body
        axes angles, points the datum's axes in world axes where they were worked out by
        hand, and that a roll rate spins the airframe about its forward axis.

        The random states check that the free joint agrees with the state's rotation,
        but their expected values go through that same rotation, so they can't catch a
        mistaken angle convention. Here: heading east (yaw 90 deg), nose up 30 deg, and
        right wing down 45 deg (angles_E_to_BP1_izyx of (45, 30, 90) deg, intrinsic z,
        then y', then x"). In Earth axes (north, east, down), forward is (0, cos 30,
        -sin 30), east and up. Right is (-cos 45, sin 30 sin 45, cos 30 sin 45), south
        (the right wing points south when heading east) and down (the right wing is
        down). Down is (sin 45, sin 30 cos 45, cos 30 cos 45). The map then negates each
        one's east and down components.
        """
        s30, c30 = 0.5, np.sqrt(3.0) / 2.0
        s45 = c45 = np.sqrt(0.5)
        forward_E = np.array([0.0, c30, -s30])
        right_E = np.array([-c45, s30 * s45, c30 * s45])
        down_E = np.array([s45, s30 * c45, c30 * c45])
        forward_world = np.array([0.0, -c30, s30])
        right_world = np.array([-c45, -s30 * s45, -c30 * s45])
        down_world = np.array([s45, -s30 * c45, -c30 * c45])

        # The body axes' orientation from the angles, as OperatingPoint builds it.
        T_pas_E_to_BP1 = _transformations.generate_rot_T(
            np.array([45.0, 30.0, 90.0]), passive=True, intrinsic=True, order="zyx"
        )
        R_pas_BP1_to_E = T_pas_E_to_BP1[:3, :3].T
        # The rotation's columns are the body axes in Earth axes: check them by hand
        # first, so the convention itself is pinned.
        np.testing.assert_allclose(
            R_pas_BP1_to_E, np.column_stack([forward_E, right_E, down_E]), atol=1e-12
        )

        # A pure roll rate (rad/s) about the body's forward axis.
        roll_rate = 2.0
        cgP1_E_Eo = np.array([1.0, -2.0, -3.0])
        base_qpos, base_qvel = self.world.base_state(
            cgP1_E_Eo, R_pas_BP1_to_E, np.zeros(3), np.array([roll_rate, 0.0, 0.0])
        )
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        dynamics.set_state(
            base_qpos,
            base_qvel,
            [self.robot.drives[0].level_gearbox_crank_joint_angle_rad],
            [0.0],
        )
        model, data = dynamics.model, dynamics.data
        site = model.site("ptera_datum").id
        # The datum's axes (the body axes) in world axes: the columns of its xmat.
        R_datum_to_world = data.site_xmat[site].reshape(3, 3)
        np.testing.assert_allclose(R_datum_to_world[:, 0], forward_world, atol=1e-12)
        np.testing.assert_allclose(R_datum_to_world[:, 1], right_world, atol=1e-12)
        np.testing.assert_allclose(R_datum_to_world[:, 2], down_world, atol=1e-12)
        # The airframe's angular velocity in world axes, from MuJoCo's own Jacobian: the
        # roll rate about the forward axis.
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        np.testing.assert_allclose(
            jacr @ data.qvel, roll_rate * forward_world, atol=1e-12
        )

    def test_velocities_match_mujocos_point_jacobians(self) -> None:
        """Test that CgP1's velocity and the airframe's angular velocity that MuJoCo
        computes from the free joint's qvel (through its own point Jacobian at CgP1) are
        the state's, turned into world axes."""
        for seed in range(5):
            with self.subTest(seed=seed):
                dynamics, state = self._dynamics(seed)
                cgP1_E_Eo, R_pas_BP1_to_E, velocity_E__E, omegasRad_BP1__E = state
                model, data = dynamics.model, dynamics.data
                base = model.body(self.robot.base_body).id
                jacp = np.zeros((3, model.nv))
                jacr = np.zeros((3, model.nv))
                mujoco.mj_jac(
                    model, data, jacp, jacr, _R_PAS_E_TO_WORLD @ cgP1_E_Eo, base
                )
                np.testing.assert_allclose(
                    jacp @ data.qvel, _R_PAS_E_TO_WORLD @ velocity_E__E, atol=1e-12
                )
                np.testing.assert_allclose(
                    jacr @ data.qvel,
                    _R_PAS_E_TO_WORLD @ R_pas_BP1_to_E @ omegasRad_BP1__E,
                    atol=1e-12,
                )

    def test_robot_falls_down_in_earth_axes(self) -> None:
        """Test that, with Earth gravity set through the map and the drive locked level
        (so the robot is one rigid body whose center of mass is CgP1), CgP1 falls at g
        down in Earth axes, and the orientation and angular velocity don't change."""
        dynamics, state = self._dynamics(seed=7)
        cgP1_E_Eo, R_pas_BP1_to_E, velocity_E__E, omegasRad_BP1__E = state
        # Start without spin, so gravity is the only thing that changes the state.
        base_qpos, base_qvel = self.world.base_state(
            cgP1_E_Eo, R_pas_BP1_to_E, velocity_E__E, np.zeros(3)
        )
        dynamics.set_state(
            base_qpos,
            base_qvel,
            [self.robot.drives[0].level_gearbox_crank_joint_angle_rad],
            [0.0],
        )
        self.world.set_gravity(dynamics.model, _GRAVITY_E)
        step_s, steps = 0.01, 20
        for _ in range(steps):
            dynamics.step_locked(step_s)
        duration_s = step_s * steps
        cgP1_end, R_end, velocity_end, omegas_end = self.world.earth_state(
            dynamics.base_qpos, dynamics.base_qvel
        )
        np.testing.assert_allclose(
            velocity_end, velocity_E__E + _GRAVITY_E * duration_s, atol=1e-10
        )
        np.testing.assert_allclose(
            cgP1_end,
            cgP1_E_Eo + velocity_E__E * duration_s + 0.5 * _GRAVITY_E * duration_s**2,
            atol=1e-10,
        )
        np.testing.assert_allclose(R_end, R_pas_BP1_to_E, atol=1e-12)
        np.testing.assert_allclose(omegas_end, np.zeros(3), atol=1e-12)

    def _held_sensors(self, seed: int) -> tuple[mujoco.MjData, tuple[np.ndarray, ...]]:
        """Returns the data with the robot set from a random state through the map, with
        Earth gravity, and its sensors computed with every acceleration zero, as if held
        (mj_inverse computes the sensors from the given accelerations)."""
        dynamics, state = self._dynamics(seed)
        model, data = dynamics.model, dynamics.data
        self.world.set_gravity(model, _GRAVITY_E)
        data.qacc[:] = 0.0
        mujoco.mj_inverse(model, data)
        return data, state

    def _sensor(self, name: str) -> robot_description.RobotSensor:
        """Returns the robot's sensor with this name."""
        return next(sensor for sensor in self.robot.sensors if sensor.name == name)

    def _R_pas_sensor_to_BP1(self, name: str) -> np.ndarray:
        """Returns the passive rotation from an airframe sensor's axes to the body axes,
        from its site at the reference pose (where world axes are body axes)."""
        model = self.robot.model
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        return np.array(data.site_xmat[model.site(name).id].reshape(3, 3))

    def test_held_imu_reads_gravity_up_and_the_state(self) -> None:
        """Test that the airframe IMU, held still with Earth gravity, reads the specific
        force pointing up (minus gravity, in its axes), reads the body axes' angular
        velocity turned into its axes, and gives its orientation in Earth axes; each
        expected value comes from the state and its placement, not the map."""
        imu = self._sensor("imu")
        R_pas_sensor_to_BP1 = self._R_pas_sensor_to_BP1("imu")
        for seed in range(5):
            with self.subTest(seed=seed):
                data, (_, R_pas_BP1_to_E, _, omegasRad_BP1__E) = self._held_sensors(
                    seed
                )
                readings = imu.readings(data)
                R_pas_sensor_to_E = R_pas_BP1_to_E @ R_pas_sensor_to_BP1
                np.testing.assert_allclose(
                    readings["accelerometer"],
                    R_pas_sensor_to_E.T @ -_GRAVITY_E,
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    readings["gyro"],
                    R_pas_sensor_to_BP1.T @ omegasRad_BP1__E,
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    self.world.imu_R_pas_sensor_to_E(readings),
                    R_pas_sensor_to_E,
                    atol=1e-12,
                )

    def test_gps_reads_its_place_and_velocity_in_earth_axes(self) -> None:
        """Test that the airframe GPS, mapped to Earth axes, reads CgP1 plus its offset
        from CgP1 (from the loader's report, in body axes) turned into Earth axes, and
        CgP1's velocity plus the angular velocity crossed with that offset."""
        gps = self._sensor("gps")
        gps_BP1_CgP1 = gps.sensorOrigin_datum_datum - self.robot.cgP1_datum_datum
        for seed in range(5):
            with self.subTest(seed=seed):
                data, state = self._held_sensors(seed)
                cgP1_E_Eo, R_pas_BP1_to_E, velocity_E__E, omegasRad_BP1__E = state
                position_E_Eo, gpsVelocity_E__E = self.world.gps_readings_E(
                    gps.readings(data)
                )
                np.testing.assert_allclose(
                    position_E_Eo,
                    cgP1_E_Eo + R_pas_BP1_to_E @ gps_BP1_CgP1,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    gpsVelocity_E__E,
                    velocity_E__E
                    + R_pas_BP1_to_E @ np.cross(omegasRad_BP1__E, gps_BP1_CgP1),
                    atol=1e-12,
                )

    def test_bad_inputs_raise(self) -> None:
        """Test that wrongly shaped, non finite, or non rotation inputs raise a
        ValueError."""
        good = self._state(seed=0)
        cases = [
            (np.zeros(2), good[1], good[2], good[3]),
            (good[0], np.eye(3) * 2.0, good[2], good[3]),
            (good[0], np.diag([1.0, 1.0, -1.0]), good[2], good[3]),
            (good[0], good[1], np.array([0.0, np.nan, 0.0]), good[3]),
            (good[0], good[1], good[2], np.zeros(4)),
        ]
        for index, case in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(ValueError):
                    self.world.base_state(*case)
        with self.assertRaises(ValueError):
            self.world.earth_state(np.zeros(6), np.zeros(6))
        with self.assertRaises(ValueError):
            self.world.gravity_world([0.0, 9.8])
        with self.assertRaises(ValueError):
            self.world.imu_R_pas_sensor_to_E({"framequat": np.zeros(3)})


class TestRobotWorldTurnedBase(unittest.TestCase):
    """This class contains methods for testing RobotWorld on a stand in robot whose base
    body is turned and moved at the reference pose (as a robot without a datum block can
    be), so the body axes aren't the base body's axes.

    The fixture robot can't be built that way: its linkage is read in the datum's axes,
    so its datum must line up with its airframe.
    """

    # CgP1 at the reference pose (in world axes, relative to the world origin).
    CGP1_WORLD_WORLDORIGIN = np.array([0.25, -0.05, 0.22])

    model: mujoco.MjModel
    world: _robot_world.RobotWorld

    @classmethod
    def setUpClass(cls) -> None:
        """Build the stand in robot: one free body turned and moved at the reference
        pose, with a site at CgP1 whose axes are the world axes there (the body axes),
        written in the body's frame by hand."""
        base_euler_deg = [30.0, -20.0, 50.0]
        base_pos = np.array([0.3, -0.1, 0.2])
        # The base's orientation at the reference pose (MJCF's default euler is
        # extrinsic xyz in degrees), from a compiled model with no site.
        bare = mujoco.MjModel.from_xml_string(
            f'<mujoco><worldbody><body name="base" pos="0 0 0" '
            f'euler="{base_euler_deg[0]} {base_euler_deg[1]} {base_euler_deg[2]}">'
            '<freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
            "</body></worldbody></mujoco>"
        )
        bare_data = mujoco.MjData(bare)
        mujoco.mj_kinematics(bare, bare_data)
        R_pas_base_to_world = bare_data.xmat[1].reshape(3, 3)
        # The site: at CgP1, with the world's axes, in the base body's frame.
        site_pos = R_pas_base_to_world.T @ (cls.CGP1_WORLD_WORLDORIGIN - base_pos)
        site_quat = np.zeros(4)
        mujoco.mju_mat2Quat(
            site_quat, np.ascontiguousarray(R_pas_base_to_world.T).ravel()
        )
        cls.model = mujoco.MjModel.from_xml_string(
            f'<mujoco><worldbody><body name="base" '
            f'pos="{" ".join(map(str, base_pos))}" '
            f'euler="{base_euler_deg[0]} {base_euler_deg[1]} {base_euler_deg[2]}">'
            '<freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
            f'<site name="body_axes" pos="{" ".join(f"{v:.17g}" for v in site_pos)}" '
            f'quat="{" ".join(f"{v:.17g}" for v in site_quat)}"/>'
            "</body></worldbody></mujoco>"
        )
        stand_in = type(
            "StandInRobot",
            (),
            {
                "model": cls.model,
                "base_body": "base",
                "cgP1_world_worldOrigin": cls.CGP1_WORLD_WORLDORIGIN,
            },
        )()
        cls.world = _robot_world.RobotWorld(stand_in)

    def test_site_has_the_body_axes_at_the_reference_pose(self) -> None:
        """Test the stand in itself: at the reference pose the site is at CgP1 with the
        world's axes."""
        data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, data)
        site = self.model.site("body_axes").id
        np.testing.assert_allclose(
            data.site_xpos[site], self.CGP1_WORLD_WORLDORIGIN, atol=1e-12
        )
        np.testing.assert_allclose(data.site_xmat[site], np.eye(3).ravel(), atol=1e-9)

    def test_state_places_and_moves_the_body_axes(self) -> None:
        """Test that the free joint state from base_state puts the site (CgP1, with the
        body axes) where the state says, in world axes, and that MuJoCo's point
        Jacobians there give the state's velocity and angular velocity."""
        model = self.model
        site = model.site("body_axes").id
        rng = np.random.default_rng(11)
        for _ in range(5):
            cgP1_E_Eo = rng.uniform(-5.0, 5.0, size=3)
            R_pas_BP1_to_E = _random_rotation(rng)
            velocity_E__E = rng.uniform(-3.0, 3.0, size=3)
            omegasRad_BP1__E = rng.uniform(-10.0, 10.0, size=3)
            base_qpos, base_qvel = self.world.base_state(
                cgP1_E_Eo, R_pas_BP1_to_E, velocity_E__E, omegasRad_BP1__E
            )
            data = mujoco.MjData(model)
            data.qpos[:] = base_qpos
            data.qvel[:] = base_qvel
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            np.testing.assert_allclose(
                data.site_xpos[site], _R_PAS_E_TO_WORLD @ cgP1_E_Eo, atol=1e-9
            )
            np.testing.assert_allclose(
                data.site_xmat[site].reshape(3, 3),
                _R_PAS_E_TO_WORLD @ R_pas_BP1_to_E,
                atol=1e-9,
            )
            jacp = np.zeros((3, model.nv))
            jacr = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jacp, jacr, site)
            np.testing.assert_allclose(
                jacp @ data.qvel, _R_PAS_E_TO_WORLD @ velocity_E__E, atol=1e-9
            )
            np.testing.assert_allclose(
                jacr @ data.qvel,
                _R_PAS_E_TO_WORLD @ R_pas_BP1_to_E @ omegasRad_BP1__E,
                atol=1e-9,
            )
            back = self.world.earth_state(base_qpos, base_qvel)
            for given, returned in zip(
                (cgP1_E_Eo, R_pas_BP1_to_E, velocity_E__E, omegasRad_BP1__E), back
            ):
                np.testing.assert_allclose(returned, given, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
