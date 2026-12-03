"""Contains the RobotWorld class, which maps a RobotDescription's state between Ptera
Software's Earth axes and MuJoCo's world axes during a run.

It exists because MuJoCo's world axes, during a run, are their own stated axis system,
not Ptera Software's Earth axes: x north, y west, and z up, so MuJoCo's viewer, floor
plane, and default gravity see z up. Ptera Software's Earth axes are x north, y east,
and z down, so the world axes are the Earth axes turned 180 deg about north, and the
passive rotation from Earth axes to world axes is diag(1, -1, -1), which is its own
inverse. The world origin is the Earth origin. Every quantity given in world axes
crosses this map, explicitly, here and nowhere else: the base's free joint position,
linear velocity, and orientation, gravity, and the GPS's and the IMU's orientation
readings. Quantities in a body's or a sensor's own axes don't: the free joint's angular
velocity, the IMU's gyro and accelerometer, and the joint angles.

This is the robot model's path only. MuJoCoModel, the one body free flight model, still
defines MuJoCo's world axes as the Earth axes.

The robot's place. RobotDescription leaves the robot in its reference pose, where
MuJoCo's world axes are the CAD's (or the datum's) FRD axes, which are the first
Airplane's body axes there. So the body axes are fixed in the base body (the rotation
between them is the base's world orientation at the reference pose, the identity with a
datum block, since the loader then makes the base body's own frame the datum's), and
CgP1 is a fixed point on it. A run gives the first Airplane's state as Ptera Software
keeps it: CgP1's position (in Earth axes, relative to the Earth origin), the passive
rotation from its body axes to Earth axes, CgP1's velocity (in Earth axes, observed from
the Earth frame), and its body axes' angular velocity (in its body axes, observed from
the Earth frame). base_state turns these into the base's free joint qpos and qvel, and
earth_state turns them back.

The free joint. MuJoCo's free joint position is the base body's origin (in world axes,
relative to the world origin), its quaternion is the base body's orientation (its matrix
is the base's xmat, the passive rotation from the base's axes to world axes), its linear
velocity is the base body's origin's velocity (in world axes, observed from the world
frame), and its angular velocity is in the base body's own axes. With a datum block
these are the datum's origin and the body axes. The base body's origin isn't CgP1, so
the two velocities differ by the angular velocity crossed with the offset between them.

The informal IDs (see docs/MUJOCO_CONVENTIONS.md): world and worldOrigin (MuJoCo's world
axes and origin; during a run the world axes are those above, and at the reference pose
the robot's body axes are them), and base and baseOrigin (the base body's axes and
origin).
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np

from . import robot_description as robot_description_mod

# The passive rotation from Earth axes (north, east, down) to MuJoCo's world axes during
# a run (north, west, up): the y and z axes flip, which is a 180 deg rotation about
# north. It is its own inverse and its own transpose.
_R_pas_E_to_world = np.diag(np.array([1.0, -1.0, -1.0], dtype=float))
_R_pas_E_to_world.flags.writeable = False


def body_axes_on_base(
    robot: robot_description_mod.RobotDescription,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns how the first Airplane's body axes and CgP1 sit on a RobotDescription's
    base body.

    It exists so that RobotWorld and RobotLoads take the body axes and CgP1 from one
    place. At the reference pose, MuJoCo's world axes are the robot's body axes (FRD),
    so the passive rotation from the body axes to the base's axes is the base's world to
    base rotation there (the transpose of its xmat), and CgP1's place on the base is
    RobotDescription's CgP1 turned into the base's axes. Both are fixed: the body axes
    and CgP1 move with the airframe.

    :param robot: The RobotDescription.
    :return: A tuple of the passive rotation matrix from the first Airplane's body axes
        to the base body's axes ((3, 3)), and CgP1's position (in the base body's axes,
        relative to the base body's origin, (3,), in meters).
    """
    model = robot.model
    base_id = int(model.body(robot.base_body).id)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    # The base's orientation and origin at the reference pose (the passive rotation from
    # the base's axes to world axes, and its origin in world axes).
    R_pas_base_to_world_reference = data.xmat[base_id].reshape(3, 3).copy()
    baseOrigin_world_worldOrigin = data.xpos[base_id].copy()
    # The body axes are the world axes at the reference pose, so the passive rotation
    # from them to the base's axes is the transpose of the base's xmat there.
    R_pas_BP1_to_base = np.array(R_pas_base_to_world_reference.T, dtype=float)
    # CgP1 relative to the base body's origin, turned into the base body's axes (each
    # world vector turned by the transpose of the base's xmat).
    cgP1_base_baseOrigin = np.asarray(
        R_pas_base_to_world_reference.T
        @ (robot.cgP1_world_worldOrigin - baseOrigin_world_worldOrigin),
        dtype=float,
    )
    return R_pas_BP1_to_base, cgP1_base_baseOrigin


def _vector3(value: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    """Returns a (3,) array of finite floats, or raises a ValueError naming it."""
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a (3,) array of finite numbers.")
    return array


def _rotation(value: np.ndarray | Sequence[Sequence[float]], name: str) -> np.ndarray:
    """Returns a (3, 3) proper rotation matrix of floats, or raises a ValueError naming
    it."""
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (3, 3)
        or not np.all(np.isfinite(matrix))
        or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-9)
        or np.linalg.det(matrix) < 0.0
    ):
        raise ValueError(f"{name} must be a (3, 3) proper rotation matrix.")
    return matrix


class RobotWorld:
    """A class used to map a RobotDescription's state between Ptera Software's Earth
    axes and MuJoCo's world axes during a run (x north, y west, z up).

    See this module's docstring for the map.
    """

    __slots__ = (
        "_robot",
        "_R_pas_BP1_to_base",
        "_cgP1_base_baseOrigin",
    )

    def __init__(self, robot: robot_description_mod.RobotDescription) -> None:
        """The initialization method.

        :param robot: The RobotDescription whose state to map.
        :return: None
        """
        R_pas_BP1_to_base, cgP1_base_baseOrigin = body_axes_on_base(robot)
        self._robot = robot
        self._R_pas_BP1_to_base = R_pas_BP1_to_base
        self._R_pas_BP1_to_base.flags.writeable = False
        self._cgP1_base_baseOrigin = cgP1_base_baseOrigin
        self._cgP1_base_baseOrigin.flags.writeable = False

    # --- Immutable: read only properties ---
    @property
    def robot(self) -> robot_description_mod.RobotDescription:
        return self._robot

    @property
    def R_pas_E_to_world(self) -> np.ndarray:
        """The passive rotation matrix from Earth axes to MuJoCo's world axes during a
        run, diag(1, -1, -1) (its own inverse)."""
        return _R_pas_E_to_world

    # --- Gravity ---
    def gravity_world(self, gravity_E: np.ndarray | Sequence[float]) -> np.ndarray:
        """Returns gravity in MuJoCo's world axes, as model.opt.gravity takes it.

        :param gravity_E: A (3,) array of floats, the gravitational acceleration (in
            Earth axes), for example an OperatingPoint's g_E. The units are in meters
            per second squared.
        :return: A (3,) ndarray of floats, the same acceleration in world axes.
        """
        gravity_E = _vector3(gravity_E, "gravity_E")
        return np.asarray(_R_pas_E_to_world @ gravity_E, dtype=float)

    def set_gravity(
        self, model: mujoco.MjModel, gravity_E: np.ndarray | Sequence[float]
    ) -> None:
        """Sets a model's gravity from gravity in Earth axes.

        :param model: The model to change, for example RobotDynamics.model (which is the
            RobotDescription's copy, so the RobotDescription's stays at zero).
        :param gravity_E: A (3,) array of floats, the gravitational acceleration (in
            Earth axes). The units are in meters per second squared.
        :return: None
        """
        model.opt.gravity[:] = self.gravity_world(gravity_E)

    # --- The base's state ---
    def base_state(
        self,
        cgP1_E_Eo: np.ndarray | Sequence[float],
        R_pas_BP1_to_E: np.ndarray | Sequence[Sequence[float]],
        velocity_E__E: np.ndarray | Sequence[float],
        omegasRad_BP1__E: np.ndarray | Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns the base's free joint qpos and qvel for the first Airplane's state.

        The base is the RobotDescription's base body: the overlay's base_body, a body of
        the CAD export's MJCF (the FAAV's Carbon-Frame-Bottom_1), which carries the free
        joint and every other body. Its origin and axes are its frame's, which the
        loader puts at the datum when the overlay has a datum block, so there the free
        joint's state is the datum's.

        :param cgP1_E_Eo: A (3,) array of floats representing CgP1's position (in Earth
            axes, relative to the Earth origin). The units are in meters.
        :param R_pas_BP1_to_E: A (3, 3) array of floats, the passive rotation matrix
            which maps from the first Airplane's body axes to Earth axes.
        :param velocity_E__E: A (3,) array of floats representing CgP1's velocity (in
            Earth axes, observed from the Earth frame). The units are in meters per
            second.
        :param omegasRad_BP1__E: A (3,) array of floats representing the angular
            velocity of the first Airplane's body axes (in its body axes, observed from
            the Earth frame). The units are in radians per second.
        :return: A tuple of the base's free joint qpos ((7,): its origin's position in
            world axes, relative to the world origin, in meters, then its scalar first
            orientation quaternion) and qvel ((6,): its origin's velocity in world axes,
            observed from the world frame, in meters per second, then its angular
            velocity in its own axes, in radians per second), as RobotDynamics.set_state
            takes them.
        """
        cgP1_E_Eo = _vector3(cgP1_E_Eo, "cgP1_E_Eo")
        R_pas_BP1_to_E = _rotation(R_pas_BP1_to_E, "R_pas_BP1_to_E")
        velocity_E__E = _vector3(velocity_E__E, "velocity_E__E")
        omegasRad_BP1__E = _vector3(omegasRad_BP1__E, "omegasRad_BP1__E")

        # The base's orientation: its axes to the body axes (fixed, the transpose of the
        # body axes to the base's), the body axes to Earth axes (the state), and Earth
        # axes to world axes (the map). A free joint's quaternion is its body's
        # orientation, whose matrix is this passive rotation.
        R_pas_base_to_world = (
            _R_pas_E_to_world @ R_pas_BP1_to_E @ self._R_pas_BP1_to_base.T
        )
        quat_wxyz = np.zeros(4)
        mujoco.mju_mat2Quat(
            quat_wxyz, np.ascontiguousarray(R_pas_base_to_world).ravel()
        )

        # CgP1's position in world axes, and the offset from the base's origin to it in
        # world axes (m). The base's origin is CgP1 minus that offset.
        cgP1_world_worldOrigin = _R_pas_E_to_world @ cgP1_E_Eo
        cgP1_world_baseOrigin = R_pas_base_to_world @ self._cgP1_base_baseOrigin
        baseOrigin_world_worldOrigin = cgP1_world_worldOrigin - cgP1_world_baseOrigin

        # The angular velocity in the base's axes (rad/s, a rotation between axes fixed
        # in the same rigid body), and in world axes.
        omegasRad_base__world = self._R_pas_BP1_to_base @ omegasRad_BP1__E
        omegasRad_world__world = R_pas_base_to_world @ omegasRad_base__world

        # The base origin's velocity in world axes (m/s): CgP1's, minus the angular
        # velocity crossed with the offset from the base's origin to CgP1 (both points
        # are on the airframe, so v_CgP1 = v_baseOrigin + omega x r).
        velocityCgP1_world__world = _R_pas_E_to_world @ velocity_E__E
        velocityBaseOrigin_world__world = velocityCgP1_world__world - np.cross(
            omegasRad_world__world, cgP1_world_baseOrigin
        )

        base_qpos = np.concatenate([baseOrigin_world_worldOrigin, quat_wxyz])
        base_qvel = np.concatenate(
            [velocityBaseOrigin_world__world, omegasRad_base__world]
        )
        return np.asarray(base_qpos, dtype=float), np.asarray(base_qvel, dtype=float)

    def earth_state(
        self,
        base_qpos: np.ndarray | Sequence[float],
        base_qvel: np.ndarray | Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns the first Airplane's state from the base's free joint qpos and qvel:
        base_state's inverse.

        :param base_qpos: A (7,) array of floats, the base's free joint qpos (see
            base_state), for example RobotDynamics.base_qpos.
        :param base_qvel: A (6,) array of floats, the base's free joint qvel (see
            base_state), for example RobotDynamics.base_qvel.
        :return: A tuple of CgP1's position (in Earth axes, relative to the Earth
            origin, (3,), in meters), the passive rotation matrix which maps from the
            first Airplane's body axes to Earth axes ((3, 3)), CgP1's velocity (in Earth
            axes, observed from the Earth frame, (3,), in meters per second), and the
            angular velocity of the first Airplane's body axes (in its body axes,
            observed from the Earth frame, (3,), in radians per second).
        """
        base_qpos = np.asarray(base_qpos, dtype=float)
        base_qvel = np.asarray(base_qvel, dtype=float)
        if base_qpos.shape != (7,) or base_qvel.shape != (6,):
            raise ValueError("earth_state takes a (7,) base_qpos and a (6,) base_qvel.")

        # The base's orientation (the passive rotation from its axes to world axes),
        # from its quaternion, normalized as MuJoCo uses it.
        quat_wxyz = base_qpos[3:] / np.linalg.norm(base_qpos[3:])
        R_pas_base_to_world_flat = np.zeros(9)
        mujoco.mju_quat2Mat(R_pas_base_to_world_flat, quat_wxyz)
        R_pas_base_to_world = R_pas_base_to_world_flat.reshape(3, 3)

        # The body axes to Earth axes: body axes to the base's (fixed), the base's to
        # world axes, and world axes to Earth axes (the map's transpose, which is
        # itself).
        R_pas_BP1_to_E = (
            _R_pas_E_to_world.T @ R_pas_base_to_world @ (self._R_pas_BP1_to_base)
        )

        # CgP1's position: the base's origin plus the offset to CgP1, in world axes,
        # then in Earth axes.
        cgP1_world_baseOrigin = R_pas_base_to_world @ self._cgP1_base_baseOrigin
        cgP1_E_Eo = _R_pas_E_to_world.T @ (base_qpos[:3] + cgP1_world_baseOrigin)

        # The angular velocity in the body axes (the base's turned by the transpose of
        # the fixed rotation), and in world axes.
        omegasRad_base__world = base_qvel[3:]
        omegasRad_BP1__E = self._R_pas_BP1_to_base.T @ omegasRad_base__world
        omegasRad_world__world = R_pas_base_to_world @ omegasRad_base__world

        # CgP1's velocity: the base origin's plus the angular velocity crossed with the
        # offset to CgP1, in world axes, then in Earth axes. The world frame is the
        # Earth frame (the map is a fixed rotation), so nothing else changes.
        velocityCgP1_world__world = base_qvel[:3] + np.cross(
            omegasRad_world__world, cgP1_world_baseOrigin
        )
        velocity_E__E = _R_pas_E_to_world.T @ velocityCgP1_world__world

        return (
            np.asarray(cgP1_E_Eo, dtype=float),
            np.asarray(R_pas_BP1_to_E, dtype=float),
            np.asarray(velocity_E__E, dtype=float),
            np.asarray(omegasRad_BP1__E, dtype=float),
        )

    # --- The sensors' world readings ---
    def gps_readings_E(
        self, readings: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns a GPS's readings in Earth axes.

        :param readings: The GPS's readings, from RobotSensor.readings (its "framepos",
            in world axes, relative to the world origin, in meters, and its
            "framelinvel", in world axes, observed from the world frame, in meters per
            second), with or without noise.
        :return: A tuple of the sensor's position (in Earth axes, relative to the Earth
            origin, (3,), in meters) and its velocity (in Earth axes, observed from the
            Earth frame, (3,), in meters per second).
        """
        position_world_worldOrigin = _vector3(readings["framepos"], "framepos")
        velocity_world__world = _vector3(readings["framelinvel"], "framelinvel")
        return (
            np.asarray(_R_pas_E_to_world.T @ position_world_worldOrigin, dtype=float),
            np.asarray(_R_pas_E_to_world.T @ velocity_world__world, dtype=float),
        )

    def imu_R_pas_sensor_to_E(self, readings: dict[str, np.ndarray]) -> np.ndarray:
        """Returns an IMU's orientation reading as the passive rotation from its axes to
        Earth axes.

        The IMU's gyro and accelerometer are in its own axes, so they need no map.

        :param readings: The IMU's readings, from RobotSensor.readings (its "framequat",
            the scalar first quaternion of the sensor axes' orientation relative to
            world axes, whose matrix is the passive rotation from the sensor's axes to
            world axes).
        :return: A (3, 3) ndarray of floats, the passive rotation matrix which maps from
            the sensor's axes to Earth axes.
        """
        quat_wxyz = np.asarray(readings["framequat"], dtype=float)
        if quat_wxyz.shape != (4,) or not np.all(np.isfinite(quat_wxyz)):
            raise ValueError("framequat must be a (4,) array of finite numbers.")
        R_pas_sensor_to_world_flat = np.zeros(9)
        mujoco.mju_quat2Mat(
            R_pas_sensor_to_world_flat, quat_wxyz / np.linalg.norm(quat_wxyz)
        )
        return np.asarray(
            _R_pas_E_to_world.T @ R_pas_sensor_to_world_flat.reshape(3, 3), dtype=float
        )
