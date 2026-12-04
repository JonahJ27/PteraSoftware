"""Contains the RobotLoads class, which puts the first Airplane's aerodynamic loads on a
RobotDescription's bodies, and checks its Wings against the robot's wing root frames.

It exists because the robot model is a tree of bodies, not one rigid body. Each wing's
loads must act on that wing's body, so they reach its drive's gearbox crank through the
linkage and the airframe through the hinges, and the rest of the Airplane's loads must
act on the airframe. MuJoCoModel, the one body model, takes the whole Airplane's force
and its moment about CgP1 instead.

The loads. For each Wing, the solvers keep its force (in the first Airplane's geometry
axes) and its moment (in the first Airplane's geometry axes, relative to the first
Airplane's CG), summed over its Panels: StepLoads.stackWingForces_GP1 and
stackWingMoments_GP1_CgP1 on the array path, and each Panel's forces_GP1 and
moments_GP1_CgP1 summed on the object path. Each Panel's moment is the sum of the
moments of its forces about CgP1, each at its own point, so the Wing's moment about any
other point c follows exactly from the moment transport theorem: M_c = M_CgP1 - r_c x F,
with r_c the position of c relative to CgP1. That equals summing (r_i - c) x f_i over
every force f_i at its point r_i, so nothing is lost by moving the Wing's totals. Each
body's wrench is the sum of its Wings' forces and of their moments about the body's
center of mass (MuJoCo's xipos, where MuJoCo applies a body's xfrc_applied), turned into
the body's own axes, which is what RobotDynamics.set_body_wrenches takes and holds while
the body moves through a Ptera step.

The axes. The first Airplane's body axes are MuJoCo's world axes at the reference pose
(FRD: the CAD's axes, or the datum's with a datum block, see RobotDescription), carried
with the airframe, so they are fixed in the base body. Its geometry axes are its body
axes turned 180 deg about y (x aft, y right, and z up). CgP1 is RobotDescription's, a
fixed point on the airframe. So, at any pose, a direction in world axes is turned into
the first Airplane's geometry axes by the base body's orientation and these fixed
rotations, and a position is also taken relative to CgP1's current place.

The geometry check. The loads are only right if each Wing's Panels are where the robot's
wing is, so a Wing on a drive's wing is checked against the robot at the same pose: its
leading edge root against the root frame's origin, its wing axes' x and y axes against
the root frame's x and y axes, and its rotation point and flap axis against the wing's
hinge (the point's distance from the hinge's line, and the angle between the axes'
lines). A Wing whose numbers are off by more than about 1 mm or 0.5 deg gets a warning
with every number, so the aerodynamic model and the mass model can't drift apart
silently.

The informal IDs (see docs/MUJOCO_CONVENTIONS.md): world and worldOrigin (MuJoCo's world
axes and origin at the data's pose), base and baseOrigin (the base body's axes and
origin), body and bodyCom (a loaded body's axes and its center of mass, its xipos), root
and rootOrigin (a wing's root frame's axes and origin), and hingePoint (the wing hinge's
anchor, a point on its line).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import NamedTuple

import mujoco
import numpy as np

from . import _robot_world, _transformations, geometry
from . import robot_description as robot_description_mod

# The passive rotation from the first Airplane's geometry axes to its body axes: x (aft
# to forward) and z (up to down) flip, which is a 180 deg rotation about y. It is
# written exactly, rather than from generate_rot_T, whose sin(180 deg) leaves 1.2e-16
# off the diagonal.
_R_pas_GP1_to_BP1 = np.diag(np.array([-1.0, 1.0, -1.0], dtype=float))

# The geometry check's default tolerances: a distance in meters and an angle in degrees.
_DISTANCE_TOLERANCE_M = 1e-3
_ANGLE_TOLERANCE_DEG = 0.5


class WingGeometryErrors(NamedTuple):
    """How far a Wing is from its robot wing at one pose, from
    RobotLoads.check_wing_geometry.

    Distances are in meters, and angles in degrees.
    """

    # The distance of the Wing's leading edge root from the root frame's plane (its x
    # and y axes through its origin): a Wing whose outline starts aft of the pivot along
    # its chord, or inboard of it along its span, as a CAD wing with a root cutout or a
    # membrane reaching past its pivot does, is still on its wing. That it flaps about
    # the hinge is the rotation point's check.
    ler_distance_m: float
    # The angle between the Wing's wing axes' x axis and the root frame's x axis.
    x_axis_angle_deg: float
    # The angle between the Wing's wing axes' y axis and the root frame's y axis.
    y_axis_angle_deg: float
    # The distance of the Wing's rotation point from the wing hinge's line.
    rotation_point_distance_m: float
    # The angle between the lines of the Wing's flap axis and the wing hinge's axis.
    flap_axis_angle_deg: float


def ptera_wing_root(
    wing: geometry.wing.Wing, rotationPointOffset_Gs_Ler: np.ndarray | Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns a first Airplane's Wing's root pose, rotation point, and flap axis, as
    RobotLoads.check_wing_geometry takes them.

    It exists because the geometry check needs the same rotation point and flap axis
    that FlapDrivenAeroelasticUnsteadyProblem's flap torque uses (its
    _calculate_flap_fluid_torque), found here from a built Wing (the object path).

    :param wing: A Wing of the first Airplane, as built at the pose to check.
    :param rotationPointOffset_Gs_Ler: A (3,) array of floats representing the Wing's
        movement's rotation point offset (in wing axes, relative to the leading edge
        root point), as the flap driven problem applies it. The units are in meters.
    :return: A tuple of the passive transformation matrix which maps in homogeneous
        coordinates from wing axes relative to the leading edge root point to the first
        Airplane's geometry axes relative to the first Airplane's CG (4, 4), the
        rotation point's position (in the first Airplane's geometry axes, relative to
        the first Airplane's CG, (3,), in meters), and the flap axis's unit direction
        (in the first Airplane's geometry axes, (3,)).
    """
    # The Wing's transformation, which its Airplane sets.
    T_pas_Wn_Ler_to_G_Cg = wing.T_pas_Wn_Ler_to_G_Cg
    if T_pas_Wn_Ler_to_G_Cg is None:
        raise ValueError("The Wing has no transformation yet (build its Airplane).")
    T_pas_Wn_Ler_to_GP1_CgP1 = np.array(T_pas_Wn_Ler_to_G_Cg, dtype=float)

    # The rotation point sits at the offset in wing axes from the leading edge root.
    rotationPoint_GP1_CgP1 = _transformations.apply_T_to_vectors(
        T_pas_Wn_Ler_to_GP1_CgP1,
        np.array(rotationPointOffset_Gs_Ler, dtype=float),
        is_position=True,
    )

    # The flap axis is the x axis of the Wing's geometry axes (after accounting for
    # symmetry): the Airplane's x axis, reflected about the symmetry plane for a mirror
    # only Wing (v - 2 * (n . v) * n). Only its line matters here, so its sign (which
    # flips for a mirror only Wing) doesn't.
    flapAxis_GP1 = np.array([1.0, 0.0, 0.0], dtype=float)
    if wing.mirror_only:
        assert wing.symmetryNormal_G is not None
        normal_G = np.array(wing.symmetryNormal_G, dtype=float)
        flapAxis_GP1 = flapAxis_GP1 - 2.0 * np.dot(normal_G, flapAxis_GP1) * normal_G
    return (
        T_pas_Wn_Ler_to_GP1_CgP1,
        np.asarray(rotationPoint_GP1_CgP1, dtype=float),
        flapAxis_GP1,
    )


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Returns the angle between two vectors, in degrees, accurate near zero (from the
    cross product's length and the dot product, rather than the arc cosine)."""
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))))


class RobotLoads:
    """A class used to put the first Airplane's aerodynamic loads on a
    RobotDescription's bodies, and to check its Wings against the robot's wings.

    See this module's docstring for the method.
    """

    __slots__ = (
        "_robot",
        "_wing_bodies",
        "_wing_body_ids",
        "_wing_root_sites",
        "_wing_hinge_joints",
        "_base_id",
        "_R_pas_BP1_to_base",
        "_cgP1_base_baseOrigin",
    )

    def __init__(
        self,
        robot: robot_description_mod.RobotDescription,
        wing_bodies: Sequence[str | None],
    ) -> None:
        """The initialization method.

        :param robot: The RobotDescription whose bodies take the loads.
        :param wing_bodies: For each of the first Airplane's Wings, in order, the name
            of the robot's body that carries its loads (for a drive's wing, its root
            body, as RobotDrive.wing_root_bodies gives it), or None for the base body.
        :return: None
        """
        model = robot.model

        # The base body, and each Wing's body, which must be in the model.
        base_id = int(model.body(robot.base_body).id)
        wing_body_ids = []
        for wing_index, body_name in enumerate(wing_bodies):
            if body_name is None:
                wing_body_ids.append(base_id)
                continue
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if body_id < 0:
                raise ValueError(
                    f"Wing {wing_index}'s body \"{body_name}\" isn't in the robot model."
                )
            wing_body_ids.append(int(body_id))

        # Each Wing on a drive's wing: its root frame's site and its wing's hinge, for
        # the geometry check (None for a Wing on any other body). The hinge is the
        # nearest of the drive's mechanism hinges up the root body's ancestors, the one
        # the wing turns about (a link's hinges are on other branches).
        wing_root_sites: list[str | None] = []
        wing_hinge_joints: list[int | None] = []
        for body_name, body_id in zip(wing_bodies, wing_body_ids):
            site_name = None
            hinge_joint = None
            for drive in robot.drives:
                for joint_key, root_body in drive.wing_root_bodies.items():
                    if root_body != body_name:
                        continue
                    site_name = drive.wing_root_sites[joint_key]
                    hinge_joint = self._hinge_above(
                        model, body_id, drive.joints.joint_names
                    )
            wing_root_sites.append(site_name)
            wing_hinge_joints.append(hinge_joint)

        # The first Airplane's body axes in the base body's axes, and CgP1's place on
        # the base body, both from the reference pose, where the body axes are the world
        # axes (FRD) and CgP1 is RobotDescription's (shared with RobotWorld).
        R_pas_BP1_to_base, cgP1_base_baseOrigin = _robot_world.body_axes_on_base(robot)

        self._robot = robot
        self._wing_bodies = tuple(wing_bodies)
        self._wing_body_ids = tuple(wing_body_ids)
        self._wing_root_sites = tuple(wing_root_sites)
        self._wing_hinge_joints = tuple(wing_hinge_joints)
        self._base_id = base_id
        self._R_pas_BP1_to_base = R_pas_BP1_to_base
        self._R_pas_BP1_to_base.flags.writeable = False
        self._cgP1_base_baseOrigin = np.asarray(cgP1_base_baseOrigin, dtype=float)
        self._cgP1_base_baseOrigin.flags.writeable = False

    @staticmethod
    def _hinge_above(
        model: mujoco.MjModel, body_id: int, joint_names: tuple[str, ...]
    ) -> int | None:
        """Returns the first of the given joints found on a body or its ancestors,
        walking up the tree, or None if there isn't one."""
        while body_id > 0:
            start = int(model.body_jntadr[body_id])
            for joint_id in range(start, start + int(model.body_jntnum[body_id])):
                if model.joint(joint_id).name in joint_names:
                    return joint_id
            body_id = int(model.body_parentid[body_id])
        return None

    # --- Immutable: read only properties ---
    @property
    def robot(self) -> robot_description_mod.RobotDescription:
        return self._robot

    @property
    def wing_bodies(self) -> tuple[str | None, ...]:
        return self._wing_bodies

    # --- The axes at a pose ---
    def R_pas_GP1_to_world(self, data: mujoco.MjData) -> np.ndarray:
        """Returns the passive rotation matrix from the first Airplane's geometry axes
        to MuJoCo's world axes at the data's pose.

        :param data: The robot's data, with its kinematics computed at the pose (for
            example RobotDynamics.data after set_state or a step).
        :return: A (3, 3) ndarray of floats.
        """
        # Geometry axes to body axes (fixed), body axes to the base's axes (fixed in the
        # airframe), and the base's axes to world axes (the base's xmat now).
        R_pas_base_to_world = data.xmat[self._base_id].reshape(3, 3)
        return np.asarray(
            R_pas_base_to_world @ self._R_pas_BP1_to_base @ _R_pas_GP1_to_BP1,
            dtype=float,
        )

    def cgP1_world_worldOrigin(self, data: mujoco.MjData) -> np.ndarray:
        """Returns CgP1's position (in world axes, relative to the world origin) at the
        data's pose, in meters.

        :param data: The robot's data, with its kinematics computed at the pose.
        :return: A (3,) ndarray of floats.
        """
        # CgP1 is fixed on the base body, so its place is the base's origin plus its
        # offset turned into world axes by the base's orientation.
        R_pas_base_to_world = data.xmat[self._base_id].reshape(3, 3)
        return np.asarray(
            data.xpos[self._base_id] + R_pas_base_to_world @ self._cgP1_base_baseOrigin,
            dtype=float,
        )

    def point_GP1_CgP1(
        self, data: mujoco.MjData, point_world_worldOrigin: np.ndarray
    ) -> np.ndarray:
        """Returns a point's position (in the first Airplane's geometry axes, relative
        to the first Airplane's CG) from its position (in world axes, relative to the
        world origin) at the data's pose, in meters.

        :param data: The robot's data, with its kinematics computed at the pose.
        :param point_world_worldOrigin: A (3,) array of floats, the point's position.
        :return: A (3,) ndarray of floats.
        """
        # Relative to CgP1 in world axes, then turned into geometry axes (the transpose
        # of the passive rotation from geometry axes to world axes).
        return np.asarray(
            self.R_pas_GP1_to_world(data).T
            @ (point_world_worldOrigin - self.cgP1_world_worldOrigin(data)),
            dtype=float,
        )

    # --- The loads ---
    def body_wrenches(
        self,
        data: mujoco.MjData,
        stackWingForces_GP1: np.ndarray,
        stackWingMoments_GP1_CgP1: np.ndarray,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Returns each loaded body's wrench at the data's pose, as
        RobotDynamics.set_body_wrenches takes it.

        :param data: The robot's data, with its kinematics computed at the pose the
            loads were found at.
        :param stackWingForces_GP1: A (number of Wings, 3) array of floats representing
            each Wing's force (in the first Airplane's geometry axes). The units are in
            Newtons.
        :param stackWingMoments_GP1_CgP1: A (number of Wings, 3) array of floats
            representing each Wing's moment (in the first Airplane's geometry axes,
            relative to the first Airplane's CG). The units are in Newton meters.
        :return: For each loaded body's name, its force (in N) and its moment about its
            center of mass (in N*m), each a (3,) ndarray of floats in the body's own
            axes.
        """
        stackWingForces_GP1 = np.asarray(stackWingForces_GP1, dtype=float)
        stackWingMoments_GP1_CgP1 = np.asarray(stackWingMoments_GP1_CgP1, dtype=float)
        shape = (len(self._wing_body_ids), 3)
        if (
            stackWingForces_GP1.shape != shape
            or stackWingMoments_GP1_CgP1.shape != shape
        ):
            raise ValueError(
                f"The Wings' forces and moments must each be {shape} (one row per "
                f"Wing), got {stackWingForces_GP1.shape} and "
                f"{stackWingMoments_GP1_CgP1.shape}."
            )

        # The fixed rotation and CgP1's place at this pose, shared by every Wing.
        R_pas_GP1_to_world = self.R_pas_GP1_to_world(data)
        cgP1_world_worldOrigin = self.cgP1_world_worldOrigin(data)

        # Each body's force and moment about its center of mass, summed over its Wings,
        # in the first Airplane's geometry axes until the end.
        totals: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for body_id, forces_GP1, moments_GP1_CgP1 in zip(
            self._wing_body_ids, stackWingForces_GP1, stackWingMoments_GP1_CgP1
        ):
            # The body's center of mass, where MuJoCo applies its xfrc_applied, relative
            # to CgP1, in geometry axes (m).
            bodyCom_GP1_CgP1 = R_pas_GP1_to_world.T @ (
                data.xipos[body_id] - cgP1_world_worldOrigin
            )
            # The Wing's moment about the body's center of mass, by the moment transport
            # theorem: M_c = M_CgP1 - r_c x F (N*m).
            moments_GP1_bodyCom = moments_GP1_CgP1 - np.cross(
                bodyCom_GP1_CgP1, forces_GP1
            )
            force_sum, moment_sum = totals.get(
                body_id, (np.zeros(3, dtype=float), np.zeros(3, dtype=float))
            )
            totals[body_id] = (
                force_sum + forces_GP1,
                moment_sum + moments_GP1_bodyCom,
            )

        # Each body's totals turned into its own axes: geometry axes to world axes, then
        # world axes to the body's (the transpose of its xmat), since the engine holds
        # the wrench in the body's axes while the body moves.
        wrenches = {}
        for body_id, (forces_GP1, moments_GP1_bodyCom) in totals.items():
            R_pas_GP1_to_body = data.xmat[body_id].reshape(3, 3).T @ R_pas_GP1_to_world
            wrenches[self._robot.model.body(body_id).name] = (
                np.asarray(R_pas_GP1_to_body @ forces_GP1, dtype=float),
                np.asarray(R_pas_GP1_to_body @ moments_GP1_bodyCom, dtype=float),
            )
        return wrenches

    # --- The geometry check ---
    def wing_geometry_errors(
        self,
        data: mujoco.MjData,
        wing_index: int,
        T_pas_Wn_Ler_to_GP1_CgP1: np.ndarray,
        rotationPoint_GP1_CgP1: np.ndarray,
        flapAxis_GP1: np.ndarray,
    ) -> WingGeometryErrors:
        """Returns how far a Wing on a drive's wing is from the robot's wing at the
        data's pose.

        :param data: The robot's data, with its kinematics computed at the pose the Wing
            is built at.
        :param wing_index: The Wing's index in the first Airplane's Wings.
        :param T_pas_Wn_Ler_to_GP1_CgP1: The Wing's (4, 4) passive transformation matrix
            which maps in homogeneous coordinates from wing axes relative to the leading
            edge root point to the first Airplane's geometry axes relative to the first
            Airplane's CG (see ptera_wing_root).
        :param rotationPoint_GP1_CgP1: A (3,) array of floats representing the Wing's
            rotation point's position (in the first Airplane's geometry axes, relative
            to the first Airplane's CG). The units are in meters.
        :param flapAxis_GP1: A (3,) array of floats representing the Wing's flap axis's
            direction (in the first Airplane's geometry axes).
        :return: The WingGeometryErrors.
        """
        site_name = self._wing_root_sites[wing_index]
        hinge_joint = self._wing_hinge_joints[wing_index]
        if site_name is None or hinge_joint is None:
            raise ValueError(
                f"Wing {wing_index} isn't on a drive's wing, so it has no root frame "
                f"or hinge to check against."
            )
        R_pas_GP1_to_world = self.R_pas_GP1_to_world(data)
        T_pas_Wn_Ler_to_GP1_CgP1 = np.asarray(T_pas_Wn_Ler_to_GP1_CgP1, dtype=float)

        # The Wing's leading edge root (the wing axes' origin) and its wing axes' x and
        # y axes, in geometry axes, relative to CgP1 for the point.
        ler_GP1_CgP1 = _transformations.apply_T_to_vectors(
            T_pas_Wn_Ler_to_GP1_CgP1, np.zeros(3, dtype=float), is_position=True
        )
        xAxisWn_GP1 = _transformations.apply_T_to_vectors(
            T_pas_Wn_Ler_to_GP1_CgP1,
            np.array([1.0, 0.0, 0.0], dtype=float),
            is_position=False,
        )
        yAxisWn_GP1 = _transformations.apply_T_to_vectors(
            T_pas_Wn_Ler_to_GP1_CgP1,
            np.array([0.0, 1.0, 0.0], dtype=float),
            is_position=False,
        )

        # The robot's root frame at this pose: its origin relative to CgP1, and its x
        # and y axes (its site_xmat's first two columns), in geometry axes.
        site_id = self._robot.model.site(site_name).id
        rootOrigin_GP1_CgP1 = self.point_GP1_CgP1(data, data.site_xpos[site_id])
        R_pas_root_to_world = data.site_xmat[site_id].reshape(3, 3)
        xAxisRoot_GP1 = R_pas_GP1_to_world.T @ R_pas_root_to_world[:, 0]
        yAxisRoot_GP1 = R_pas_GP1_to_world.T @ R_pas_root_to_world[:, 1]

        # The robot's wing hinge at this pose: a point on its line (its anchor) relative
        # to CgP1, and its unit axis, in geometry axes.
        hingePoint_GP1_CgP1 = self.point_GP1_CgP1(data, data.xanchor[hinge_joint])
        hingeAxis_GP1 = R_pas_GP1_to_world.T @ data.xaxis[hinge_joint]
        hingeAxis_GP1 = hingeAxis_GP1 / np.linalg.norm(hingeAxis_GP1)

        # The rotation point's distance from the hinge's line: the length of its offset
        # from the anchor with the part along the axis removed.
        offset_GP1 = np.asarray(rotationPoint_GP1_CgP1, dtype=float) - (
            hingePoint_GP1_CgP1
        )
        perpendicular_GP1 = offset_GP1 - np.dot(offset_GP1, hingeAxis_GP1) * (
            hingeAxis_GP1
        )

        # The flap axis against the hinge's axis, as lines: the smaller of the angles to
        # the axis and to its opposite.
        flapAxis_GP1 = np.asarray(flapAxis_GP1, dtype=float)
        flap_angle_deg = _angle_deg(flapAxis_GP1, hingeAxis_GP1)
        flap_angle_deg = min(flap_angle_deg, 180.0 - flap_angle_deg)

        # The leading edge root's distance from the root frame's plane: its offset from
        # the origin along the plane's normal (the root frame's x axis crossed with its
        # y axis).
        normalRoot_GP1 = np.cross(xAxisRoot_GP1, yAxisRoot_GP1)
        normalRoot_GP1 = normalRoot_GP1 / np.linalg.norm(normalRoot_GP1)
        lerOffset_GP1 = ler_GP1_CgP1 - rootOrigin_GP1_CgP1

        return WingGeometryErrors(
            ler_distance_m=float(abs(np.dot(lerOffset_GP1, normalRoot_GP1))),
            x_axis_angle_deg=_angle_deg(xAxisWn_GP1, xAxisRoot_GP1),
            y_axis_angle_deg=_angle_deg(yAxisWn_GP1, yAxisRoot_GP1),
            rotation_point_distance_m=float(np.linalg.norm(perpendicular_GP1)),
            flap_axis_angle_deg=flap_angle_deg,
        )

    def check_wing_geometry(
        self,
        data: mujoco.MjData,
        wing_index: int,
        T_pas_Wn_Ler_to_GP1_CgP1: np.ndarray,
        rotationPoint_GP1_CgP1: np.ndarray,
        flapAxis_GP1: np.ndarray,
        distance_tolerance_m: float = _DISTANCE_TOLERANCE_M,
        angle_tolerance_deg: float = _ANGLE_TOLERANCE_DEG,
    ) -> WingGeometryErrors:
        """Checks a Wing on a drive's wing against the robot's wing at the data's pose,
        and warns with every number if any is over its tolerance.

        :param data: See wing_geometry_errors.
        :param wing_index: See wing_geometry_errors.
        :param T_pas_Wn_Ler_to_GP1_CgP1: See wing_geometry_errors.
        :param rotationPoint_GP1_CgP1: See wing_geometry_errors.
        :param flapAxis_GP1: See wing_geometry_errors.
        :param distance_tolerance_m: The largest distance that passes, in meters. The
            default is 1e-3.
        :param angle_tolerance_deg: The largest angle that passes, in degrees. The
            default is 0.5.
        :return: The WingGeometryErrors.
        """
        errors = self.wing_geometry_errors(
            data,
            wing_index,
            T_pas_Wn_Ler_to_GP1_CgP1,
            rotationPoint_GP1_CgP1,
            flapAxis_GP1,
        )
        distances_m = (errors.ler_distance_m, errors.rotation_point_distance_m)
        angles_deg = (
            errors.x_axis_angle_deg,
            errors.y_axis_angle_deg,
            errors.flap_axis_angle_deg,
        )
        if max(distances_m) > distance_tolerance_m or max(angles_deg) > (
            angle_tolerance_deg
        ):
            warnings.warn(
                f"Wing {wing_index} doesn't match the robot's wing on \""
                f'{self._wing_bodies[wing_index]}" (tolerances '
                f"{distance_tolerance_m * 1e3:g} mm and {angle_tolerance_deg:g} deg): "
                f"its leading edge root is {errors.ler_distance_m * 1e3:.3f} mm from "
                f"the root frame's plane, its wing axes' x and y axes are "
                f"{errors.x_axis_angle_deg:.3f} and {errors.y_axis_angle_deg:.3f} deg "
                f"from the root frame's, its rotation point is "
                f"{errors.rotation_point_distance_m * 1e3:.3f} mm from the hinge's "
                f"line, and its flap axis is {errors.flap_axis_angle_deg:.3f} deg from "
                f"the hinge's. The aerodynamic model and the mass model describe "
                f"different wings.",
                stacklevel=2,
            )
        return errors
