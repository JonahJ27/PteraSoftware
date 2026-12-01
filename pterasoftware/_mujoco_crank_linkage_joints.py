"""Contains the MuJoCoCrankLinkageJoints class, which poses every MuJoCo joint of a
crank linkage from its gearbox crank's joint angle.

It exists because a MuJoCo robot model needs more from a crank linkage than CrankLinkage
gives. CrankLinkage gives one number, the flap angle, for the Python FlapDrive. The
robot model keeps the mechanism's bodies (the gearbox crank, the link and its end
bearing, the wing and its gear, a mirrored wing driven through a gear mesh, and the
motor's rotor), with their hinges, but not MuJoCo's soft equality constraints, whose
loop closure stretches under load. So every one of those hinges must follow the crank
angle exactly, in MuJoCo's own joint coordinates (each hinge's sign from its axis, and
zero at the model's reference pose), with the first and second derivatives the reduced
dynamics need.

CrankLinkage stays the single source of the linkage's geometry and of the wing's
kinematics: this class takes one, uses its flap angle and analytical derivatives for the
wing, and adds only the mapping into MuJoCo's coordinates, the link's two hinges, the
link's end bearing, the mirrored wing, and the rotor.

Vector-valued names follow docs/AXES_POINTS_AND_FRAMES.md: [name]_[axes ID]_[point ID]
for a position, [name]_[axes ID] for a direction, and [name]_[axes ID]__[frame ID] for a
rate. The systems involved are MuJoCo-internal or particular to this linkage, so, like
the geom arrays in docs/MUJOCO_CONVENTIONS.md, they take informal lowercase IDs rather
than registered ones.

The axes IDs. The axes ID world denotes MuJoCo's world axes, read at the model's
reference pose. The axes ID flap denotes the model's flap plane axes: two unit vectors
perpendicular to the gearbox crank hinge's axis, the first the world y axis's projection
onto the plane (the world z axis's, if the y axis is along the hinge's axis), and the
second completing a right handed set with the hinge's axis. A flap vector holds only
these two components, since every mechanism point moves within the plane. The axes ID
linkage denotes CrankLinkage's flap plane axes: its y axis (outboard) and its z axis
(up), which are the y and z axes of the driven Wing's geometry axes (after accounting
for symmetry) on its reference side. R_pas_flap_to_linkage is the passive rotation (or
reflection) matrix that maps from flap axes to linkage axes.

The point IDs. The point ID worldOrigin denotes MuJoCo's world origin. The point ID
gearboxAxis denotes where the gearbox crank hinge's axis crosses the flap plane
(CrankLinkage's gearbox origin), and the point ID shoulder denotes where the wing
hinge's axis crosses it (CrankLinkage's shoulder origin). The point ID gearboxCrankTip
denotes the gearbox crank's tip, where the link's end bearing sits, and the point ID
wingCrankTip denotes the wing crank's tip, where the link's other hinge sits.

The frame ID. The frame ID airframe denotes the airframe's frame. The rates here are
first and second derivatives with respect to the gearbox crank's joint angle, not time,
observed from the airframe (the gearbox axis and the shoulder are fixed in it).
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import crank_linkage as crank_linkage_mod

# How far from parallel (in the sine of the angle between them) a mechanism hinge's axis
# may be from the gearbox crank's before the linkage counts as not planar.
_PARALLEL_TOLERANCE = 1e-6

# How far (in meters) the model's linkage dimensions may differ from the CrankLinkage's.
_LENGTH_TOLERANCE = 1e-7

# How far (in radians) the model's reference pose may be from the CrankLinkage's
# kinematics there.
_ANGLE_TOLERANCE = 1e-6


def _wrap_rad(angle_rad: float) -> float:
    """Returns an angle wrapped to the interval [-pi, pi).

    :param angle_rad: A float representing the angle, in radians.
    :return: A float representing the wrapped angle, in radians.
    """
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def _cross_2d(a: np.ndarray, b: np.ndarray) -> float:
    """Returns the scalar cross product of two flap plane vectors.

    :param a: A (2,) ndarray of floats representing the first vector.
    :param b: A (2,) ndarray of floats representing the second vector.
    :return: A float representing a[0] * b[1] - a[1] * b[0].
    """
    return float(a[0] * b[1] - a[1] * b[0])


def _perpendicular_2d(a: np.ndarray) -> np.ndarray:
    """Returns a flap plane vector turned by +90 degrees.

    :param a: A (2,) ndarray of floats representing the vector.
    :return: A (2,) ndarray of floats representing the turned vector.
    """
    return np.array([-a[1], a[0]], dtype=float)


def _rotation_2d(angle_rad: float) -> np.ndarray:
    """Returns the matrix that turns a flap plane vector by an angle, from the plane's
    first axis toward its second.

    :param angle_rad: A float representing the angle, in radians.
    :return: A (2,2) ndarray of floats representing the rotation matrix.
    """
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s], [s, c]], dtype=float)


def _angle_of(vector: np.ndarray) -> float:
    """Returns a flap plane vector's angle from the plane's first axis toward its
    second.

    :param vector: A (2,) ndarray of floats representing the vector.
    :return: A float representing the angle, in radians.
    """
    return float(np.arctan2(vector[1], vector[0]))


class MuJoCoCrankLinkageJoints:
    """A class used to give every MuJoCo joint of a crank linkage from its gearbox
    crank's joint angle.

    The linkage, as in CrankLinkage: a gearbox crank turns about the gearbox axis on its
    hinge, and a link joins its tip to the tip of a wing crank, which turns with a wing
    about the wing's hinge (the shoulder). In the model, the link hangs from the wing
    crank on its own hinge, and its end bearing sits on the gearbox crank's tip on a
    second hinge, taken to turn with the gearbox crank (its inner ring on the gearbox
    crank's tip). Optionally, a mirrored wing's hinge is driven through a 1:1 gear mesh
    (it turns the other way in the flap plane), and a rotor's hinge turns at the
    CrankLinkage's gear_ratio times the gearbox crank.

    Two angles describe the gearbox crank. Its joint angle is the gearbox crank hinge's
    MuJoCo joint angle (zero at the model's reference pose, positive about the hinge's
    axis), which MuJoCo integrates and every method here takes. Its linkage crank angle
    is its direction as CrankLinkage measures it (from CrankLinkage's flap plane's y
    axis, outboard, toward its z axis, up), which CrankLinkage's kinematics take;
    linkage_crank_angle_rad converts the first into the second. The model's flap plane
    maps to the CrankLinkage's through the stated outboard and up directions (the
    CrankLinkage's y and z axes in world axes), which make it a rotation or a
    reflection, plus a translation to the gearbox axis. A model whose reference pose
    isn't on the CrankLinkage's kinematics under that map, or whose linkage dimensions
    differ from the CrankLinkage's, raises a ValueError (a robot model's loader adjusts
    the model to its parameters, and says so, before building this).

    The joint order, in every array this returns: the gearbox crank, the link on the
    wing crank, the link's end bearing on the gearbox crank, the wing, then the mirrored
    wing and the rotor if given.
    """

    __slots__ = (
        "_linkage",
        "_joint_names",
        "_qpos_indices",
        "_dof_indices",
        "_signs",
        "_has_mirrored_wing",
        "_has_rotor",
        "_rotor_direction",
        "_handedness",
        "_reference_linkage_crank_angle_rad",
        "_reference_flap_angle_rad",
        "_gearboxAxis_flap_worldOrigin",
        "_shoulder_flap_worldOrigin",
        "_referenceWingCrankTip_flap_worldOrigin",
        "_referenceGearboxCrankTip_flap_worldOrigin",
        "_reference_link_angle_rad",
    )

    def __init__(
        self,
        model: mujoco.MjModel,
        linkage: crank_linkage_mod.CrankLinkage,
        gearbox_crank_joint: str,
        link_on_wing_crank_joint: str,
        link_on_gearbox_crank_joint: str,
        wing_joint: str,
        outboard_direction: np.ndarray,
        up_direction: np.ndarray,
        mirrored_wing_joint: str | None = None,
        rotor_joint: str | None = None,
        rotor_direction: float = 1.0,
    ) -> None:
        """The initialization method.

        :param model: The compiled MuJoCo model, read at its reference pose (qpos0).
        :param linkage: The CrankLinkage with the linkage's geometry, the source of the
            wing's kinematics and of the rotor's gear ratio.
        :param gearbox_crank_joint: The name of the gearbox crank's hinge.
        :param link_on_wing_crank_joint: The name of the link's hinge on the wing crank.
        :param link_on_gearbox_crank_joint: The name of the link's end bearing's hinge
            on the gearbox crank's tip.
        :param wing_joint: The name of the wing's hinge (the shoulder).
        :param outboard_direction: A (3,) ndarray of floats representing the direction
            (in world axes) of the CrankLinkage's flap plane's y axis: outboard, toward
            the driven wing's tip, at the reference pose. It must be perpendicular to
            the gearbox crank hinge's axis. For the FAAV, whose linkage drives the left
            wing, in world axes that are FRD body axes (see
            docs/AXES_POINTS_AND_FRAMES.md), it is (0.0, -1.0, 0.0).
        :param up_direction: A (3,) ndarray of floats representing the direction (in
            world axes) of the CrankLinkage's flap plane's z axis: up. It must be
            perpendicular to the gearbox crank hinge's axis and to outboard_direction.
            For the FAAV, in world axes that are FRD body axes, it is (0.0, 0.0, -1.0).
        :param mirrored_wing_joint: The name of the mirrored wing's hinge, driven
            through a 1:1 gear mesh, or None if there is no mirrored wing. The default
            is None.
        :param rotor_joint: The name of the rotor's hinge, or None if the model has no
            rotor body. The default is None.
        :param rotor_direction: 1.0 if the rotor turns the same way as the gearbox crank
            in the flap plane, or -1.0 if it turns the other way. The default is 1.0.
        :return: None
        """
        # The linkage must be a CrankLinkage, since its kinematics are the source of the
        # wing's.
        if not isinstance(linkage, crank_linkage_mod.CrankLinkage):
            raise TypeError("linkage must be a CrankLinkage.")
        # The rotor turns either the same way as the gearbox crank or the other way.
        if rotor_direction not in (1.0, -1.0):
            raise ValueError(
                f"rotor_direction must be 1.0 or -1.0, got {rotor_direction}."
            )
        # Collect the joints' names in the order every returned array uses: the four
        # required joints, then the optional mirrored wing and rotor.
        names = [
            gearbox_crank_joint,
            link_on_wing_crank_joint,
            link_on_gearbox_crank_joint,
            wing_joint,
        ]
        if mirrored_wing_joint is not None:
            names.append(mirrored_wing_joint)
        if rotor_joint is not None:
            names.append(rotor_joint)
        # Look up each joint's index in the model, and check that it exists and is a
        # hinge (one rotational degree of freedom).
        joint_ids = []
        for name in names:
            # mj_name2id returns -1 for a name the model doesn't have.
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f'The model has no joint named "{name}".')
            if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f'The joint "{name}" must be a hinge.')
            joint_ids.append(joint_id)

        # Read the joints' world anchors and axes at the reference pose. A fresh MjData
        # starts at qpos0, where every joint angle is zero, and mj_kinematics fills in
        # each joint's world anchor (xanchor) and axis (xaxis).
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        # The gearbox crank hinge's axis, a unit vector in world axes. Every other
        # mechanism hinge must be parallel to it.
        gearboxHingeAxisDirection_world = data.xaxis[joint_ids[0]].copy()

        # The flap plane's axes: the first along the world y axis's projection onto the
        # plane (the world z axis's if the y axis is along the crank's axis), the second
        # completing a right handed set with the crank's axis. Project the world y axis
        # onto the plane by removing its component along the gearbox crank hinge's axis.
        flapFirstAxisDirection_world = np.array([0.0, 1.0, 0.0], dtype=float)
        flapFirstAxisDirection_world = (
            flapFirstAxisDirection_world
            - (flapFirstAxisDirection_world @ gearboxHingeAxisDirection_world)
            * gearboxHingeAxisDirection_world
        )
        # If the y axis is nearly along the hinge's axis, its projection is too short to
        # point anywhere reliably, so project the world z axis instead.
        if np.linalg.norm(flapFirstAxisDirection_world) < 0.5:
            flapFirstAxisDirection_world = np.array([0.0, 0.0, 1.0], dtype=float)
            flapFirstAxisDirection_world = (
                flapFirstAxisDirection_world
                - (flapFirstAxisDirection_world @ gearboxHingeAxisDirection_world)
                * gearboxHingeAxisDirection_world
            )
        # Make the first axis a unit vector.
        flapFirstAxisDirection_world = flapFirstAxisDirection_world / np.linalg.norm(
            flapFirstAxisDirection_world
        )
        # The second axis completes a right handed set (hinge axis, first, second), so a
        # positive turn about the gearbox crank hinge's axis runs from the first axis
        # toward the second.
        flapSecondAxisDirection_world = np.cross(
            gearboxHingeAxisDirection_world, flapFirstAxisDirection_world
        )

        def flap_components(point: np.ndarray) -> np.ndarray:
            # A world vector's two components along the flap plane's axes. Every
            # mechanism point moves only within the plane, so its component along the
            # hinge's axis never changes and is dropped.
            return np.array(
                [
                    point @ flapFirstAxisDirection_world,
                    point @ flapSecondAxisDirection_world,
                ],
                dtype=float,
            )

        # Each hinge's sign: a positive joint angle turns its child by sign * angle in
        # the flap plane, by whether its axis points along or against the crank's.
        signs = []
        for name, joint_id in zip(names, joint_ids):
            # This joint's axis, a unit vector in world axes.
            hingeAxisDirection_world = data.xaxis[joint_id]
            # Parallel axes have a zero cross product. A joint that isn't parallel would
            # move its body out of the flap plane, which planar kinematics can't
            # describe.
            if np.linalg.norm(
                np.cross(hingeAxisDirection_world, gearboxHingeAxisDirection_world)
            ) > (_PARALLEL_TOLERANCE):
                raise ValueError(
                    f'The joint "{name}" must turn about an axis parallel to the '
                    f'gearbox crank joint "{gearbox_crank_joint}"\'s, so that the linkage is '
                    "planar."
                )
            # A positive dot product means the axis points along the gearbox crank
            # hinge's (sign +1.0), a negative one against it (sign -1.0).
            signs.append(
                1.0
                if float(hingeAxisDirection_world @ gearboxHingeAxisDirection_world)
                > 0.0
                else -1.0
            )

        # The linkage's four points at the reference pose, in the flap plane. Each is a
        # joint's anchor: the gearbox axis is the gearbox crank hinge's, the gearbox
        # crank's tip is the link's end bearing hinge's (which sits on it), the wing
        # crank's tip is the link's hinge on the wing crank, and the shoulder is the
        # wing hinge's.
        gearboxAxis_flap_worldOrigin = flap_components(data.xanchor[joint_ids[0]])
        gearboxCrankTip_flap_worldOrigin = flap_components(data.xanchor[joint_ids[2]])
        wingCrankTip_flap_worldOrigin = flap_components(data.xanchor[joint_ids[1]])
        shoulder_flap_worldOrigin = flap_components(data.xanchor[joint_ids[3]])

        # The model's linkage dimensions must be the CrankLinkage's. Measure the model's
        # four lengths from its points.
        model_lengths = {
            "gearbox_crank_length": np.linalg.norm(
                gearboxCrankTip_flap_worldOrigin - gearboxAxis_flap_worldOrigin
            ),
            "wing_crank_length": np.linalg.norm(
                wingCrankTip_flap_worldOrigin - shoulder_flap_worldOrigin
            ),
            "linkage_length": np.linalg.norm(
                gearboxCrankTip_flap_worldOrigin - wingCrankTip_flap_worldOrigin
            ),
            "gearbox to shoulder distance": np.linalg.norm(
                shoulder_flap_worldOrigin - gearboxAxis_flap_worldOrigin
            ),
        }
        # The same four lengths from the CrankLinkage's parameters (the gearbox to
        # shoulder distance is the length of its gearbox to shoulder offset).
        linkage_lengths = {
            "gearbox_crank_length": linkage.gearbox_crank_length,
            "wing_crank_length": linkage.wing_crank_length,
            "linkage_length": linkage.linkage_length,
            "gearbox to shoulder distance": float(
                np.hypot(linkage.gearbox_to_shoulder_y, linkage.gearbox_to_shoulder_z)
            ),
        }
        # Any length that differs by more than the tolerance means the model and the
        # CrankLinkage describe different linkages.
        for key, model_length in model_lengths.items():
            if abs(model_length - linkage_lengths[key]) > _LENGTH_TOLERANCE:
                raise ValueError(
                    f"The model's {key} ({model_length:.9f} m) differs from the "
                    f"CrankLinkage's ({linkage_lengths[key]:.9f} m)."
                )

        # The map from the model's flap plane to the CrankLinkage's, from the stated
        # outboard and up directions: a point's CrankLinkage coordinates are its
        # components along them, relative to the gearbox axis. Whether it is a rotation
        # (handedness 1.0) or a reflection (handedness -1.0) follows from the two
        # directions. Geometry alone can't tell these apart: with the shoulder level
        # with the gearbox, a reflected linkage on the CrankLinkage's branch and an
        # unreflected one on its other branch are the same points, so the directions are
        # stated, not inferred. The stated directions, as (3,) arrays.
        outboardDirection_world = np.asarray(outboard_direction, dtype=float).reshape(3)
        upDirection_world = np.asarray(up_direction, dtype=float).reshape(3)
        # Each must be a unit vector lying in the flap plane (perpendicular to the
        # gearbox crank hinge's axis), and the two must be perpendicular to each other,
        # so together they are an orthonormal pair of axes for the plane.
        for label, direction in (
            ("outboard_direction", outboardDirection_world),
            ("up_direction", upDirection_world),
        ):
            if abs(np.linalg.norm(direction) - 1.0) > _PARALLEL_TOLERANCE:
                raise ValueError(f"{label} must be a unit vector.")
            if (
                abs(float(direction @ gearboxHingeAxisDirection_world))
                > _PARALLEL_TOLERANCE
            ):
                raise ValueError(
                    f"{label} must be perpendicular to the gearbox crank hinge's axis."
                )
        if (
            abs(float(outboardDirection_world @ upDirection_world))
            > _PARALLEL_TOLERANCE
        ):
            raise ValueError(
                "outboard_direction and up_direction must be perpendicular."
            )
        # The two directions in the model's flap plane axes.
        outboardDirection_flap = flap_components(outboardDirection_world)
        upDirection_flap = flap_components(upDirection_world)
        # The 2 by 2 matrix whose rows are the two directions: multiplying a flap plane
        # vector by it gives the vector's components along outboard and up, which are
        # its CrankLinkage coordinates.
        R_pas_flap_to_linkage = np.array(
            [outboardDirection_flap, upDirection_flap], dtype=float
        )
        # If going from outboard to up turns the same way as the model's flap plane's
        # first axis to its second, the map preserves turning (a rotation, handedness
        # +1.0); otherwise it reverses it (a reflection, handedness -1.0).
        handedness = (
            1.0 if _cross_2d(outboardDirection_flap, upDirection_flap) > 0.0 else -1.0
        )

        # The model's reference pose must lie on the CrankLinkage's kinematics: the
        # shoulder where its parameters put it, and the wing crank where its forward
        # kinematics put it at the reference linkage crank angle (so the link is on its
        # branch). The model's shoulder, in CrankLinkage coordinates (relative to the
        # gearbox axis, along outboard and up).
        shoulder_linkage_gearboxAxis = R_pas_flap_to_linkage @ (
            shoulder_flap_worldOrigin - gearboxAxis_flap_worldOrigin
        )
        # Where the CrankLinkage's parameters put the shoulder.
        expectedShoulder_linkage_gearboxAxis = np.array(
            [linkage.gearbox_to_shoulder_y, linkage.gearbox_to_shoulder_z], dtype=float
        )
        if (
            np.linalg.norm(
                shoulder_linkage_gearboxAxis - expectedShoulder_linkage_gearboxAxis
            )
            > _LENGTH_TOLERANCE
        ):
            raise ValueError(
                "The model's shoulder isn't where the CrankLinkage puts it under the "
                f"stated directions: {shoulder_linkage_gearboxAxis} m against {expectedShoulder_linkage_gearboxAxis} m."
            )
        # The gearbox crank's angle at the reference pose, as CrankLinkage measures it:
        # its tip's direction from the gearbox axis, in CrankLinkage coordinates.
        reference_linkage_crank_angle_rad = _angle_of(
            R_pas_flap_to_linkage
            @ (gearboxCrankTip_flap_worldOrigin - gearboxAxis_flap_worldOrigin)
        )
        # The wing crank's angle at the reference pose, as CrankLinkage measures it: its
        # tip's direction from the shoulder, in CrankLinkage coordinates.
        wing_crank_angle_rad = _angle_of(
            R_pas_flap_to_linkage
            @ (wingCrankTip_flap_worldOrigin - gearboxAxis_flap_worldOrigin)
            - expectedShoulder_linkage_gearboxAxis
        )
        # The CrankLinkage's flap angle is its wing crank's angle minus
        # wing_crank_angle_offset_rad.
        predicted_rad = float(linkage.wing_angle(reference_linkage_crank_angle_rad)) + (
            linkage.wing_crank_angle_offset_rad
        )
        # The wing crank must be where the CrankLinkage's forward kinematics put it at
        # that gearbox crank angle. If it isn't, the model's link sits on the linkage's
        # other assembly branch, or the stated directions are wrong.
        if abs(_wrap_rad(predicted_rad - wing_crank_angle_rad)) > _ANGLE_TOLERANCE:
            raise ValueError(
                "The model's reference pose isn't on the CrankLinkage's kinematics: "
                "the link's hinges sit on the linkage's other branch, or the stated "
                "directions don't describe this model's linkage."
            )

        # Store everything the methods need, with every array made read only.
        self._linkage = linkage
        self._joint_names = tuple(names)
        # Where each joint's angle sits in MuJoCo's qpos, and its velocity in qvel.
        self._qpos_indices = np.array(
            [model.jnt_qposadr[j] for j in joint_ids], dtype=int
        )
        self._qpos_indices.flags.writeable = False
        self._dof_indices = np.array(
            [model.jnt_dofadr[j] for j in joint_ids], dtype=int
        )
        self._dof_indices.flags.writeable = False
        self._signs = np.array(signs, dtype=float)
        self._signs.flags.writeable = False
        self._has_mirrored_wing = mirrored_wing_joint is not None
        self._has_rotor = rotor_joint is not None
        self._rotor_direction = float(rotor_direction)
        self._handedness = handedness
        self._reference_linkage_crank_angle_rad = reference_linkage_crank_angle_rad
        # The flap angle at the reference pose, which the wing's turn is measured from.
        self._reference_flap_angle_rad = float(
            linkage.wing_angle(reference_linkage_crank_angle_rad)
        )
        self._gearboxAxis_flap_worldOrigin = gearboxAxis_flap_worldOrigin
        self._shoulder_flap_worldOrigin = shoulder_flap_worldOrigin
        self._referenceWingCrankTip_flap_worldOrigin = wingCrankTip_flap_worldOrigin
        self._referenceGearboxCrankTip_flap_worldOrigin = (
            gearboxCrankTip_flap_worldOrigin
        )
        for vector in (
            self._gearboxAxis_flap_worldOrigin,
            self._shoulder_flap_worldOrigin,
            self._referenceWingCrankTip_flap_worldOrigin,
            self._referenceGearboxCrankTip_flap_worldOrigin,
        ):
            vector.flags.writeable = False
        # The link's direction at the reference pose (from the wing crank's tip to the
        # gearbox crank's tip), which the link's turn is measured from.
        self._reference_link_angle_rad = _angle_of(
            gearboxCrankTip_flap_worldOrigin - wingCrankTip_flap_worldOrigin
        )

    # --- Immutable: read only properties ---
    @property
    def linkage(self) -> crank_linkage_mod.CrankLinkage:
        return self._linkage

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    @property
    def qpos_indices(self) -> np.ndarray:
        return self._qpos_indices

    @property
    def dof_indices(self) -> np.ndarray:
        return self._dof_indices

    @property
    def signs(self) -> np.ndarray:
        return self._signs

    @property
    def handedness(self) -> float:
        return self._handedness

    @property
    def reference_linkage_crank_angle_rad(self) -> float:
        return self._reference_linkage_crank_angle_rad

    @property
    def reference_flap_angle_rad(self) -> float:
        return self._reference_flap_angle_rad

    # --- Other methods ---
    def linkage_crank_angle_rad(self, gearbox_crank_joint_angle_rad: float) -> float:
        """Returns the gearbox crank's angle as CrankLinkage measures it, from the
        gearbox crank hinge's MuJoCo joint angle.

        :param gearbox_crank_joint_angle_rad: A float representing the gearbox crank
            hinge's MuJoCo joint angle (zero at the model's reference pose), in radians.
        :return: A float representing the gearbox crank's angle as CrankLinkage measures
            it (from its flap plane's y axis toward its z axis), in radians.
        """
        # The joint turns the gearbox crank by sign times its angle in the model's flap
        # plane, and a turn in the model's flap plane is a turn of handedness times it
        # in CrankLinkage's.
        return float(
            self._reference_linkage_crank_angle_rad
            + self._handedness * self._signs[0] * gearbox_crank_joint_angle_rad
        )

    def flap_angle_rad(self, gearbox_crank_joint_angle_rad: float) -> float:
        """Returns the flap angle (the CrankLinkage's) at a gearbox crank joint angle.

        :param gearbox_crank_joint_angle_rad: A float representing the gearbox crank
            hinge's MuJoCo joint angle, in radians.
        :return: A float representing the flap angle, in radians.
        """
        # Convert to the linkage crank angle, then take CrankLinkage's flap angle there.
        return float(
            self._linkage.wing_angle(
                self.linkage_crank_angle_rad(gearbox_crank_joint_angle_rad)
            )
        )

    def _gearbox_crank_tip_position(
        self, gearbox_crank_joint_angle_rad: float
    ) -> np.ndarray:
        """Returns the gearbox crank's tip, the link's end hinge, at a gearbox crank
        joint angle.

        :param gearbox_crank_joint_angle_rad: A float representing the gearbox crank
            hinge's MuJoCo joint angle, in radians.
        :return: A (2,) ndarray of floats representing gearboxCrankTip_flap_worldOrigin,
            the gearbox crank's tip (in flap axes, relative to the world origin), in
            meters.
        """
        # The hinge turns the gearbox crank by its sign times its joint angle in the
        # flap plane.
        turn_rad = float(self._signs[0] * gearbox_crank_joint_angle_rad)
        # Turn the tip's reference offset from the gearbox axis by that much, and add it
        # back to the axis.
        return np.asarray(
            self._gearboxAxis_flap_worldOrigin
            + _rotation_2d(turn_rad)
            @ (
                self._referenceGearboxCrankTip_flap_worldOrigin
                - self._gearboxAxis_flap_worldOrigin
            ),
            dtype=float,
        )

    def _body_turns(
        self, gearbox_crank_joint_angle_rad: float
    ) -> dict[str, tuple[float, float, float]]:
        """Returns how far each moving body has turned in the model's flap plane from
        its reference pose, with the turn's first and second derivatives with respect to
        the gearbox crank's joint angle.

        Every mechanism joint's angle is its body's turn minus its parent body's turn,
        divided by the joint's sign, so these turns are all joint_angles and
        jacobian_and_hessian need.

        :param gearbox_crank_joint_angle_rad: A float representing the gearbox crank
            hinge's MuJoCo joint angle, in radians.
        :return: A dict from each body's name ("airframe", "gearbox_crank", "wing",
            "link", "mirrored_wing", and "rotor") to a tuple of three floats: its turn
            (in radians), the turn's first derivative (unitless), and its second
            derivative (per radian).
        """
        # Short names: the joints' signs, and the gearbox crank's joint angle.
        s = self._signs
        q = gearbox_crank_joint_angle_rad

        # The gearbox crank turns by s[0] * q, since its hinge turns it by its sign
        # times its joint angle. Its tip moves on a circle about the gearbox axis: the
        # tip's first derivative is its offset from the axis turned by +90 deg (times
        # s[0]), and its second is the offset reversed (the centripetal term, since s[0]
        # squared is 1.0). Its turn, first derivative, and second derivative.
        gearbox_crank_turn = (float(s[0] * q), float(s[0]), 0.0)
        # Its tip's position now.
        gearboxCrankTip_flap_worldOrigin = self._gearbox_crank_tip_position(q)
        # The tip's offset from the gearbox axis.
        gearboxCrankTip_flap_gearboxAxis = (
            gearboxCrankTip_flap_worldOrigin - self._gearboxAxis_flap_worldOrigin
        )
        # The tip's velocity per unit of q: perpendicular to the offset.
        gearboxCrankTipFirstDerivative_flap__airframe = s[0] * _perpendicular_2d(
            gearboxCrankTip_flap_gearboxAxis
        )
        # The tip's acceleration per unit of q squared: toward the axis.
        gearboxCrankTipSecondDerivative_flap__airframe = (
            -gearboxCrankTip_flap_gearboxAxis
        )

        # The wing (with its gear and wing crank) turns by the change in CrankLinkage's
        # flap angle since the reference pose, carried into the model's flap plane. The
        # gearbox crank's angle as CrankLinkage measures it.
        linkage_crank_angle_rad = self.linkage_crank_angle_rad(q)
        # CrankLinkage's flap angle there, and its first and second derivatives with
        # respect to the linkage crank angle.
        flap_rad = float(self._linkage.wing_angle(linkage_crank_angle_rad))
        flap_first = float(self._linkage.wing_angle_jacobian(linkage_crank_angle_rad))
        flap_second = float(self._linkage.wing_angle_hessian(linkage_crank_angle_rad))
        # The chain rule factor between the two crank angles: the linkage crank angle
        # changes by handedness * sign (always +1.0 or -1.0) per unit of the gearbox
        # crank's joint angle, since the joint turns the gearbox crank by sign times its
        # angle in the model's flap plane, and a reflection reverses every turn.
        # CrankLinkage's derivatives are with respect to the linkage crank angle, so
        # with respect to the joint angle the first takes this factor once and the
        # second takes it squared.
        linkage_per_joint_angle = self._handedness * s[0]
        # A turn in CrankLinkage's flap plane is a turn of handedness times it in the
        # model's (a reflection reverses it).
        wing_turn = (
            _wrap_rad(self._handedness * (flap_rad - self._reference_flap_angle_rad)),
            float(self._handedness * flap_first * linkage_per_joint_angle),
            float(self._handedness * flap_second * linkage_per_joint_angle**2),
        )

        # The wing crank's tip turns with the wing about the shoulder, by the wing's
        # turn. Its first derivative is the wing turn's first derivative times its
        # offset from the shoulder turned by +90 deg, and its second adds the wing
        # turn's second derivative times the same, minus the centripetal term (the first
        # derivative squared times the offset).
        wing_turn_rad, wing_turn_first, wing_turn_second = wing_turn
        # The wing crank tip's offset from the shoulder now: its reference offset turned
        # by the wing's turn.
        wingCrankTip_flap_shoulder = _rotation_2d(wing_turn_rad) @ (
            self._referenceWingCrankTip_flap_worldOrigin
            - self._shoulder_flap_worldOrigin
        )
        # The wing crank's tip's position now.
        wingCrankTip_flap_worldOrigin = (
            self._shoulder_flap_worldOrigin + wingCrankTip_flap_shoulder
        )
        # Its velocity and acceleration per unit of q.
        wingCrankTipFirstDerivative_flap__airframe = (
            wing_turn_first * _perpendicular_2d(wingCrankTip_flap_shoulder)
        )
        wingCrankTipSecondDerivative_flap__airframe = (
            wing_turn_second * _perpendicular_2d(wingCrankTip_flap_shoulder)
            - wing_turn_first**2 * wingCrankTip_flap_shoulder
        )

        # The link runs from the wing crank's tip to the gearbox crank's tip, so the
        # vector along it, and its derivatives, are the differences of its two ends'.
        gearboxCrankTip_flap_wingCrankTip = (
            gearboxCrankTip_flap_worldOrigin - wingCrankTip_flap_worldOrigin
        )
        linkFirstDerivative_flap__airframe = (
            gearboxCrankTipFirstDerivative_flap__airframe
            - wingCrankTipFirstDerivative_flap__airframe
        )
        linkSecondDerivative_flap__airframe = (
            gearboxCrankTipSecondDerivative_flap__airframe
            - wingCrankTipSecondDerivative_flap__airframe
        )
        # The link's turn is its direction's angle now minus at the reference pose. A
        # vector's angle changes at (vector x vector') / |vector|^2, and the second
        # derivative differentiates that quotient (the link's length is fixed, so its
        # dot product with its own derivative is zero to round off, but the term is kept
        # for generality). The link's length squared, the denominator of the angle's
        # derivatives.
        link_length_squared = float(
            gearboxCrankTip_flap_wingCrankTip @ gearboxCrankTip_flap_wingCrankTip
        )
        # The link's turn, first derivative, and second derivative.
        link_turn = (
            _wrap_rad(
                _angle_of(gearboxCrankTip_flap_wingCrankTip)
                - self._reference_link_angle_rad
            ),
            _cross_2d(
                gearboxCrankTip_flap_wingCrankTip, linkFirstDerivative_flap__airframe
            )
            / link_length_squared,
            _cross_2d(
                gearboxCrankTip_flap_wingCrankTip, linkSecondDerivative_flap__airframe
            )
            / link_length_squared
            - 2.0
            * float(
                gearboxCrankTip_flap_wingCrankTip @ linkFirstDerivative_flap__airframe
            )
            * _cross_2d(
                gearboxCrankTip_flap_wingCrankTip, linkFirstDerivative_flap__airframe
            )
            / link_length_squared**2,
        )

        # The mirrored wing turns the other way from the wing (the 1:1 gear mesh
        # reverses it), and the rotor turns at rotor_direction * gear_ratio times the
        # gearbox crank, at a constant ratio, so its second derivative is zero.
        rotor_ratio = self._rotor_direction * self._linkage.gear_ratio
        # Every body's turn, first derivative, and second derivative. The airframe
        # doesn't turn in this mechanism's coordinates (it is every body's reference).
        return {
            "airframe": (0.0, 0.0, 0.0),
            "gearbox_crank": gearbox_crank_turn,
            "wing": wing_turn,
            "link": link_turn,
            "mirrored_wing": (-wing_turn[0], -wing_turn[1], -wing_turn[2]),
            "rotor": (
                rotor_ratio * gearbox_crank_turn[0],
                rotor_ratio * gearbox_crank_turn[1],
                0.0,
            ),
        }

    def _joint_bodies(self) -> list[tuple[str, str]]:
        """Returns each mechanism joint's body and parent body, in joint_names's order.

        :return: A list of tuples of two strs: the body the joint turns, and the body it
            turns relative to.
        """
        joints = [
            # The gearbox crank's hinge turns the gearbox crank on the airframe.
            ("gearbox_crank", "airframe"),
            # The link's hinge on the wing crank turns the link on the wing.
            ("link", "wing"),
            # The link's end bearing turns with the gearbox crank (its inner ring on the
            # gearbox crank's tip), on the link.
            ("gearbox_crank", "link"),
            # The wing's hinge turns the wing on the airframe.
            ("wing", "airframe"),
        ]
        if self._has_mirrored_wing:
            joints.append(("mirrored_wing", "airframe"))
        if self._has_rotor:
            joints.append(("rotor", "airframe"))
        return joints

    def joint_angles(self, gearbox_crank_joint_angle_rad: float) -> np.ndarray:
        """Returns every mechanism joint's angle at a gearbox crank joint angle.

        :param gearbox_crank_joint_angle_rad: A float representing the gearbox crank
            hinge's MuJoCo joint angle, in radians.
        :return: A (N,) ndarray of floats representing the joint angles, in radians, in
            the order of joint_names.
        """
        # Every body's turn at this gearbox crank joint angle.
        turns = self._body_turns(gearbox_crank_joint_angle_rad)
        # Each joint's angle is its body's turn minus its parent's, divided by the
        # joint's sign.
        return np.array(
            [
                (turns[body][0] - turns[parent][0]) / sign
                for (body, parent), sign in zip(self._joint_bodies(), self._signs)
            ],
            dtype=float,
        )

    def jacobian_and_hessian(
        self, gearbox_crank_joint_angle_rad: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns every mechanism joint angle's first and second derivatives with
        respect to the gearbox crank's joint angle, analytically.

        :param gearbox_crank_joint_angle_rad: A float representing the gearbox crank
            hinge's MuJoCo joint angle, in radians.
        :return: A tuple of two (N,) ndarrays of floats: the first derivatives
            (unitless) and the second derivatives (per radian), in the order of
            joint_names.
        """
        # Every body's turn and its derivatives at this gearbox crank joint angle.
        turns = self._body_turns(gearbox_crank_joint_angle_rad)
        # Each joint's body, parent body, and sign.
        joints = list(zip(self._joint_bodies(), self._signs))
        # Each joint's derivatives are its body's turn's derivatives minus its parent's,
        # divided by the joint's sign, the same difference as its angle. The first
        # derivatives (each turn's entry 1).
        jacobian = np.array(
            [
                (turns[body][1] - turns[parent][1]) / sign
                for (body, parent), sign in joints
            ],
            dtype=float,
        )
        # The second derivatives (each turn's entry 2).
        hessian = np.array(
            [
                (turns[body][2] - turns[parent][2]) / sign
                for (body, parent), sign in joints
            ],
            dtype=float,
        )
        return jacobian, hessian
