"""Contains the RobotDescription, RobotDrive, RobotSensor, and RobotSensorNoise classes,
which load a robot's MuJoCo model from its CAD export and Ptera Software's overlay, and
add its sensors' noise.

A robot's folder (for example, robots/faav/) holds its CAD export (an MJCF file, with
its meshes), Ptera Software's overlay (a JSON file that names the parts of the export
the model uses and says what Ptera Software adds to it), and the files the overlay
points to. The export stays exactly as the CAD tool writes it, so a re-export changes
nothing else. RobotDescription reads them and builds the model. It removes the soft
equality constraints the overlay lists, since each drive's linkage is made exact instead
(see MuJoCoCrankLinkageJoints). It welds the joints the overlay lists, at their CAD
pose, by removing them. It frees the base body, with a free joint. For each drive (a
motor and crank linkage), it builds the drive's CrankLinkage from its crank linkage file
and powertrain file, checks the CAD's linkage against it, and builds the drive's
MuJoCoCrankLinkageJoints. It adds the sensors file's sensors. It sets the model's
gravity to zero, since gravity is a property of each run (an OperatingPoint's g_E), not
of the robot: whoever runs the model sets model.opt.gravity, which the IMUs'
accelerometers read against.

The CAD's linkage must match its crank linkage file. A dimension that differs by 1
micrometer or more raises a ValueError naming it, since the file is the source of the
linkage's geometry and the CAD should be corrected, or the file. A smaller difference is
the export's own float precision: the loader moves the link's bodies by that much so
every dimension is exactly the file's (the linkage then stays exact to round off), and
warns, listing what it moved.

The overlay's format (format_version 1). Paths are relative to the overlay file.

The overlay's top level entries. "format_version" is 1. "mjcf_path" is the CAD export's
MJCF file. "cad_axes" is the CAD's design axes, which must be "FRD", the abbreviation
for body axes (front, right, down) defined in docs/AXES_POINTS_AND_FRAMES.md: x forward,
y right, z down, the same directions as Ptera Software's body axes. "base_body" is the
name of the body the free joint goes on (the airframe). "removed_equalities" lists the
names of the export's equality constraints to remove, and "welded_joints" the names of
the joints to weld at their CAD pose. "drives" lists the drives, one per motor and crank
linkage.

Each drive's entries. "name" is the drive's name. "side" is "left" or "right", the side
of the wing its linkage drives, which sets the CrankLinkage's outboard direction (-y or
+y in body axes; up is -z for both). "crank_linkage_path" is its crank linkage file, and
"powertrain_path" its powertrain file (its gearbox's gear_ratio, and its motor's rotor
inertia, mass, and center of mass offset). "joints" holds the CAD's joint names for
"gearbox_crank", "link_on_wing_crank", "link_on_gearbox_crank", and "wing", and
optionally "mirrored_wing" (a wing driven through a 1:1 gear mesh).

A drive's optional "rotor" block splits the CAD's one piece motor into a stator and a
spinning rotor body: "motor_body" is the CAD motor body, "gearbox_body" is the gearbox
body (it marks which way along the motor's axis the output is), and "direction" is 1 if
the rotor turns the same way as the gearbox crank in the flap plane, or -1 if not.

A drive's optional "wings" list gives each wing's masses, one entry per wing it flaps.
"joint" is "wing" or "mirrored_wing", which wing it is. Each part's mass and flap
inertia are in the overlay's "wings_path" file (the robot's wings file, for example
faav_mujoco_wings.json, required when a drive has wings): its "drive_wings" list has one
entry per drive, in the drives' order, whose "leading_edge" and "membrane" blocks each
give a "mass_kg" and a "flap_inertia_kg_m2" for every wing the drive flaps (the same
file gives multibody_airplane each drive's wing shape and meshing). "root_body" is the
CAD body that carries the wing's root frame (and its aerodynamic loads). The root
frame's origin is the wing's leading edge root, its x axis points aft, and its y axis
points along the span, outboard (the Ptera Software Wing's wing axes' x and y axes),
which the loader checks with the wings level. It is the MuJoCo site
ptera_<drive>_<joint>_root. Its origin is the root body's origin moved by the optional
"root_offset_m" (the position of the root frame's origin relative to the root body's
origin, in the root body's axes, zeros by default). Its axes are given by the optional
"root_angles_izyx_deg" (the angles describing the orientation of the root frame's axes
relative to the root body's axes, intrinsic zy'x"), best stated from a CAD part whose
frame is exact (the FAAV's sleeves). They are cross checked against the axes derived
from the wing's parts: y along the leading edge part's length (its least inertia axis)
and x perpendicular to it in the membrane's plane (the membrane's greatest inertia axis
is the plane's normal). A difference over 1 deg warns, since the derived axes are biased
by the parts' fittings (0.24 deg on the FAAV). Without the angles, the derived axes are
used, and each must then be clearly separated from the part's other principal axes.
"leading_edge" and "membrane" each name the part's CAD "body" and its "mass_source"
(RobotDrive.wing_part_bodies keeps each wing's two bodies, which multibody_airplane
slices the wing's shape from): "cad" keeps the CAD's mass and inertia, and "cad_shape"
keeps the CAD's shape and center of mass with the parameter file's mass (the inertia
scaled with it). A "mass_kg" or "flap_inertia_kg_m2" of NaN in the parameter file
(JSON's NaN token, which Python's json module reads) means the file gives none. That is
allowed with "cad", which doesn't use the file's mass, and is reported as not given, but
a NaN "mass_kg" with "cad_shape" raises a ValueError, since there is no mass to scale
to. Every load warns with a report of each part's CAD and parameter file masses and
inertias about the hinge, and the motor's split.

The overlay's optional "surfaces" list names the robot's CAD surfaces (a tail's): each
entry's "name" (which the robot's wings file refers to it by) and its CAD "bodies",
which multibody_airplane.cad_surface_wings measures its Wing from
(RobotDescription.surface_bodies). So the overlay holds every CAD body name the robot
model uses, and a CAD re-export changes only the overlay. A missing body or a repeated
name raises a ValueError.

The overlay's optional "sensors_path" entry is the robot's sensors file (for example
faav_sensors.json), which places its sensors. Its "sensors" list has one entry per
sensor. "name" is the sensor's name (the hardware's, so a controller reads the same
names in simulation and on the robot), which names its MuJoCo site and, with a suffix,
its MuJoCo sensors. "type" is "imu" or "gps". "body" is the CAD body (the part) it is
mounted on. "offset_m" is the position of the sensor's origin relative to the part's
origin, in the part's axes, in meters. "angles_izyx_deg" are the angles describing the
orientation of the sensor's axes relative to the part's axes using an intrinsic zy'x"
sequence, in degrees. With both zero, the sensor is at the part's origin with the part's
axes, so moving the part in the CAD moves the sensor; the offsets move it without
touching the CAD (for example, to the chip's real place on its board). "sample_rate_hz"
is its sample rate. Moving a sensor moves only where it measures, not the part's mass.
Every load warns with each sensor's place, from the world origin and from CgP1. An IMU
reads its gyro (its angular velocity, in radians per second), its accelerometer (its
acceleration minus the model's gravity, in meters per second squared), both in the
sensor's axes, and its framequat (its axes' orientation relative to MuJoCo's world axes,
a scalar first quaternion). A GPS reads its framepos (its position relative to the world
origin, in meters) and its framelinvel (its velocity observed from the world frame, in
meters per second), both in MuJoCo's world axes (docs/MUJOCO_CONVENTIONS.md gives their
map to the Earth axes).

A sensor's optional "noise" block gives its noise, all off (zero) unless given, which
RobotSensorNoise adds to the readings during a run from a seeded random generator, so
runs repeat. An IMU's keys are the white noise densities from its datasheet,
"gyro_noise_density_rad_s_per_sqrt_hz" and
"accelerometer_noise_density_m_s2_per_sqrt_hz" (each sample's standard deviation is the
density times the square root of the sample rate), the standard deviations of the
constant biases drawn once per run, "gyro_bias_std_rad_s" and
"accelerometer_bias_std_m_s2", and the bias random walks (bias instability),
"gyro_bias_random_walk_rad_s_per_sqrt_s" and
"accelerometer_bias_random_walk_m_s2_per_sqrt_s" (each sample's step is the random walk
times the square root of the sample period). Each is one number, the same on all three
axes. Its framequat stays noiseless, since a real IMU doesn't measure its orientation
(it is there to check an attitude filter against). A GPS's keys are lists of three
numbers, one per MuJoCo world axis: "position_noise_std_m" and "velocity_noise_std_m_s"
(each sample's standard deviations) and "position_bias_std_m" (the standard deviations
of a constant position bias drawn once per run). An unknown key raises a ValueError, so
a typo isn't silently ignored.

The model's CgP1 marker is computed: the robot's center of mass with every drive's wings
level (flap angle zero) on the upstroke. It is computed once, on load, and is then a
fixed point on the airframe. During a run, the robot's real center of mass moves around
it as the wings flap. CgP1 is the point Ptera Software takes the moments and moment
coefficients about, so it is kept near the center of mass.

The overlay's optional "datum" block fixes the robot's datum: a point and axes on the
airframe that the user chooses, which never moves. "body" is the CAD body it is on,
which must be fixed to the base body (no joint between them). "offset_m" is the position
of the datum's origin relative to the body's origin, in the body's axes, and
"angles_izyx_deg" the angles describing the orientation of the datum's axes relative to
the body's axes (intrinsic zy'x"). Without the block, the datum is the base body's
origin and axes. The loader adds a site named ptera_datum there, and every load of an
overlay with the block warns with CgP1, each wing's leading edge root, and each sensor
relative to the datum (in the datum's axes, with the wings level), so a change to the
masses or the export shows against a fixed mark.

With a datum block, the loader also moves the whole robot (the base body's pose, which
its free joint starts from) so that, at the reference pose, the datum's origin is
MuJoCo's world origin and its axes are the world axes. Every world quantity is then
measured from the datum, and where the CAD tool puts its own origin, or how it turns the
assembly, no longer matters. The datum's axes must then be FRD, since they become the
axes the "cad_axes" entry describes. The loader also makes the datum the base body's own
frame (moving everything attached to the base body into a frame that keeps its place),
so the free joint's state is the datum's: its position is the datum's origin, and its
orientation and angular velocity are the datum's axes', the robot's body axes. Without
the block, the robot stays where the CAD puts it, and the base body keeps its own frame.

The datum block's optional "mesh_extents_m" checks that the datum's body is the part it
should be, placed as it should be: the lowest and highest coordinates of the body's mesh
vertices along each of the datum's axes, in meters, as [[x_min, x_max], [y_min, y_max],
[z_min, z_max]]. For a datum part that reaches different distances along its axes' six
directions, a turned, flipped, swapped, or offset frame changes these extents. An extent
more than "mesh_tolerance_m" (default 0.5 mm) from the given one raises a ValueError, as
does a datum body with no mesh.

Vector-valued names here follow docs/AXES_POINTS_AND_FRAMES.md, with the informal
lowercase IDs that _mujoco_crank_linkage_joints.py defines: world (MuJoCo's world axes,
read at the reference pose), worldOrigin (its origin), and the linkage's points
gearboxAxis, shoulder, gearboxCrankTip, and wingCrankTip. This module adds datum (the
robot's datum's axes, and its origin as a point) and part (a sensor's or the datum's CAD
body's axes, with partOrigin its origin).
"""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import _mujoco_crank_linkage_joints, _transformations
from . import crank_linkage as crank_linkage_mod

# The overlay format this module reads.
_FORMAT_VERSION = 1

# The linkage differences, in meters, at and above which the CAD and the crank linkage
# file count as describing different linkages (a ValueError). Smaller differences are
# the export's float precision, and are snapped to the file's.
_SNAP_LIMIT = 1e-6

# The linkage differences, in meters, below which the CAD and the crank linkage file
# count as equal (round off), so nothing is moved or reported.
_ROUND_OFF = 1e-12

# The CrankLinkage's outboard direction for each side, and its up direction, in body
# axes (FRD, as docs/AXES_POINTS_AND_FRAMES.md abbreviates them).
_OUTBOARD_DIRECTIONS = {
    "left": np.array([0.0, -1.0, 0.0], dtype=float),
    "right": np.array([0.0, 1.0, 0.0], dtype=float),
}
_UP_DIRECTION = np.array([0.0, 0.0, -1.0], dtype=float)

# The keys each drive's "joints" must name, and the one it may name.
_REQUIRED_DRIVE_JOINTS = (
    "gearbox_crank",
    "link_on_wing_crank",
    "link_on_gearbox_crank",
    "wing",
)
_OPTIONAL_DRIVE_JOINTS = ("mirrored_wing",)

# The keys each sensor type's noise block may have, and how many numbers each takes (1
# for one number on all three axes, 3 for one per axis). See this module's docstring.
_SENSOR_NOISE_KEYS = {
    "imu": {
        "gyro_noise_density_rad_s_per_sqrt_hz": 1,
        "gyro_bias_std_rad_s": 1,
        "gyro_bias_random_walk_rad_s_per_sqrt_s": 1,
        "accelerometer_noise_density_m_s2_per_sqrt_hz": 1,
        "accelerometer_bias_std_m_s2": 1,
        "accelerometer_bias_random_walk_m_s2_per_sqrt_s": 1,
    },
    "gps": {
        "position_noise_std_m": 3,
        "position_bias_std_m": 3,
        "velocity_noise_std_m_s": 3,
    },
}

# The least ratio between neighboring principal moments of inertia for a wing part's
# least or greatest inertia axis to be used for the wing root frame (the FAAV's leading
# edge has 6.3e3, and its membrane 1.24).
_PRINCIPAL_SEPARATION = 1.1

# The largest angle, in degrees, between a wing's given root frame axes and those
# derived from its parts before the load warns. The derived axes are biased by the
# parts' fittings (0.24 deg on the FAAV), so this only catches given angles that are
# wrong.
_ROOT_CROSS_CHECK_TOLERANCE_DEG = 1.0

# The name of the MuJoCo site the loader adds at the robot's datum.
_DATUM_SITE = "ptera_datum"

# The default tolerance, in meters, of the datum mesh check (the datum block's
# "mesh_tolerance_m").
_DATUM_MESH_TOLERANCE = 5e-4

# The MuJoCo sensors each sensor type gets, as (reading, MuJoCo sensor type) pairs, all
# on the sensor's site. Each MuJoCo sensor is named "<sensor name>_<reading>". See this
# module's docstring for each reading's axes and units.
_SENSOR_READINGS = {
    "imu": (
        ("gyro", mujoco.mjtSensor.mjSENS_GYRO),
        ("accelerometer", mujoco.mjtSensor.mjSENS_ACCELEROMETER),
        ("framequat", mujoco.mjtSensor.mjSENS_FRAMEQUAT),
    ),
    "gps": (
        ("framepos", mujoco.mjtSensor.mjSENS_FRAMEPOS),
        ("framelinvel", mujoco.mjtSensor.mjSENS_FRAMELINVEL),
    ),
}


def _read_json(path: Path, what: str) -> dict[str, Any]:
    """Returns a JSON file's top level object.

    :param path: The file's path.
    :param what: What the file is, for error messages.
    :return: The parsed dict.
    """
    if not path.is_file():
        raise ValueError(f"The {what} {path} doesn't exist.")
    contents = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(contents, dict):
        raise ValueError(f"The {what} {path} must hold a JSON object.")
    return contents


def _require(
    mapping: dict[str, Any], key: str, kind: type | tuple[type, ...], where: str
) -> Any:
    """Returns a required entry of a parsed JSON object, checked for its type.

    :param mapping: The parsed JSON object.
    :param key: The entry's key.
    :param kind: The type (or types) the entry must have.
    :param where: Where the object came from, for error messages.
    :return: The entry.
    """
    if key not in mapping:
        raise ValueError(f'{where} has no "{key}".')
    value = mapping[key]
    if not isinstance(value, kind):
        raise ValueError(
            f'{where}\'s "{key}" has the wrong type ({type(value).__name__}).'
        )
    return value


def _crank_linkage_from_files(
    crank_linkage_path: Path, powertrain_path: Path
) -> crank_linkage_mod.CrankLinkage:
    """Returns a CrankLinkage built from a crank linkage file and a powertrain file.

    It exists because the robot model's loader needs the same CrankLinkage the flap
    driven examples build, from the same files, and those examples build it inline.

    :param crank_linkage_path: The crank linkage file (its dimensions and wing crank
        angle offset).
    :param powertrain_path: The powertrain file (its gearbox's gear_ratio).
    :return: The CrankLinkage.
    """
    crank_file = _read_json(crank_linkage_path, "crank linkage file")
    powertrain_file = _read_json(powertrain_path, "powertrain file")
    where = f"The crank linkage file {crank_linkage_path}"
    gearbox = _require(
        powertrain_file, "gearbox", dict, f"The powertrain file {powertrain_path}"
    )
    return crank_linkage_mod.CrankLinkage(
        gearbox_to_shoulder_y=_require(
            crank_file, "gearbox_to_shoulder_y_m", (int, float), where
        ),
        gearbox_to_shoulder_z=_require(
            crank_file, "gearbox_to_shoulder_z_m", (int, float), where
        ),
        wing_crank_length=_require(
            crank_file, "wing_crank_length_m", (int, float), where
        ),
        wing_crank_angle_offset_rad=np.deg2rad(
            _require(crank_file, "wing_crank_angle_offset_deg", (int, float), where)
        ),
        gearbox_crank_length=_require(
            crank_file, "gearbox_crank_length_m", (int, float), where
        ),
        linkage_length=_require(crank_file, "linkage_length_m", (int, float), where),
        gear_ratio=_require(
            gearbox,
            "gear_ratio",
            (int, float),
            f"The powertrain file {powertrain_path}'s gearbox",
        ),
    )


class _ReferencePose:
    """A compiled MjSpec, read at its reference pose, with a way to move its bodies.

    It exists because snapping a linkage moves bodies one step at a time, and each step
    needs the pose the previous one left.
    """

    __slots__ = ("spec", "model", "data")

    def __init__(self, spec: mujoco.MjSpec) -> None:
        """The initialization method.

        :param spec: The MjSpec to compile and read.
        :return: None
        """
        self.spec = spec
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        # Forward kinematics at qpos0, the reference pose.
        mujoco.mj_kinematics(self.model, self.data)

    def anchor_world_worldOrigin(self, joint: str) -> np.ndarray:
        """Returns a joint's anchor (in world axes, relative to the world origin).

        :param joint: The joint's name.
        :return: A (3,) ndarray of floats representing the anchor, in meters.
        """
        return np.asarray(
            self.data.xanchor[self.model.joint(joint).id], dtype=float
        ).copy()

    def body_of(self, joint: str) -> str:
        """Returns the name of the body a joint moves.

        :param joint: The joint's name.
        :return: The body's name.
        """
        return str(
            self.model.body(self.model.jnt_bodyid[self.model.joint(joint).id]).name
        )

    def moved(
        self,
        body_name: str,
        R_act_world: np.ndarray,
        about_world_worldOrigin: np.ndarray,
        translation_world: np.ndarray,
    ) -> _ReferencePose:
        """Moves a body (and so its subtree) rigidly, and returns the new pose.

        :param body_name: The body's name.
        :param R_act_world: A (3,3) ndarray of floats representing the active rotation
            to apply, in world axes.
        :param about_world_worldOrigin: A (3,) ndarray of floats representing the point
            the rotation is about (in world axes, relative to the world origin), in
            meters.
        :param translation_world: A (3,) ndarray of floats representing the translation
            to apply after the rotation (in world axes), in meters.
        :return: The _ReferencePose of the recompiled spec.
        """
        model, data = self.model, self.data
        # The body's index in the compiled model, and its parent body's. A body's
        # position and orientation in the MJCF are relative to its parent, so the
        # parent's pose is needed to write the moved body back.
        body_id = model.body(body_name).id
        parent_id = model.body_parentid[body_id]
        # The parent's orientation (the passive rotation from its axes to world axes,
        # MuJoCo's xmat) and position (MuJoCo's xpos), at the reference pose.
        R_pas_parent_to_world = data.xmat[parent_id].reshape(3, 3)
        parentOrigin_world_worldOrigin = data.xpos[parent_id]
        # The body's new origin in world axes: its current origin's offset from the
        # pivot point, turned by the rotation, put back at the pivot, then translated.
        newBodyOrigin_world_worldOrigin = (
            about_world_worldOrigin
            + R_act_world @ (data.xpos[body_id] - about_world_worldOrigin)
            + translation_world
        )
        # The body's new orientation in world axes: its current orientation (the passive
        # rotation from its axes to world axes) turned by the rotation. A translation
        # doesn't change orientation.
        R_pas_body_to_world = R_act_world @ data.xmat[body_id].reshape(3, 3)
        # The spec's entry for the body, which is what gets edited and recompiled.
        body = self.spec.body(body_name)
        # The new position relative to the parent, in the parent's axes, as the MJCF
        # holds it: the offset from the parent's origin, turned from world axes into the
        # parent's axes (the transpose of the parent's passive rotation).
        body.pos = R_pas_parent_to_world.T @ (
            newBodyOrigin_world_worldOrigin - parentOrigin_world_worldOrigin
        )
        # The new orientation relative to the parent: the passive rotation from the
        # body's axes to the parent's axes (body to world, then world to parent),
        # converted to the scalar first quaternion the MJCF holds.
        quat = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(
            quat, (R_pas_parent_to_world.T @ R_pas_body_to_world).flatten()
        )
        # The export orients bodies with euler angles, which take precedence over quat,
        # so switch the body to quat.
        body.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
        body.quat = quat
        # Recompile, so the next move reads the pose this one left. The body's subtree
        # moves with it, since its children are placed relative to it.
        return _ReferencePose(self.spec)


def _snap_linkage(
    spec: mujoco.MjSpec,
    linkage: crank_linkage_mod.CrankLinkage,
    joints: dict[str, str],
    outboardDirection_world: np.ndarray,
    upDirection_world: np.ndarray,
    drive_name: str,
) -> list[str]:
    """Checks a drive's CAD linkage against its CrankLinkage, and snaps differences
    under the snap limit (the export's float precision) so every dimension is exactly
    the CrankLinkage's.

    It exists because the exact linkage needs the CAD's reference pose on the
    CrankLinkage's kinematics to round off, and a CAD export's lengths carry float noise
    (about 0.1 micrometer for the FAAV) that the parameter file can't remove.

    :param spec: The MjSpec, changed in place.
    :param linkage: The drive's CrankLinkage.
    :param joints: The drive's CAD joint names.
    :param outboardDirection_world: A (3,) ndarray of floats representing the
        CrankLinkage's outboard direction (in world axes).
    :param upDirection_world: A (3,) ndarray of floats representing the CrankLinkage's
        up direction (in world axes).
    :param drive_name: The drive's name, for messages.
    :return: A list of strs describing what was snapped (empty if nothing was).
    """
    pose = _ReferencePose(spec)
    hingeAxisDirection_world = np.asarray(
        pose.data.xaxis[pose.model.joint(joints["gearbox_crank"]).id], dtype=float
    ).copy()

    def in_plane(vector: np.ndarray) -> np.ndarray:
        # The vector's part in the flap plane (perpendicular to the hinges' axes).
        return np.asarray(
            vector - (vector @ hingeAxisDirection_world) * hingeAxisDirection_world,
            dtype=float,
        )

    def signed_angle_rad(u: np.ndarray, v: np.ndarray) -> float:
        # The angle from u to v in the flap plane, positive about the hinges' axis.
        u, v = in_plane(u), in_plane(v)
        return float(np.arctan2(np.cross(u, v) @ hingeAxisDirection_world, u @ v))

    # The CAD's four linkage points at the reference pose.
    gearboxAxis_world_worldOrigin = pose.anchor_world_worldOrigin(
        joints["gearbox_crank"]
    )
    shoulder_world_worldOrigin = pose.anchor_world_worldOrigin(joints["wing"])
    wingCrankTip_world_worldOrigin = pose.anchor_world_worldOrigin(
        joints["link_on_wing_crank"]
    )
    gearboxCrankTip_world_worldOrigin = pose.anchor_world_worldOrigin(
        joints["link_on_gearbox_crank"]
    )
    # The CrankLinkage's gearbox to shoulder offset, in world axes.
    shoulder_world_gearboxAxis = (
        linkage.gearbox_to_shoulder_y * outboardDirection_world
        + linkage.gearbox_to_shoulder_z * upDirection_world
    )
    # Every difference between the CAD and the CrankLinkage, in meters.
    differences = {
        "the gearbox to shoulder offset": float(
            np.linalg.norm(
                in_plane(shoulder_world_worldOrigin - gearboxAxis_world_worldOrigin)
                - shoulder_world_gearboxAxis
            )
        ),
        "the gearbox crank length": abs(
            float(
                np.linalg.norm(
                    in_plane(
                        gearboxCrankTip_world_worldOrigin
                        - gearboxAxis_world_worldOrigin
                    )
                )
            )
            - linkage.gearbox_crank_length
        ),
        "the wing crank length": abs(
            float(
                np.linalg.norm(
                    in_plane(
                        wingCrankTip_world_worldOrigin - shoulder_world_worldOrigin
                    )
                )
            )
            - linkage.wing_crank_length
        ),
        "the link length": abs(
            float(
                np.linalg.norm(
                    in_plane(
                        gearboxCrankTip_world_worldOrigin
                        - wingCrankTip_world_worldOrigin
                    )
                )
            )
            - linkage.linkage_length
        ),
    }
    too_far = {key: value for key, value in differences.items() if value >= _SNAP_LIMIT}
    if too_far:
        listed = "; ".join(
            f"{key} by {value * 1e3:.4f} mm" for key, value in too_far.items()
        )
        raise ValueError(
            f'The drive "{drive_name}"\'s CAD linkage differs from its crank linkage file: '
            f"{listed}. Correct the crank linkage file (or the CAD) so they agree."
        )
    if max(differences.values()) < _ROUND_OFF:
        return []

    report = []
    link_body = pose.body_of(joints["link_on_wing_crank"])
    link_end_body = pose.body_of(joints["link_on_gearbox_crank"])
    gearbox_crank_body = pose.body_of(joints["gearbox_crank"])
    identity = np.eye(3, dtype=float)

    # Step 1, the wing crank's length: slide the link body along the wing crank, keeping
    # the wing (and so the shoulder and the flap angle) where the CAD has it.
    wingCrankTip_world_shoulder = in_plane(
        wingCrankTip_world_worldOrigin - shoulder_world_worldOrigin
    )
    wing_crank_slide = linkage.wing_crank_length - float(
        np.linalg.norm(wingCrankTip_world_shoulder)
    )
    pose = pose.moved(
        link_body,
        identity,
        wingCrankTip_world_worldOrigin,
        wing_crank_slide
        * wingCrankTip_world_shoulder
        / np.linalg.norm(wingCrankTip_world_shoulder),
    )
    report.append(
        f"the link slid {wing_crank_slide * 1e6:+.3f} um along the wing crank"
    )

    # Step 2, the link's length: slide the link's end bearing body along the link.
    wingCrankTip_world_worldOrigin = pose.anchor_world_worldOrigin(
        joints["link_on_wing_crank"]
    )
    gearboxCrankTip_world_worldOrigin = pose.anchor_world_worldOrigin(
        joints["link_on_gearbox_crank"]
    )
    gearboxCrankTip_world_wingCrankTip = in_plane(
        gearboxCrankTip_world_worldOrigin - wingCrankTip_world_worldOrigin
    )
    link_slide = linkage.linkage_length - float(
        np.linalg.norm(gearboxCrankTip_world_wingCrankTip)
    )
    pose = pose.moved(
        link_end_body,
        identity,
        gearboxCrankTip_world_worldOrigin,
        link_slide
        * gearboxCrankTip_world_wingCrankTip
        / np.linalg.norm(gearboxCrankTip_world_wingCrankTip),
    )
    report.append(
        f"the link's end bearing slid {link_slide * 1e6:+.3f} um along the link"
    )

    # Step 3, the gearbox axis: at the CrankLinkage's offset from the shoulder, keeping
    # its position along the hinges' axis.
    gearboxAxis_world_worldOrigin = pose.anchor_world_worldOrigin(
        joints["gearbox_crank"]
    )
    newGearboxAxis_world_worldOrigin = (
        shoulder_world_worldOrigin - shoulder_world_gearboxAxis
    )
    newGearboxAxis_world_worldOrigin = (
        newGearboxAxis_world_worldOrigin
        + (
            (gearboxAxis_world_worldOrigin - newGearboxAxis_world_worldOrigin)
            @ hingeAxisDirection_world
        )
        * hingeAxisDirection_world
    )
    gearbox_shift_world = (
        newGearboxAxis_world_worldOrigin - gearboxAxis_world_worldOrigin
    )
    pose = pose.moved(
        gearbox_crank_body, identity, gearboxAxis_world_worldOrigin, gearbox_shift_world
    )
    report.append(
        f"the gearbox crank moved {np.linalg.norm(gearbox_shift_world) * 1e6:.3f} um"
    )

    # Step 4, the gearbox crank's tip: where the gearbox crank's circle about the
    # gearbox axis meets the link's circle about the wing crank's tip, the intersection
    # nearest the old tip. Then turn the link about its wing crank hinge, and the
    # gearbox crank about its axis, so they meet there.
    #
    # The three points after steps 1 to 3.
    gearboxAxis_world_worldOrigin = pose.anchor_world_worldOrigin(
        joints["gearbox_crank"]
    )
    wingCrankTip_world_worldOrigin = pose.anchor_world_worldOrigin(
        joints["link_on_wing_crank"]
    )
    gearboxCrankTip_world_worldOrigin = pose.anchor_world_worldOrigin(
        joints["link_on_gearbox_crank"]
    )
    # The line between the two circles' centers (the gearbox axis and the wing crank's
    # tip), in the flap plane, and its length.
    between_world = in_plane(
        wingCrankTip_world_worldOrigin - gearboxAxis_world_worldOrigin
    )
    distance = float(np.linalg.norm(between_world))
    # The two circles' radii: the gearbox crank's length (about the gearbox axis) and
    # the link's length (about the wing crank's tip), both from the CrankLinkage.
    r_crank, r_link = linkage.gearbox_crank_length, linkage.linkage_length
    # The standard two circle construction. An intersection point is a along the line
    # between the centers (from the gearbox axis) and h across it. Since it is r_crank
    # from the gearbox axis, a^2 + h^2 = r_crank^2, and since it is r_link from the wing
    # crank's tip, (distance - a)^2 + h^2 = r_link^2. Subtracting the two gives a, and
    # either then gives h.
    a = (r_crank**2 - r_link**2 + distance**2) / (2.0 * distance)
    # h is zero when the circles just touch (the linkage at a dead center), and the max
    # guards against round off making r_crank^2 - a^2 slightly negative there.
    h = float(np.sqrt(max(r_crank**2 - a**2, 0.0)))
    # Unit vectors along the line between the centers, and across it in the flap plane
    # (the hinges' axis crossed with the along direction).
    along_world = between_world / distance
    across_world = np.cross(hingeAxisDirection_world, along_world)
    # Two circles generally cross at two points, mirror images across the line between
    # their centers: the linkage's two assembly branches (the link above or below that
    # line). Both are kept as candidates.
    candidates = [
        gearboxAxis_world_worldOrigin + a * along_world + h * across_world,
        gearboxAxis_world_worldOrigin + a * along_world - h * across_world,
    ]
    # Keep the one nearest the CAD's own gearbox crank tip. A snap moves the tip by
    # under a micrometer, so the CAD's branch is the candidate that close to it, and the
    # other branch is millimeters away, so the mechanism never flips to its other
    # assembly.
    newGearboxCrankTip_world_worldOrigin = min(
        candidates,
        key=lambda candidate: float(
            np.linalg.norm(in_plane(candidate - gearboxCrankTip_world_worldOrigin))
        ),
    )
    # How far the link must turn about its wing crank hinge to carry its end from the
    # old tip to the new one.
    link_turn_rad = signed_angle_rad(
        gearboxCrankTip_world_worldOrigin - wingCrankTip_world_worldOrigin,
        newGearboxCrankTip_world_worldOrigin - wingCrankTip_world_worldOrigin,
    )
    # How far the gearbox crank must turn about the gearbox axis to point at the new
    # tip, so the crank arm and the link's end bearing stay together.
    crank_turn_rad = signed_angle_rad(
        gearboxCrankTip_world_worldOrigin - gearboxAxis_world_worldOrigin,
        newGearboxCrankTip_world_worldOrigin - gearboxAxis_world_worldOrigin,
    )

    def rotation(angle_rad: float) -> np.ndarray:
        # The active rotation by an angle about the hinges' axis.
        quat = np.zeros(4, dtype=float)
        mujoco.mju_axisAngle2Quat(quat, hingeAxisDirection_world, angle_rad)
        matrix = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(matrix, quat)
        return matrix.reshape(3, 3)

    pose = pose.moved(
        link_body,
        rotation(link_turn_rad),
        wingCrankTip_world_worldOrigin,
        np.zeros(3, dtype=float),
    )
    pose = pose.moved(
        gearbox_crank_body,
        rotation(crank_turn_rad),
        gearboxAxis_world_worldOrigin,
        np.zeros(3, dtype=float),
    )
    report.append(
        f"the link turned {np.rad2deg(link_turn_rad) * 3600.0:+.3f} arcsec and the "
        f"gearbox crank {np.rad2deg(crank_turn_rad) * 3600.0:+.3f} arcsec to meet"
    )
    return report


def _numbers(values: Any) -> str:
    """Returns numbers as an MJCF attribute string, to full precision.

    :param values: The numbers (an iterable of numbers).
    :return: The space separated string.
    """
    return " ".join(f"{float(value):.17g}" for value in values)


def _millimeters(vector_m: np.ndarray) -> str:
    """Returns a vector in meters as a parenthesized list in millimeters.

    :param vector_m: A (3,) ndarray of floats, in meters.
    :return: The text, for example "(-48.55, -10.50, -31.50)".
    """
    return "(" + ", ".join(f"{1000.0 * value:.2f}" for value in vector_m) + ")"


def _direction(vector: np.ndarray) -> str:
    """Returns a unit direction as a parenthesized list to four decimals.

    :param vector: A (3,) ndarray of floats.
    :return: The text, for example "(-1.0000, 0.0041, 0.0011)".
    """
    return "(" + ", ".join(f"{value:.4f}" for value in vector) + ")"


def _world_tensor(
    model: mujoco.MjModel, data: mujoco.MjData, body_id: int
) -> np.ndarray:
    """Returns a body's inertia tensor about its center of mass, in world axes.

    :param model: The compiled model.
    :param data: Its data, with forward kinematics run.
    :param body_id: The body's index.
    :return: A (3,3) ndarray of floats representing the tensor, in kg*m^2.
    """
    # The body's principal axes (the passive rotation from them to world axes) and its
    # principal moments.
    R_pas_principal_to_world = data.ximat[body_id].reshape(3, 3)
    return np.asarray(
        R_pas_principal_to_world
        @ np.diag(model.body_inertia[body_id])
        @ R_pas_principal_to_world.T,
        dtype=float,
    )


def _inertia_about_axis(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_id: int,
    axisPoint_world_worldOrigin: np.ndarray,
    axisDirection_world: np.ndarray,
) -> float:
    """Returns a body's moment of inertia about an axis line (its own inertia about the
    parallel line through its center of mass, plus the parallel axis term).

    :param model: The compiled model.
    :param data: Its data, with forward kinematics run.
    :param body_id: The body's index.
    :param axisPoint_world_worldOrigin: A (3,) ndarray of floats representing a point on
        the axis (in world axes, relative to the world origin), in meters.
    :param axisDirection_world: A (3,) ndarray of floats representing the axis's unit
        direction (in world axes).
    :return: The moment of inertia, in kg*m^2.
    """
    # The body's inertia tensor about its own center of mass, in world axes.
    tensor_world = _world_tensor(model, data, body_id)

    # The position of the body's center of mass relative to the given point on the axis
    # (in world axes). It may have a component along the axis, which doesn't count.
    offset_world = data.xipos[body_id] - axisPoint_world_worldOrigin

    # Remove the component along the axis, which leaves the center of mass's
    # perpendicular offset from the axis line. Its length is the parallel axis theorem's
    # distance.
    offset_world = (
        offset_world - (offset_world @ axisDirection_world) * axisDirection_world
    )

    # The first term is the inertia about the line through the center of mass parallel
    # to the axis (the tensor projected onto the axis's direction). The second is the
    # parallel axis term, the mass times the squared perpendicular distance.
    return float(
        axisDirection_world @ tensor_world @ axisDirection_world
        + model.body_mass[body_id] * (offset_world @ offset_world)
    )


def _add_rotor(
    spec: mujoco.MjSpec,
    drive_name: str,
    rotor_entry: dict[str, Any],
    powertrain_path: Path,
    gearbox_crank_joint: str,
    entry_where: str,
) -> tuple[str, float, list[str]]:
    """Splits a drive's CAD motor body into a stator and a spinning rotor body.

    It exists because the CAD's motor is one rigid part (rotor and stator together,
    welded to the airframe), while the rotor spins at gear_ratio times the gearbox
    crank, so its inertia must be a separate, spinning body for the motor's load, the
    reaction torque on the airframe when it speeds up, and its gyroscopic torque.
    Without the subtraction from the motor body, the rotor would count twice.

    The rotor body is the spinning group (the powertrain file's rotor_inertia_kg_m2
    about the motor's axis and half that across it, rotor_mass_kg, and its center of
    mass rotor_center_of_mass_offset_m along the axis from the motor body's center of
    mass, positive toward the gearbox body, the output side). It is built from MJCF text
    and attached to the motor body, because MjSpec's Python bindings drop an inertial
    frame's orientation set on a new body. The motor body becomes the stator: the
    motor's mass, center of mass, and tensor minus the rotor's, with both parallel axis
    terms, so the whole robot's mass properties are unchanged. Without a rotor mass in
    the powertrain file, the rotor body carries a token 1e-6 kg, the motor's whole mass
    stays in the stator, and the report says so.

    :param spec: The MjSpec, changed in place.
    :param drive_name: The drive's name, for the rotor's body and joint names.
    :param rotor_entry: The overlay drive's "rotor" block.
    :param powertrain_path: The drive's powertrain file.
    :param gearbox_crank_joint: The drive's gearbox crank hinge, whose axis the rotor's
        is parallel to.
    :param entry_where: Where the drive came from, for error messages.
    :return: A tuple of the rotor hinge's name, the rotor's direction (1.0 or -1.0), and
        the report's lines.
    """
    # Read and check the overlay's rotor block: the CAD's motor body, the gearbox body
    # (which only marks which end of the motor is the output side), and the rotor's
    # direction against the gearbox crank's (the gearbox's sign).
    where = f"{entry_where}'s rotor"
    motor_body = _require(rotor_entry, "motor_body", str, where)
    gearbox_body = _require(rotor_entry, "gearbox_body", str, where)
    direction = float(_require(rotor_entry, "direction", (int, float), where))
    if direction not in (1.0, -1.0):
        raise ValueError(f'{where}\'s "direction" must be 1 or -1, got {direction}.')
    for name in (motor_body, gearbox_body):
        if spec.body(name) is None:
            raise ValueError(f'The CAD export has no body named "{name}".')

    # Read the rotor's values from the powertrain file's motor block. The inertia is
    # required. The mass and its offset are optional (null until the rotor is weighed).
    motor_file = _require(
        _read_json(powertrain_path, "powertrain file"),
        "motor",
        dict,
        f"The powertrain file {powertrain_path}",
    )
    file_where = f"The powertrain file {powertrain_path}'s motor"
    rotor_inertia = float(
        _require(motor_file, "rotor_inertia_kg_m2", (int, float), file_where)
    )
    rotor_mass = motor_file.get("rotor_mass_kg")
    rotor_offset = motor_file.get("rotor_center_of_mass_offset_m")

    # Compile the model as it is so far and pose it at the reference pose, so the CAD
    # motor's mass properties and the hinge's axis can be read in world axes.
    pose = _ReferencePose(spec)
    model, data = pose.model, pose.data
    motor_id = model.body(motor_body).id

    # The motor's axis is taken parallel to the gearbox crank's hinge, because the CAD's
    # motor is one part with no axis of its own.
    axis_world = np.asarray(
        data.xaxis[model.joint(gearbox_crank_joint).id], dtype=float
    ).copy()

    # The motor's and the gearbox's centers of mass. The gearbox's only gives the output
    # side: the axis is pointed toward it, so a positive rotor offset moves the rotor's
    # center of mass toward the output.
    motorCom_world_worldOrigin = data.xipos[motor_id].copy()
    gearboxCom_world_worldOrigin = data.xipos[model.body(gearbox_body).id]
    toward_output_world = (
        np.sign(
            (gearboxCom_world_worldOrigin - motorCom_world_worldOrigin) @ axis_world
        )
        * axis_world
    )

    # The whole CAD motor's mass and its tensor about its center of mass, which the
    # rotor and the stator must sum back to.
    motor_mass = float(model.body_mass[motor_id])
    motor_tensor_world = _world_tensor(model, data, motor_id)

    def parallel_axis(offset_world: np.ndarray) -> np.ndarray:
        # The parallel axis term for a unit mass at an offset: |r|^2 I - r r'.
        return np.asarray(
            (offset_world @ offset_world) * np.eye(3, dtype=float)
            - np.outer(offset_world, offset_world),
            dtype=float,
        )

    report = []
    if rotor_mass is None:
        # No rotor mass: a token mass at the motor's center of mass (MuJoCo needs a
        # moving body to have mass), and the motor's whole mass stays in the stator. The
        # token mass is the only change to the robot's mass, 1 mg.
        rotor_mass_used = 1e-6
        rotorCom_world_worldOrigin = motorCom_world_worldOrigin.copy()
        stator_mass = motor_mass
        statorCom_world_worldOrigin = motorCom_world_worldOrigin.copy()
        report.append(
            "no rotor_mass_kg in the powertrain file, so the motor's whole mass stays "
            "in the stator"
        )
    else:
        # The rotor's center of mass is on the axis, offset from the motor's center of
        # mass toward the output side (no offset if the file gives none).
        rotor_mass_used = float(rotor_mass)
        rotorCom_world_worldOrigin = (
            motorCom_world_worldOrigin
            + float(rotor_offset or 0.0) * toward_output_world
        )
        # The stator is what's left of the motor's mass, which must be positive.
        stator_mass = motor_mass - rotor_mass_used
        if stator_mass <= 0.0:
            raise ValueError(
                f"The rotor's mass ({rotor_mass_used * 1e3:.3f} g) isn't less than the CAD "
                f'motor body "{motor_body}"\'s ({motor_mass * 1e3:.3f} g).'
            )
        # The stator's center of mass is placed so the two parts' mass weighted mean is
        # the motor's center of mass: motor_mass * motorCom = rotor_mass * rotorCom +
        # stator_mass * statorCom, solved for statorCom.
        statorCom_world_worldOrigin = (
            motor_mass * motorCom_world_worldOrigin
            - rotor_mass_used * rotorCom_world_worldOrigin
        ) / stator_mass

    # The rotor's own tensor about its center of mass: rotor_inertia about the axis (the
    # outer product projects onto it), and half that about every axis across it (the
    # identity minus the outer product projects onto the plane across it). It is in
    # world axes only so it can be subtracted from the motor's world axes tensor below.
    # The rotor body doesn't take this tensor: it gets the same inertia in principal
    # form with a quaternion (see where the rotor body is built), because MjSpec drops
    # an inertial's orientation on a new body.
    rotor_tensor_world = rotor_inertia * np.outer(axis_world, axis_world) + 0.5 * (
        rotor_inertia * (np.eye(3, dtype=float) - np.outer(axis_world, axis_world))
    )

    # The stator's tensor about its center of mass: the motor's about its center of
    # mass, minus the rotor's own, minus both parallel axis terms about the motor's
    # center of mass (so the two parts sum back to the motor).
    stator_tensor_world = motor_tensor_world - rotor_tensor_world
    if rotor_mass is not None:
        # With no rotor mass, both parts sit at the motor's center of mass, so both
        # parallel axis terms are zero and are skipped.
        stator_tensor_world = (
            stator_tensor_world
            - rotor_mass_used
            * parallel_axis(rotorCom_world_worldOrigin - motorCom_world_worldOrigin)
            - stator_mass
            * parallel_axis(statorCom_world_worldOrigin - motorCom_world_worldOrigin)
        )

    # A physical inertia tensor has positive principal moments, each no larger than the
    # other two summed (the triangle inequality, with a small allowance for round off).
    # A rotor larger than the motor part means the powertrain file and the CAD disagree.
    moments = np.linalg.eigvalsh(stator_tensor_world)
    if moments.min() <= 0.0 or 2.0 * moments.max() > moments.sum() * (1.0 + 1e-9):
        raise ValueError(
            f'The rotor\'s inertia or mass is too large for the CAD motor body "{motor_body}": '
            f"the stator left over isn't a physical inertia (principal moments {moments})."
        )

    # Write the stator into the CAD motor body, which becomes the stator. MuJoCo stores
    # a body's inertial (its center of mass ipos and its fullinertia) in the body's own
    # frame, not in world axes, so the world axes values above are turned into the motor
    # body's frame first. The world axes are only a snapshot at the reference pose; a
    # tensor in the body's frame turns with the body during a run, and MuJoCo turns it
    # into world axes each step.
    #
    # The passive rotation from the motor body's frame to world axes. A body's xmat has
    # the body's axes as its columns, in world axes.
    R_pas_motorBody_to_world = data.xmat[motor_id].reshape(3, 3)
    # The motor body's origin relative to the world origin, in world axes.
    motorBodyOrigin_world_worldOrigin = data.xpos[motor_id]
    # The stator's tensor about its center of mass in the motor body's frame: R' T R
    # turns a tensor from world axes into the body's frame.
    stator_tensor_motorBody = (
        R_pas_motorBody_to_world.T @ stator_tensor_world @ R_pas_motorBody_to_world
    )
    # The stator's center of mass relative to the motor body's origin, in the motor
    # body's frame: R' r turns an offset from world axes into the body's frame.
    statorCom_motorBody_motorBodyOrigin = R_pas_motorBody_to_world.T @ (
        statorCom_world_worldOrigin - motorBodyOrigin_world_worldOrigin
    )
    motor = spec.body(motor_body)
    motor.mass = stator_mass
    motor.ipos = statorCom_motorBody_motorBodyOrigin
    # Setting fullinertia here is safe because the motor body is an existing body that
    # already has an inertial: MjSpec keeps its orientation. (On a new body, MjSpec
    # drops it, which is why the rotor below is built differently.) MuJoCo's fullinertia
    # order is Ixx, Iyy, Izz, Ixy, Ixz, Iyz.
    motor.fullinertia = [
        stator_tensor_motorBody[0, 0],
        stator_tensor_motorBody[1, 1],
        stator_tensor_motorBody[2, 2],
        stator_tensor_motorBody[0, 1],
        stator_tensor_motorBody[0, 2],
        stator_tensor_motorBody[1, 2],
    ]

    # The rotor body, from MJCF text, attached to the motor body at the rotor's center
    # of mass, with its inertial frame's z axis along the motor's axis.
    #
    # Why not rotor_tensor_world: the rotor is a new body, and MuJoCo 3.15's MjSpec
    # Python bindings drop an inertial's orientation (fullinertia, iquat) on a new body,
    # which would put rotor_inertia across the rotor instead of about its axis. MJCF
    # text keeps the orientation, so the rotor's inertia is written in principal form,
    # diag(half, half, rotor_inertia), with a quaternion that turns its z axis onto the
    # motor's axis. That is the same tensor as rotor_tensor_world: turned by the
    # quaternion, it is rotor_inertia / 2 * (identity + n n') with n the axis. The rotor
    # body is attached through a frame with the motor body's orientation (below), so the
    # rotor body's frame has the motor body's axes, and the quaternion and the hinge's
    # axis are given in the motor body's frame.

    # The motor's axis in the motor body's frame.
    axis_motorBody = R_pas_motorBody_to_world.T @ axis_world
    # The quaternion that turns the inertial frame's z axis onto the motor's axis, so
    # the diagonal inertia below (z last) puts rotor_inertia about the motor's axis.
    quat = np.zeros(4, dtype=float)
    mujoco.mju_quatZ2Vec(quat, axis_motorBody)
    # The names are the drive's, so two drives' rotors don't collide.
    rotor_body = f"{drive_name}_rotor"
    rotor_joint = f"{drive_name}_rotor_hinge"
    # The body's origin is the rotor's center of mass (the frame below puts it there),
    # so the inertial sits at its origin, and the hinge's axis is the motor's.
    rotor_xml = (
        f'<mujoco><worldbody><body name="{rotor_body}">'
        f'<inertial pos="0 0 0" quat="{_numbers(quat)}" mass="{_numbers([rotor_mass_used])}" '
        f'diaginertia="{_numbers([0.5 * rotor_inertia, 0.5 * rotor_inertia, rotor_inertia])}"/>'
        f'<joint name="{rotor_joint}" type="hinge" axis="{_numbers(axis_motorBody)}"/>'
        "</body></worldbody></mujoco>"
    )
    # The rotor's center of mass relative to the motor body's origin, in the motor
    # body's frame.
    rotorCom_motorBody_motorBodyOrigin = R_pas_motorBody_to_world.T @ (
        rotorCom_world_worldOrigin - motorBodyOrigin_world_worldOrigin
    )
    # A frame on the motor body at the rotor's center of mass, with the motor body's
    # orientation (no turn given), and the rotor body attached to it, so the rotor is
    # the motor body's child and moves with the airframe.
    frame = motor.add_frame(pos=rotorCom_motorBody_motorBodyOrigin)
    frame.attach_body(mujoco.MjSpec.from_string(rotor_xml).body(rotor_body), "", "")
    report.append(
        f"the motor ({motor_mass * 1e3:.3f} g) split into a stator ({stator_mass * 1e3:.3f} g) "
        f"and a rotor ({rotor_mass_used * 1e3:.3f} g, {rotor_inertia:.4e} kg*m^2 about its axis)"
    )
    return rotor_joint, direction, report


def _positive_or_nan(mapping: dict[str, Any], key: str, where: str) -> float:
    """Returns a required entry of a parsed JSON object that must be a positive finite
    number or NaN.

    It exists because a wing parameter file marks a mass or inertia it doesn't give with
    NaN, and the loader then uses the CAD's value.

    :param mapping: The parsed JSON object.
    :param key: The entry's key.
    :param where: Where the object came from, for error messages.
    :return: The number, which is NaN if the file gives NaN.
    """
    value = _require(mapping, key, (int, float), where)
    # A JSON true or false is a Python bool, which is an int, so reject it by name.
    if isinstance(value, bool) or not (
        np.isnan(value) or (np.isfinite(value) and value > 0.0)
    ):
        raise ValueError(f'{where}\'s "{key}" must be a positive number or NaN.')
    return float(value)


def _grams(mass_kg: float) -> str:
    """Returns a mass in grams for the mass report, or "no mass" for NaN.

    :param mass_kg: The mass, in kilograms, or NaN.
    :return: The text.
    """
    return "no mass" if np.isnan(mass_kg) else f"{mass_kg * 1e3:.3f} g"


def _kg_m2(inertia_kg_m2: float) -> str:
    """Returns an inertia for the mass report, or "no inertia" for NaN.

    :param inertia_kg_m2: The inertia, in kg*m^2, or NaN.
    :return: The text.
    """
    return "no inertia" if np.isnan(inertia_kg_m2) else f"{inertia_kg_m2:.4e} kg*m^2"


def _surface_bodies(
    spec: mujoco.MjSpec, overlay: dict[str, Any], where: str
) -> dict[str, tuple[str, ...]]:
    """Returns the overlay's CAD surfaces: each one's name and its CAD bodies, checked.

    It exists so every CAD body name is in the overlay: a robot's fixed surfaces (a
    tail's) are named here, by surfaces the robot's wings file refers to by name, so a
    CAD re-export changes only the overlay.

    :param spec: The model specification.
    :param overlay: The overlay.
    :param where: Where the overlay came from, for error messages.
    :return: Each surface's bodies, by its name, in the overlay's order.
    """
    entries = overlay.get("surfaces", [])
    if not isinstance(entries, list):
        raise ValueError(f'{where}\'s "surfaces" must be a list.')
    surfaces: dict[str, tuple[str, ...]] = {}
    for index, entry in enumerate(entries):
        entry_where = f"{where}'s surface {index}"
        if not isinstance(entry, dict):
            raise ValueError(f"{entry_where} must be a JSON object.")
        name = str(_require(entry, "name", str, entry_where))
        if name in surfaces:
            raise ValueError(f'{where} names the surface "{name}" twice.')
        bodies = _require(entry, "bodies", list, entry_where)
        if not bodies or not all(isinstance(body, str) for body in bodies):
            raise ValueError(f'{entry_where}\'s "bodies" must be a list of body names.')
        for body in bodies:
            if spec.body(body) is None:
                raise ValueError(f'The CAD export has no body named "{body}".')
        surfaces[name] = tuple(bodies)
    return surfaces


def _set_wing_masses(
    spec: mujoco.MjSpec,
    wing_entry: dict[str, Any],
    hinge_joint: str,
    parameters: dict[str, Any],
    parameters_where: str,
    entry_where: str,
) -> tuple[str, list[str]]:
    """Sets a wing's two parts' masses from their sources, and reports them against the
    wing parameter file's.

    It exists because the CAD's wing masses may not be reliable (their materials'
    densities), while the CAD defines each part's shape well, so each part can keep the
    CAD's mass ("cad") or keep the CAD's shape and center of mass with the parameter
    file's mass ("cad_shape": the mass scaled to the file's part mass, and the inertia
    scaled with it, since a uniform density's inertia is proportional to its mass). A
    file mass of NaN means the file gives none, which "cad" allows, but "cad_shape"
    raises a ValueError for, rather than quietly falling back to the CAD's mass.

    :param spec: The MjSpec, changed in place.
    :param wing_entry: The overlay drive's wing block.
    :param hinge_joint: The wing's hinge, about which the inertias are reported.
    :param parameters: The wing's drive's entry in the wings file's "drive_wings", with
        its parts' masses and flap inertias.
    :param parameters_where: Where that entry came from, for error messages.
    :param entry_where: Where the wing came from, for error messages.
    :return: A tuple of the wing's root body's name (the body its root frame is on) and
        the report's lines.
    """
    # The wing's root body, which carries its root frame (see _add_wing_root_site). It
    # must exist in the CAD.
    root_body = str(_require(wing_entry, "root_body", str, entry_where))
    if spec.body(root_body) is None:
        raise ValueError(f'The CAD export has no body named "{root_body}".')

    # Compile the model as it is so far and pose it at the reference pose, so the CAD
    # parts' mass properties and the hinge's line can be read in world axes.
    pose = _ReferencePose(spec)
    model, data = pose.model, pose.data

    # The hinge's line: a point on it (its anchor) and its unit direction. The inertias
    # are reported about it, as the parameter file gives them.
    hinge_id = model.joint(hinge_joint).id
    hingePoint_world_worldOrigin = data.xanchor[hinge_id].copy()
    hingeDirection_world = data.xaxis[hinge_id].copy()

    report = []
    for part in ("leading_edge", "membrane"):
        # Read and check the overlay's block for this part: its CAD body and its mass
        # source.
        part_where = f"{entry_where}'s {part}"
        part_entry = _require(wing_entry, part, dict, entry_where)
        body_name = str(_require(part_entry, "body", str, part_where))
        source = str(_require(part_entry, "mass_source", str, part_where))
        if source not in ("cad", "cad_shape"):
            raise ValueError(
                f'{part_where}\'s "mass_source" must be "cad" or "cad_shape", got "{source}".'
            )
        if spec.body(body_name) is None:
            raise ValueError(f'The CAD export has no body named "{body_name}".')

        # Read the parameter file's mass and flap inertia for this part. Each is a
        # positive number, or NaN for not given.
        file_part = _require(parameters, part, dict, parameters_where)
        file_where = f"{parameters_where}'s {part}"
        file_mass = _positive_or_nan(file_part, "mass_kg", file_where)
        file_inertia = _positive_or_nan(file_part, "flap_inertia_kg_m2", file_where)

        # The CAD part's own mass, and its inertia about the hinge's line.
        body_id = model.body(body_name).id
        cad_mass = float(model.body_mass[body_id])
        cad_inertia = _inertia_about_axis(
            model, data, body_id, hingePoint_world_worldOrigin, hingeDirection_world
        )

        # "cad" keeps the CAD's values (the file's may be NaN, since they're only
        # reported).
        used_mass, used_inertia = cad_mass, cad_inertia
        if source == "cad_shape":
            # Scaling needs a file mass to scale to. A NaN one is an error, not a quiet
            # fall back to the CAD's mass, so a missing value is never mistaken for a
            # scaled one.
            if np.isnan(file_mass):
                raise ValueError(
                    f'{part_where}\'s "mass_source" is "cad_shape", but {file_where}\'s '
                    f'"mass_kg" is NaN, so there is no mass to scale to. Give the mass, '
                    f'or use "cad" to keep the CAD\'s.'
                )

            # Scaling needs a CAD mass to scale from.
            if cad_mass <= 0.0:
                raise ValueError(f'The CAD body "{body_name}" has no mass to scale.')

            # Scale the mass to the file's, and the inertia about the center of mass
            # with it (the center of mass doesn't move), in the body's own frame.
            scale = file_mass / cad_mass

            # The CAD part's tensor about its center of mass, turned from world axes
            # into the body's axes (R' T R), since fullinertia is in the body's axes.
            R_pas_body_to_world = data.xmat[body_id].reshape(3, 3)
            tensor_body = (
                R_pas_body_to_world.T
                @ _world_tensor(model, data, body_id)
                @ R_pas_body_to_world
            )
            tensor_body = scale * tensor_body

            # Write the scaled mass and tensor into the body. Its center of mass (ipos)
            # stays the CAD's. Setting fullinertia on a body that already has an
            # inertial keeps its orientation. MuJoCo's fullinertia order is Ixx, Iyy,
            # Izz, Ixy, Ixz, Iyz.
            body = spec.body(body_name)
            body.mass = file_mass
            body.fullinertia = [
                tensor_body[0, 0],
                tensor_body[1, 1],
                tensor_body[2, 2],
                tensor_body[0, 1],
                tensor_body[0, 2],
                tensor_body[1, 2],
            ]
            used_mass = file_mass
            # The inertia about the hinge scales by the same factor (both its terms do).
            used_inertia = scale * cad_inertia

        # One line for this part, with the CAD's, the file's, and the used values.
        report.append(
            f'{part} ("{body_name}", {source}): CAD {cad_mass * 1e3:.3f} g and '
            f"{cad_inertia:.4e} kg*m^2 about the hinge, file {_grams(file_mass)} and "
            f"{_kg_m2(file_inertia)}, used {used_mass * 1e3:.3f} g and "
            f"{used_inertia:.4e} kg*m^2"
        )
    return root_body, report


def _level_joint_angle_rad(
    joints: _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints,
) -> float:
    """Returns the gearbox crank joint angle at which a drive's wings are level (flap
    angle zero) on the upstroke.

    It exists because CgP1 is the robot's center of mass with the wings level, and the
    wings are level at two gearbox crank angles per turn, one on the upstroke and one on
    the downstroke, which put the crank and the link in different places. The upstroke
    is where the flap angle increases as the linkage crank angle (the CrankLinkage's)
    increases, the direction CrankLinkage's motor trajectories turn the crank, so it is
    the same choice as CrankLinkage.crank_angles(0.0, upstroke=True), and it doesn't
    depend on the pose the CAD was exported in.

    :param joints: The drive's MuJoCoCrankLinkageJoints.
    :return: The joint angle, in radians, in [-pi, pi).
    """
    # Sample a full turn of the gearbox crank's joint angle every half degree (721
    # points, so both ends are -pi and pi), and the flap angle at each.
    samples_rad = np.linspace(-np.pi, np.pi, 721)
    flaps_rad = np.array([joints.flap_angle_rad(q) for q in samples_rad], dtype=float)

    # Every joint angle where the flap angle is zero. The flap angle is a smooth
    # function of the joint angle, so each zero lies in a sample interval where the flap
    # angle changes sign (or exactly on a sample).
    roots = []
    for k in range(len(samples_rad) - 1):
        if flaps_rad[k] == 0.0:
            # A sample that is exactly level.
            roots.append(float(samples_rad[k]))
        elif flaps_rad[k] * flaps_rad[k + 1] < 0.0:
            # A sign change: bisect the interval. Each pass halves it and keeps the half
            # where the sign still changes. 60 passes take half a degree well below a
            # double's resolution.
            low, high = float(samples_rad[k]), float(samples_rad[k + 1])
            for _ in range(60):
                middle = 0.5 * (low + high)
                if joints.flap_angle_rad(low) * joints.flap_angle_rad(middle) <= 0.0:
                    high = middle
                else:
                    low = middle
            roots.append(0.5 * (low + high))

    # Keep the zeros on the upstroke: where the flap angle's derivative with respect to
    # the linkage crank angle (CrankLinkage's analytical Jacobian) is positive. The
    # joint angle maps to the linkage crank angle by the drive's handedness and the
    # gearbox crank hinge's sign, so the joint angle's own direction doesn't matter.
    upstroke_roots = [
        q
        for q in roots
        if float(joints.linkage.wing_angle_jacobian(joints.linkage_crank_angle_rad(q)))
        > 0.0
    ]

    # A crank rocker linkage crosses level once going up and once going down per turn.
    # Anything else (never level, or level more than once on the upstroke) can't give
    # one CgP1.
    if len(upstroke_roots) != 1:
        raise ValueError(
            "The drive's wings must be level exactly once on the upstroke over a full "
            f"gearbox crank turn, but are level {len(upstroke_roots)} times."
        )
    return upstroke_roots[0]


def _three_numbers(mapping: dict[str, Any], key: str, where: str) -> np.ndarray:
    """Returns a required entry of a parsed JSON object that must be a list of three
    finite numbers.

    :param mapping: The parsed JSON object.
    :param key: The entry's key.
    :param where: Where the object came from, for error messages.
    :return: A (3,) ndarray of floats.
    """
    value = _require(mapping, key, list, where)
    if len(value) != 3 or not all(
        isinstance(number, (int, float))
        and not isinstance(number, bool)
        and np.isfinite(number)
        for number in value
    ):
        raise ValueError(f'{where}\'s "{key}" must be a list of 3 finite numbers.')
    return np.array(value, dtype=float)


def _site_quat_wxyz(angles_part_to_site_izyx: np.ndarray) -> np.ndarray:
    """Returns the MuJoCo site quaternion for a site whose axes are given by angles
    relative to its part's axes.

    It exists because the sensors and the datum are both placed by these angles, and a
    site's quaternion is the opposite direction of rotation to them, which is easy to
    get backward.

    :param angles_part_to_site_izyx: A (3,) ndarray of floats representing the angles
        describing the orientation of the site's axes relative to the part's axes using
        an intrinsic zy'x" sequence, in degrees.
    :return: A (4,) ndarray of floats representing the site's quaternion, scalar first.
    """
    # The passive rotation from the part's axes to the site's axes.
    R_pas_part_to_site = _transformations.generate_rot_T(
        angles_part_to_site_izyx, passive=True, intrinsic=True, order="zyx"
    )[:3, :3]
    # A site's orientation is the rotation whose columns are the site's axes in its
    # body's axes, which is the passive rotation from the site's axes to the part's axes
    # (the transpose).
    R_pas_site_to_part = R_pas_part_to_site.T
    quat_wxyz = np.zeros(4)
    mujoco.mju_mat2Quat(quat_wxyz, np.ascontiguousarray(R_pas_site_to_part).ravel())
    return quat_wxyz


def _wing_root_site_name(drive_name: str, joint_key: str) -> str:
    """Returns the name of the MuJoCo site the loader adds at a wing's root frame.

    :param drive_name: The drive's name.
    :param joint_key: "wing" or "mirrored_wing", which of the drive's wings.
    :return: The site's name.
    """
    return f"ptera_{drive_name}_{joint_key}_root"


def _principal_axis(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    which: str,
    where: str,
) -> np.ndarray:
    """Returns a body's principal axis of least or greatest inertia, in world axes,
    checked to be well defined.

    It exists because the wing root frame is derived from the wing parts' shapes: a
    long, thin part's least inertia axis is its length, and a flat part's greatest
    inertia axis is its normal. Each is only well defined if its principal inertia is
    separated from the next one (a round rod's two other axes, for example, can point
    anywhere), so a ratio under _PRINCIPAL_SEPARATION raises a ValueError rather than
    giving a frame turned by round off.

    :param model: The compiled model.
    :param data: Its data, with forward kinematics run.
    :param body_name: The body.
    :param which: "least" or "greatest".
    :param where: Which part, for the error message.
    :return: A (3,) ndarray of floats representing the axis's unit direction (in world
        axes), with an arbitrary sign.
    """
    # The body's tensor about its center of mass in world axes, and its principal
    # moments (ascending) and axes (the eigenvectors, as columns).
    body_id = model.body(body_name).id
    moments, axes = np.linalg.eigh(_world_tensor(model, data, body_id))
    if which == "least":
        ratio = moments[1] / moments[0] if moments[0] > 0.0 else np.inf
        axis = axes[:, 0]
    else:
        ratio = moments[2] / moments[1] if moments[1] > 0.0 else np.inf
        axis = axes[:, 2]
    if ratio < _PRINCIPAL_SEPARATION:
        raise ValueError(
            f"{where} has no clear {which} inertia axis (its principal moments are "
            f"{', '.join(f'{moment:.4e}' for moment in moments)} kg*m^2), so the "
            f"wing root frame can't be derived "
            f'from it. Give the wing block\'s "root_angles_izyx_deg".'
        )
    return np.asarray(axis, dtype=float)


def _axis_angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Returns the angle between two vectors, in degrees, accurate near zero (from the
    cross product's length and the dot product, rather than the arc cosine)."""
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))))


def _derived_root_axes_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    wing_entry: dict[str, Any],
    outboard_world: np.ndarray,
    where: str,
) -> np.ndarray:
    """Returns a wing's root frame's axes derived from its parts' inertias, in world
    axes at the reference pose.

    It exists so that a wing block without "root_angles_izyx_deg" still gets a root
    frame, and one with them gets a cross check of them: y is the leading edge part's
    length (its least inertia axis), pointed outboard; the membrane's normal (its
    greatest inertia axis) fixes the wing's plane; x is y crossed with that normal,
    pointed aft; and z is x crossed with y. A part's inertia axes are biased by its
    fittings (the FAAV's sleeves' rod tubes turn them 0.24 deg from the spar), so a root
    frame stated from a CAD part's exact frame is better where one exists.

    :param model: The compiled model, at the reference pose.
    :param data: Its data, with forward kinematics run.
    :param wing_entry: The overlay drive's wing block, whose parts' bodies have been
        checked.
    :param outboard_world: A (3,) ndarray of floats representing the wing's outboard
        direction (in world axes, at the reference pose).
    :param where: Where the wing block came from, for error messages.
    :return: A (3, 3) ndarray of floats whose rows are the root frame's x, y, and z
        axes' unit directions (in world axes).
    """
    leading_edge_body = str(wing_entry["leading_edge"]["body"])
    membrane_body = str(wing_entry["membrane"]["body"])

    # y: the leading edge's length, pointed outboard.
    yAxisRoot_world = _principal_axis(
        model, data, leading_edge_body, "least", f"{where}'s leading edge"
    )
    if yAxisRoot_world @ outboard_world < 0.0:
        yAxisRoot_world = -yAxisRoot_world

    # The membrane's normal, which fixes the wing's plane (its sign is set by x below).
    normal_world = _principal_axis(
        model, data, membrane_body, "greatest", f"{where}'s membrane"
    )

    # x: in the wing's plane, perpendicular to the span, pointed aft (the world's -x at
    # the reference pose). The normal isn't exactly perpendicular to the span (the parts
    # are separate shapes), so the cross product is normalized.
    xAxisRoot_world = np.cross(yAxisRoot_world, normal_world)
    xAxisRoot_world /= np.linalg.norm(xAxisRoot_world)
    if xAxisRoot_world[0] > 0.0:
        xAxisRoot_world = -xAxisRoot_world

    # z: completes the right handed set (and makes the axes exactly orthonormal).
    zAxisRoot_world = np.cross(xAxisRoot_world, yAxisRoot_world)
    return np.vstack([xAxisRoot_world, yAxisRoot_world, zAxisRoot_world])


def _add_wing_root_site(
    spec: mujoco.MjSpec,
    wing_entry: dict[str, Any],
    drive_name: str,
    joint_key: str,
    root_body: str,
    outboard_world: np.ndarray,
    where: str,
) -> tuple[str, str]:
    """Adds a wing's root frame to a model specification, as a site on its root body.

    It exists because a CAD part's own frame is wherever the CAD tool put it, so it
    rarely has the axes the geometry check compares (the FAAV's leading edge sleeves
    have their x axes along the span, but their z axes forward). The root frame's origin
    is the wing's leading edge root, its x axis points aft, and its y axis points along
    the span, outboard, so its x and y axes are the Ptera Software Wing's wing axes' x
    and y axes. Its z axis completes a right handed set, so it points up on a right wing
    and down on a left wing (whose Wing is mirror only, with left handed wing axes).

    The origin is the root body's origin moved by the wing block's optional
    "root_offset_m" (the position of the root frame's origin relative to the root body's
    origin, in the root body's axes, zeros by default). The axes are the wing block's
    "root_angles_izyx_deg" (the angles describing the orientation of the root frame's
    axes relative to the root body's axes, intrinsic zy'x"), cross checked against the
    axes derived from the wing's parts (_derived_root_axes_world) when the parts have
    clear axes: a difference over _ROOT_CROSS_CHECK_TOLERANCE_DEG warns. Without the
    angles, the derived axes are used. Both parts are on the wing, so the frame is fixed
    in the root body, and it is found at the reference pose, where the world axes are
    FRD.

    :param spec: The MjSpec, changed in place.
    :param wing_entry: The overlay drive's wing block, whose parts' bodies have been
        checked.
    :param drive_name: The drive's name.
    :param joint_key: "wing" or "mirrored_wing", which of the drive's wings.
    :param root_body: The wing's root body.
    :param outboard_world: A (3,) ndarray of floats representing the wing's outboard
        direction (in world axes, at the reference pose).
    :param where: Where the wing block came from, for error messages.
    :return: A tuple of the site's name and where its axes came from ("given", with the
        cross check's result, or "from the parts"), for the report.
    """
    # The root frame's origin on its root body (m), zeros if the wing block doesn't give
    # it.
    rootOrigin_body_bodyOrigin = np.zeros(3, dtype=float)
    if "root_offset_m" in wing_entry:
        rootOrigin_body_bodyOrigin = _three_numbers(wing_entry, "root_offset_m", where)

    # The model at the reference pose (compiled as it is so far, with the world axes
    # FRD), and the passive rotation from the root body's axes to world axes there.
    pose = _ReferencePose(spec)
    model, data = pose.model, pose.data
    R_pas_body_to_world = data.xmat[model.body(root_body).id].reshape(3, 3)

    if "root_angles_izyx_deg" in wing_entry:
        # The axes as given.
        angles_body_to_root_izyx = _three_numbers(
            wing_entry, "root_angles_izyx_deg", where
        )
        R_pas_body_to_root = _transformations.generate_rot_T(
            angles_body_to_root_izyx, passive=True, intrinsic=True, order="zyx"
        )[:3, :3]

        # The cross check: the axes derived from the parts, if they have clear axes,
        # must be near the given ones. The given axes' rows (the root frame's axes in
        # the root body's axes) turned into world axes (each row turned by R^T).
        try:
            derived_axes_world = _derived_root_axes_world(
                model, data, wing_entry, outboard_world, where
            )
        except ValueError:
            source = "given (the parts have no clear axes to cross check them)"
        else:
            given_axes_world = R_pas_body_to_root @ R_pas_body_to_world.T
            angle_deg = max(
                _axis_angle_deg(given, derived)
                for given, derived in zip(given_axes_world, derived_axes_world)
            )
            source = f"given (the parts' axes are {angle_deg:.2f} deg from them)"
            if angle_deg > _ROOT_CROSS_CHECK_TOLERANCE_DEG:
                warnings.warn(
                    f'{where}\'s "root_angles_izyx_deg" give root frame axes '
                    f"{angle_deg:.2f} deg from the axes derived from its parts (more "
                    f"than {_ROOT_CROSS_CHECK_TOLERANCE_DEG:.1f} deg). Check the angles: "
                    f"x must point aft and y outboard along the leading edge.",
                    stacklevel=2,
                )
    else:
        # The axes from the parts. The passive rotation from the root body's axes to the
        # root frame's has the root frame's axes, in the root body's axes, as its rows
        # (each world row turned by R).
        R_pas_body_to_root = (
            _derived_root_axes_world(model, data, wing_entry, outboard_world, where)
            @ R_pas_body_to_world
        )
        angles_body_to_root_izyx = _transformations.R_to_angles_izyx(R_pas_body_to_root)
        source = "from the parts"

    # The site, on the root body, so it moves with the wing.
    site_name = _wing_root_site_name(drive_name, joint_key)
    spec.body(root_body).add_site(
        name=site_name,
        pos=rootOrigin_body_bodyOrigin,
        quat=_site_quat_wxyz(angles_body_to_root_izyx),
    )
    return site_name, source


def _check_wing_root_site(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_name: str,
    outboard_world: np.ndarray,
    where: str,
) -> None:
    """Checks that a wing's root frame points aft and outboard in the level pose.

    It exists because a root frame placed with the wrong angles (for example a CAD
    part's frame used as is) would turn every load and every geometry check through the
    wrong axes, and a 90 deg error is easy to make and hard to see. The check is loose
    (each axis within 45 deg of its direction), so a swept or dihedral wing passes, and
    only a wrongly turned frame fails.

    :param model: The compiled model.
    :param data: The model's data, posed with every drive's wings level.
    :param site_name: The root frame's site.
    :param outboard_world: A (3,) ndarray of floats representing the wing's outboard
        direction (in world axes, at the reference pose).
    :param where: Which wing, for the error message.
    :return: None
    """
    # The site's axes in world axes are its xmat's columns. Aft is the world's -x, since
    # the world axes at the reference pose are FRD.
    R_pas_root_to_world = data.site_xmat[model.site(site_name).id].reshape(3, 3)
    aft_world = np.array([-1.0, 0.0, 0.0], dtype=float)
    cos_limit = np.cos(np.deg2rad(45.0))
    if (
        float(R_pas_root_to_world[:, 0] @ aft_world) < cos_limit
        or float(R_pas_root_to_world[:, 1] @ outboard_world) < cos_limit
    ):
        raise ValueError(
            f"{where}'s root frame must have its x axis aft and its y axis outboard "
            f"along the span, but with the wings level its x axis is "
            f"{_direction(R_pas_root_to_world[:, 0])} and its y axis is "
            f"{_direction(R_pas_root_to_world[:, 1])} (in world axes, FRD). Check the "
            f"wing block's \"root_angles_izyx_deg\" (the root frame's axes relative to "
            f"the root body's), or, without it, the leading edge and membrane bodies "
            f"the axes are derived from."
        )


def _add_datum(
    spec: mujoco.MjSpec, overlay: dict[str, Any], base_body: str, where: str
) -> tuple[str, np.ndarray, np.ndarray]:
    """Adds the robot's datum to a model specification, as the site _DATUM_SITE at its
    placement.

    It exists because CgP1 is computed from the masses, so it moves when they change,
    and the CAD's origin can move between exports. The datum is a point and axes the
    user fixes on the airframe, which the loader reports every place from, so a change
    to the masses or the export shows as a change against a fixed mark.

    :param spec: The model specification, changed in place.
    :param overlay: The parsed overlay.
    :param base_body: The base body, which the datum is on when the overlay has no
        "datum" block.
    :param where: Where the overlay came from, for error messages.
    :return: A tuple of the datum's body, the position of the datum's origin relative to
        its part's origin (in the part's axes, in meters), and the angles describing the
        orientation of the datum's axes relative to the part's axes (intrinsic zy'x", in
        degrees).
    """
    # Without a "datum" block, the datum is the base body's origin and axes.
    if "datum" in overlay:
        datum_where = f"{where}'s datum"
        entry = _require(overlay, "datum", dict, where)
        body_name = str(_require(entry, "body", str, datum_where))
        datumOrigin_part_partOrigin = _three_numbers(entry, "offset_m", datum_where)
        angles_part_to_datum_izyx = _three_numbers(
            entry, "angles_izyx_deg", datum_where
        )
    else:
        body_name = base_body
        datumOrigin_part_partOrigin = np.zeros(3, dtype=float)
        angles_part_to_datum_izyx = np.zeros(3, dtype=float)

    # The part must exist, and the site's name must be free.
    body = spec.body(body_name)
    if body is None:
        raise ValueError(f'The CAD export has no body named "{body_name}".')
    if spec.site(_DATUM_SITE) is not None:
        raise ValueError(
            f'The CAD export already has a site named "{_DATUM_SITE}", which the '
            f"datum needs."
        )

    # The datum's site, at its placement on its part.
    body.add_site(
        name=_DATUM_SITE,
        pos=datumOrigin_part_partOrigin,
        quat=_site_quat_wxyz(angles_part_to_datum_izyx),
    )
    return body_name, datumOrigin_part_partOrigin, angles_part_to_datum_izyx


def _move_world_to_datum(spec: mujoco.MjSpec, base_body: str, datum_body: str) -> None:
    """Moves the robot so that, at the reference pose, the datum's origin is MuJoCo's
    world origin and its axes are the world axes, and makes the datum the base body's
    own frame.

    It exists because the CAD tool's own origin and the way it turns the assembly are
    arbitrary, and every world quantity the loader reads (CgP1, the linkage's points,
    the sensors' places) is measured from them. Moving the base body, which carries the
    whole robot, makes every such quantity measured from the datum part instead. The
    base body's own frame is also wherever the CAD drew the base part, and the free
    joint's state is in it, so it is replaced by the datum's: the free joint's position
    is then the datum's origin, and its orientation and angular velocity are the datum's
    axes', which are the robot's body axes.

    :param spec: The model specification, with the datum's site added, changed in place.
    :param base_body: The base body, which has the free joint, so its pose is the
        robot's place in the world.
    :param datum_body: The datum's body.
    :return: None
    """
    # An equality constraint between bodies (a connect or a weld) holds its anchor and
    # relative pose in its bodies' own frames, which the re-frame below doesn't move.
    # One on the base body would silently point to the wrong place, so it is refused
    # (one between sites is fine: the sites move with the base body's frame).
    for equality in spec.equalities:
        if equality.objtype == mujoco.mjtObj.mjOBJ_BODY and base_body in (
            equality.name1,
            equality.name2,
        ):
            raise ValueError(
                f'The CAD export\'s equality constraint "{equality.name}" is on the '
                f'base body "{base_body}", whose frame the datum block moves, which '
                "would leave its anchor in the base body's old frame. Remove it (the "
                'overlay\'s "removed_equalities") or give it between sites.'
            )

    # Compile the model as it is so far and pose it at the reference pose.
    pose = _ReferencePose(spec)
    model, data = pose.model, pose.data
    base_id = model.body(base_body).id

    # The datum must be fixed to the airframe: its body welded to the base body, with no
    # joint between them, so it doesn't move as the mechanism moves.
    if model.body_weldid[model.body(datum_body).id] != model.body_weldid[base_id]:
        raise ValueError(
            f"The datum's body \"{datum_body}\" isn't fixed to the base body "
            f'"{base_body}" (a joint is between them), so the datum would move.'
        )

    # The base body's pose and the datum's, in world axes. A body's xmat and a site's
    # xmat have their axes as columns, so each is the passive rotation from its own axes
    # to world axes.
    R_pas_base_to_world = data.xmat[base_id].reshape(3, 3)
    baseOrigin_world_worldOrigin = data.xpos[base_id]
    datum_site_id = model.site(_DATUM_SITE).id
    R_pas_datum_to_world = data.site_xmat[datum_site_id].reshape(3, 3)
    datumOrigin_world_worldOrigin = data.site_xpos[datum_site_id]

    # The datum's pose in the base body's frame, which the move keeps fixed: the passive
    # rotation from the datum's axes to the base body's, and the datum's origin relative
    # to the base body's origin, in the base body's axes.
    R_pas_datum_to_base = R_pas_base_to_world.T @ R_pas_datum_to_world
    datumOrigin_base_baseOrigin = R_pas_base_to_world.T @ (
        datumOrigin_world_worldOrigin - baseOrigin_world_worldOrigin
    )

    # The base body's new pose. Its axes must turn the datum's onto the world's:
    # R_pas_base_to_world_new @ R_pas_datum_to_base = identity, so the new rotation is
    # R_pas_datum_to_base's transpose. Its origin must put the datum's at the world
    # origin, where the datum's is the base body's origin plus the datum's offset turned
    # into world axes, so the new origin is minus that turned offset.
    R_pas_base_to_world_new = R_pas_datum_to_base.T
    baseOrigin_world_worldOrigin_new = (
        -R_pas_base_to_world_new @ datumOrigin_base_baseOrigin
    )

    # Then re-frame the base body at the datum: its own frame becomes the datum's (the
    # world's, after the move), and everything on it keeps its place. The free joint is
    # on the base body, so its state (its position, orientation, and angular velocity,
    # which MuJoCo gives in the base body's own axes) is then the datum's, not that of
    # whatever frame the CAD drew the base part in (the FAAV's carbon frame's own axes
    # are the datum's turned -90 deg about z).
    #
    # Everything attached to the base body (its child bodies, geoms, sites, cameras,
    # lights, and frames) moves into one new frame on it, posed at the base body's new
    # pose. Each keeps its own pose relative to that frame, so its place in the world is
    # the moved robot's. The base body itself is then posed at the world origin with the
    # world's axes. Its parent is the world (it has the free joint), so its pose is in
    # world axes; the orientation is given as a quaternion, with the alternative
    # orientation type set to quaternion so an euler or axis angle in the MJCF doesn't
    # override it.
    quat_wxyz = np.zeros(4)
    mujoco.mju_mat2Quat(
        quat_wxyz, np.ascontiguousarray(R_pas_base_to_world_new).ravel()
    )
    base = spec.body(base_body)
    old_frames = list(base.frames)
    frame = base.add_frame(pos=baseOrigin_world_worldOrigin_new, quat=quat_wxyz)
    for element in (
        list(base.bodies)
        + list(base.geoms)
        + list(base.sites)
        + list(base.cameras)
        + list(base.lights)
        + old_frames
    ):
        element.set_frame(frame)
    base.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    base.quat = np.array([1.0, 0.0, 0.0, 0.0])
    base.pos = np.zeros(3)

    # The base body's own inertial isn't in the frame, so, if the MJCF gives it (rather
    # than MuJoCo computing it from the geoms, which moved with the frame), it is
    # rewritten in the base body's new frame, which is world axes after the move.
    if not base.explicitinertial:
        return
    # The move is rigid: a point p in world axes goes to R_move (p - baseOrigin) +
    # baseOrigin_new, and a tensor in world axes to R_move T R_move', with R_move the
    # turn from the base body's old axes to its new ones (both in world axes). The
    # tensor is written as fullinertia, in the base body's new frame. The MJCF may have
    # given it as diaginertia (which MuJoCo refuses alongside fullinertia, so it is
    # zeroed) with the inertial's own orientation (which MjSpec would still apply on top
    # of fullinertia, so it is reset to the identity); checked for fullinertia,
    # diaginertia, and diaginertia with a quat or an euler. MuJoCo's order is Ixx, Iyy,
    # Izz, Ixy, Ixz, Iyz.
    R_move = R_pas_base_to_world_new @ R_pas_base_to_world.T
    baseCom_world_worldOrigin_new = (
        R_move @ (data.xipos[base_id] - baseOrigin_world_worldOrigin)
        + baseOrigin_world_worldOrigin_new
    )
    base_tensor_world_new = R_move @ _world_tensor(model, data, base_id) @ R_move.T
    base.ipos = baseCom_world_worldOrigin_new
    base.inertia = np.zeros(3)
    base.ialt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    base.iquat = np.array([1.0, 0.0, 0.0, 0.0])
    base.fullinertia = [
        base_tensor_world_new[0, 0],
        base_tensor_world_new[1, 1],
        base_tensor_world_new[2, 2],
        base_tensor_world_new[0, 1],
        base_tensor_world_new[0, 2],
        base_tensor_world_new[1, 2],
    ]


def _datum_mesh_check(
    overlay: dict[str, Any], where: str
) -> tuple[np.ndarray | None, float]:
    """Returns the datum block's mesh check settings.

    :param overlay: The parsed overlay.
    :param where: Where the overlay came from, for error messages.
    :return: A tuple of the expected extents of the datum body's mesh along the datum's
        x, y, and z axes (a (3,2) ndarray of floats, each row its axis's lowest and
        highest coordinates, in meters), or None for no check, and the tolerance, in
        meters.
    """
    entry = overlay.get("datum")
    if not isinstance(entry, dict) or "mesh_extents_m" not in entry:
        return None, _DATUM_MESH_TOLERANCE
    datum_where = f"{where}'s datum"
    # Three pairs of finite numbers, each pair its axis's lowest and highest
    # coordinates, in that order.
    value = entry["mesh_extents_m"]
    if (
        not isinstance(value, list)
        or len(value) != 3
        or not all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(
                isinstance(number, (int, float))
                and not isinstance(number, bool)
                and np.isfinite(number)
                for number in pair
            )
            and pair[0] <= pair[1]
            for pair in value
        )
    ):
        raise ValueError(
            f'{datum_where}\'s "mesh_extents_m" must be a list of 3 pairs of finite '
            f"numbers, [[x_min, x_max], [y_min, y_max], [z_min, z_max]], each pair's "
            f"first no greater than its second."
        )
    extents_m = np.array(value, dtype=float)
    tolerance_m = entry.get("mesh_tolerance_m", _DATUM_MESH_TOLERANCE)
    if (
        isinstance(tolerance_m, bool)
        or not isinstance(tolerance_m, (int, float))
        or not (np.isfinite(tolerance_m) and tolerance_m > 0.0)
    ):
        raise ValueError(
            f'{datum_where}\'s "mesh_tolerance_m" must be a positive number.'
        )
    return extents_m, float(tolerance_m)


def _datum_mesh_extents(model: mujoco.MjModel, datum_body: str) -> np.ndarray:
    """Returns the extents of the datum body's mesh vertices along the datum's x, y, and
    z axes: each axis's lowest and highest vertex coordinates.

    It exists because the datum part's frame comes from the CAD export, and a turned,
    flipped, swapped, or offset frame would silently move every place measured from it.
    The part's own shape (reaching different distances along its axes' six directions)
    shows where its axes really are.

    :param model: The compiled model.
    :param datum_body: The datum's body.
    :return: A (3,2) ndarray of floats, each row an axis's lowest and highest
        coordinates, in meters.
    """
    body_id = model.body(datum_body).id
    datum_site_id = model.site(_DATUM_SITE).id

    # The datum's pose in its body's frame: its origin (site_pos) and the passive
    # rotation from its axes to the body's (from site_quat).
    datumOrigin_body_bodyOrigin = model.site_pos[datum_site_id]
    datum_quat_matrix = np.zeros(9)
    mujoco.mju_quat2Mat(datum_quat_matrix, model.site_quat[datum_site_id])
    R_pas_datum_to_body = datum_quat_matrix.reshape(3, 3)

    lowest = np.full(3, np.inf)
    highest = np.full(3, -np.inf)
    for geom_id in np.flatnonzero(model.geom_bodyid == body_id):
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_id = model.geom_dataid[geom_id]
        start = model.mesh_vertadr[mesh_id]
        vertices_mesh = model.mesh_vert[start : start + model.mesh_vertnum[mesh_id]]
        # The compiler re-centers and re-orients each mesh's vertices and folds that
        # into the geom's pose, so composing the two gives the authored placement: the
        # vertices in the body's frame, relative to its origin.
        R_pas_mesh_to_body = np.zeros(9)
        mujoco.mju_quat2Mat(R_pas_mesh_to_body, model.geom_quat[geom_id])
        vertices_body = (
            vertices_mesh @ R_pas_mesh_to_body.reshape(3, 3).T + model.geom_pos[geom_id]
        )
        # In the datum's axes, relative to its origin (each row turned by R').
        vertices_datum = (vertices_body - datumOrigin_body_bodyOrigin) @ (
            R_pas_datum_to_body
        )
        lowest = np.minimum(lowest, vertices_datum.min(axis=0))
        highest = np.maximum(highest, vertices_datum.max(axis=0))
    if not np.all(np.isfinite(highest)):
        raise ValueError(
            f"The datum's body \"{datum_body}\" has no mesh, so its mesh can't be "
            f"checked."
        )
    return np.column_stack([lowest, highest]).astype(float)


def _extents_millimeters(extents_m: np.ndarray) -> str:
    """Returns mesh extents in meters as x, y, and z ranges in millimeters.

    :param extents_m: A (3,2) ndarray of floats, each row an axis's lowest and highest
        coordinates, in meters.
    :return: The text, such as "x -1.00 to 2.00, y -3.00 to 4.00, z 0.00 to 5.00".
    """
    return ", ".join(
        f"{axis} {1000.0 * low:.2f} to {1000.0 * high:.2f}"
        for axis, (low, high) in zip("xyz", extents_m)
    )


def _sensor_noise(
    entry: dict[str, Any], sensor_type: str, where: str
) -> dict[str, float | np.ndarray] | None:
    """Returns a sensor's noise parameters from its sensors file entry.

    It exists because each type has its own noise keys, and a misspelled key would
    otherwise leave that noise silently off.

    :param entry: The sensor's entry in the sensors file.
    :param sensor_type: The sensor's type, "imu" or "gps".
    :param where: Where the entry came from, for error messages.
    :return: The parameters given, by key (a float for a key taking one number, and a
        read only (3,) ndarray of floats for a key taking three), or None if the entry
        has no noise block.
    """
    if "noise" not in entry:
        return None
    noise_where = f"{where}'s noise"
    block = _require(entry, "noise", dict, where)
    allowed = _SENSOR_NOISE_KEYS[sensor_type]

    # Every key must be one of the type's (or a description).
    for key in block:
        if key != "description" and key not in allowed:
            raise ValueError(
                f'{noise_where} has an unknown key "{key}". A {sensor_type}\'s keys '
                f'are {", ".join(allowed)}.'
            )

    # Each given value: one non negative number, or a list of three.
    parameters: dict[str, float | np.ndarray] = {}
    for key, size in allowed.items():
        if key not in block:
            continue
        if size == 1:
            value = block[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not (np.isfinite(value) and value >= 0.0)
            ):
                raise ValueError(
                    f'{noise_where}\'s "{key}" must be a non negative number.'
                )
            parameters[key] = float(value)
        else:
            values = _three_numbers(block, key, noise_where)
            if np.any(values < 0.0):
                raise ValueError(
                    f'{noise_where}\'s "{key}" must be three non negative numbers.'
                )
            values.flags.writeable = False
            parameters[key] = values
    return parameters


def _add_sensors(spec: mujoco.MjSpec, sensors_path: Path) -> list[
    tuple[
        str,
        str,
        str,
        np.ndarray,
        np.ndarray,
        float,
        dict[str, str],
        dict[str, float | np.ndarray] | None,
    ]
]:
    """Adds a sensors file's sensors to a model specification: a site for each at its
    placement, and its type's MuJoCo sensors on that site.

    It exists because the CAD export has no sensors, and where a sensor sits changes
    what it reads (an IMU away from the center of mass reads the robot's rotation as
    acceleration), so each sensor's placement is set in the sensors file, not in code.

    :param spec: The model specification, changed in place.
    :param sensors_path: The sensors file's path.
    :return: For each sensor, its name, its type, its body, the position of its origin
        relative to its part's origin (in the part's axes, in meters), the angles
        describing the orientation of its axes relative to the part's axes (intrinsic
        zy'x", in degrees), its sample rate (in hertz), its MuJoCo sensors' names by
        reading, and its noise parameters (or None).
    """
    sensors_file = _read_json(sensors_path, "sensors file")
    where = f"The sensors file {sensors_path}"
    entries = _require(sensors_file, "sensors", list, where)
    sensors = []
    names: set[str] = set()
    for index, entry in enumerate(entries):
        entry_where = f"{where}'s sensor {index}"
        if not isinstance(entry, dict):
            raise ValueError(f"{entry_where} must be a JSON object.")

        # The name, which names the site, so it must be new to the model.
        name = str(_require(entry, "name", str, entry_where))
        if not name:
            raise ValueError(f'{entry_where}\'s "name" is empty.')
        if name in names:
            raise ValueError(f'{where} has two sensors named "{name}".')
        if spec.site(name) is not None:
            raise ValueError(
                f'The CAD export already has a site named "{name}", so the sensor '
                f"can't use that name."
            )
        names.add(name)

        # The type, the part, and the sample rate.
        sensor_type = str(_require(entry, "type", str, entry_where))
        if sensor_type not in _SENSOR_READINGS:
            raise ValueError(
                f'{entry_where}\'s "type" must be one of '
                f'{", ".join(_SENSOR_READINGS)}, got "{sensor_type}".'
            )
        body_name = str(_require(entry, "body", str, entry_where))
        body = spec.body(body_name)
        if body is None:
            raise ValueError(f'The CAD export has no body named "{body_name}".')
        sample_rate_hz = _require(entry, "sample_rate_hz", (int, float), entry_where)
        if isinstance(sample_rate_hz, bool) or not (
            np.isfinite(sample_rate_hz) and sample_rate_hz > 0.0
        ):
            raise ValueError(
                f'{entry_where}\'s "sample_rate_hz" must be a positive number.'
            )

        # The placement: the position of the sensor's origin relative to the part's
        # origin (in the part's axes), and the angles describing the orientation of the
        # sensor's axes relative to the part's axes.
        sensorOrigin_part_partOrigin = _three_numbers(entry, "offset_m", entry_where)
        angles_part_to_sensor_izyx = _three_numbers(
            entry, "angles_izyx_deg", entry_where
        )
        body.add_site(
            name=name,
            pos=sensorOrigin_part_partOrigin,
            quat=_site_quat_wxyz(angles_part_to_sensor_izyx),
        )

        # The type's MuJoCo sensors, all on the site.
        sensor_names = {}
        for reading, mujoco_type in _SENSOR_READINGS[sensor_type]:
            sensor_name = f"{name}_{reading}"
            if spec.sensor(sensor_name) is not None:
                raise ValueError(
                    f'The CAD export already has a sensor named "{sensor_name}".'
                )
            spec.add_sensor(
                name=sensor_name,
                type=mujoco_type,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=name,
            )
            sensor_names[reading] = sensor_name

        sensors.append(
            (
                name,
                sensor_type,
                body_name,
                sensorOrigin_part_partOrigin,
                angles_part_to_sensor_izyx,
                float(sample_rate_hz),
                sensor_names,
                _sensor_noise(entry, sensor_type, entry_where),
            )
        )
    return sensors


class RobotDrive:
    """A class used to hold one of a robot's drives: a motor and its crank linkage.

    It holds the drive's name and side, its parameter files, its CrankLinkage, and its
    MuJoCoCrankLinkageJoints.
    """

    __slots__ = (
        "_name",
        "_side",
        "_crank_linkage_path",
        "_powertrain_path",
        "_linkage",
        "_joints",
        "_wing_root_bodies",
        "_wing_root_sites",
        "_level_gearbox_crank_joint_angle_rad",
        "_rotor_joint",
        "_wing_part_bodies",
    )

    def __init__(
        self,
        name: str,
        side: str,
        crank_linkage_path: Path,
        powertrain_path: Path,
        linkage: crank_linkage_mod.CrankLinkage,
        joints: _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints,
        wing_root_bodies: dict[str, str],
        wing_root_sites: dict[str, str],
        level_gearbox_crank_joint_angle_rad: float,
        rotor_joint: str | None,
        wing_part_bodies: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        """The initialization method.

        :param name: The drive's name.
        :param side: "left" or "right", the side of the wing its linkage drives.
        :param crank_linkage_path: The drive's crank linkage file.
        :param powertrain_path: The drive's powertrain file.
        :param linkage: The drive's CrankLinkage.
        :param joints: The drive's MuJoCoCrankLinkageJoints.
        :param wing_root_bodies: For each wing the drive flaps ("wing", and
            "mirrored_wing" if it has one) that has a wing block, the name of its root
            body, the CAD body its root frame is on (the body that carries its loads).
        :param wing_root_sites: For the same wings, the name of the MuJoCo site at its
            root frame: origin at the leading edge root, x axis aft, and y axis along
            the span, outboard (see _add_wing_root_site).
        :param level_gearbox_crank_joint_angle_rad: The gearbox crank's joint angle at
            which the wings are level (flap angle zero) on the upstroke, in radians.
        :param rotor_joint: The name of the drive's rotor hinge, or None if it has no
            rotor block.
        :param wing_part_bodies: For the same wings as wing_root_bodies, the names of
            its leading edge's and its membrane's CAD bodies, the parts its shape is
            measured from, or None for none. The default is None.
        :return: None
        """
        self._name = name
        self._side = side
        self._crank_linkage_path = crank_linkage_path
        self._powertrain_path = powertrain_path
        self._linkage = linkage
        self._joints = joints
        self._wing_root_bodies = dict(wing_root_bodies)
        self._wing_root_sites = dict(wing_root_sites)
        self._level_gearbox_crank_joint_angle_rad = float(
            level_gearbox_crank_joint_angle_rad
        )
        self._rotor_joint = rotor_joint
        self._wing_part_bodies = {
            key: (str(leading_edge), str(membrane))
            for key, (leading_edge, membrane) in (wing_part_bodies or {}).items()
        }

    # --- Immutable: read only properties ---
    @property
    def name(self) -> str:
        return self._name

    @property
    def side(self) -> str:
        return self._side

    @property
    def crank_linkage_path(self) -> Path:
        return self._crank_linkage_path

    @property
    def powertrain_path(self) -> Path:
        return self._powertrain_path

    @property
    def linkage(self) -> crank_linkage_mod.CrankLinkage:
        return self._linkage

    @property
    def joints(self) -> _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints:
        return self._joints

    @property
    def wing_root_bodies(self) -> dict[str, str]:
        return dict(self._wing_root_bodies)

    @property
    def wing_root_sites(self) -> dict[str, str]:
        return dict(self._wing_root_sites)

    @property
    def wing_part_bodies(self) -> dict[str, tuple[str, str]]:
        """For each wing with a wing block, the names of its leading edge's and its
        membrane's CAD bodies (the parts its shape is measured from)."""
        return dict(self._wing_part_bodies)

    @property
    def level_gearbox_crank_joint_angle_rad(self) -> float:
        return self._level_gearbox_crank_joint_angle_rad

    @property
    def rotor_joint(self) -> str | None:
        return self._rotor_joint


class RobotSensor:
    """A class used to hold one of a robot's sensors: its placement and its MuJoCo
    sensors.

    See robot_description's module docstring for each type's readings, their axes, and
    their units.
    """

    __slots__ = (
        "_name",
        "_type",
        "_body",
        "_sensorOrigin_part_partOrigin",
        "_angles_part_to_sensor_izyx",
        "_sample_rate_hz",
        "_sensor_names",
        "_slices",
        "_sensorOrigin_world_cgP1",
        "_sensorOrigin_datum_datum",
        "_noise_parameters",
    )

    def __init__(
        self,
        name: str,
        sensor_type: str,
        body: str,
        sensorOrigin_part_partOrigin: np.ndarray,
        angles_part_to_sensor_izyx: np.ndarray,
        sample_rate_hz: float,
        sensor_names: dict[str, str],
        model: mujoco.MjModel,
        sensorOrigin_world_cgP1: np.ndarray,
        sensorOrigin_datum_datum: np.ndarray,
        noise_parameters: dict[str, float | np.ndarray] | None = None,
    ) -> None:
        """The initialization method.

        :param name: The sensor's name, which is also its MuJoCo site's.
        :param sensor_type: "imu" or "gps".
        :param body: The CAD body (the part) it is mounted on.
        :param sensorOrigin_part_partOrigin: A (3,) ndarray of floats, the position of
            the sensor's origin relative to the part's origin, in the part's axes, in
            meters.
        :param angles_part_to_sensor_izyx: A (3,) ndarray of floats, the angles
            describing the orientation of the sensor's axes relative to the part's axes
            using an intrinsic zy'x" sequence, in degrees.
        :param sample_rate_hz: Its sample rate, in hertz.
        :param sensor_names: Its MuJoCo sensors' names, by reading.
        :param model: The compiled model, where its MuJoCo sensors are.
        :param sensorOrigin_world_cgP1: A (3,) ndarray of floats, the position of the
            sensor's origin relative to CgP1, in MuJoCo's world axes, with the wings
            level, in meters.
        :param sensorOrigin_datum_datum: A (3,) ndarray of floats, the position of the
            sensor's origin relative to the robot's datum, in the datum's axes, with the
            wings level, in meters.
        :param noise_parameters: Its noise block's parameters, by key (see this module's
            docstring), or None for no noise block. The default is None.
        :return: None
        """
        self._name = name
        self._type = sensor_type
        self._body = body
        self._sensorOrigin_part_partOrigin = np.array(
            sensorOrigin_part_partOrigin, dtype=float
        )
        self._sensorOrigin_part_partOrigin.flags.writeable = False
        self._angles_part_to_sensor_izyx = np.array(
            angles_part_to_sensor_izyx, dtype=float
        )
        self._angles_part_to_sensor_izyx.flags.writeable = False
        self._sample_rate_hz = float(sample_rate_hz)
        self._sensor_names = dict(sensor_names)
        # Where each reading is in MjData.sensordata.
        self._slices = {
            reading: slice(
                int(model.sensor(sensor_name).adr[0]),
                int(
                    model.sensor(sensor_name).adr[0] + model.sensor(sensor_name).dim[0]
                ),
            )
            for reading, sensor_name in sensor_names.items()
        }
        self._sensorOrigin_world_cgP1 = np.array(sensorOrigin_world_cgP1, dtype=float)
        self._sensorOrigin_world_cgP1.flags.writeable = False
        self._sensorOrigin_datum_datum = np.array(sensorOrigin_datum_datum, dtype=float)
        self._sensorOrigin_datum_datum.flags.writeable = False
        self._noise_parameters = (
            None if noise_parameters is None else dict(noise_parameters)
        )

    def readings(self, data: mujoco.MjData) -> dict[str, np.ndarray]:
        """Returns the sensor's readings from a MjData whose sensors MuJoCo has computed
        (for example by mj_forward or mj_step).

        :param data: The MjData.
        :return: Each reading (a copy), by name. See robot_description's module
            docstring for their axes and units.
        """
        return {
            reading: np.array(data.sensordata[part], dtype=float)
            for reading, part in self._slices.items()
        }

    # --- Immutable: read only properties ---
    @property
    def name(self) -> str:
        return self._name

    @property
    def type(self) -> str:
        return self._type

    @property
    def body(self) -> str:
        return self._body

    @property
    def sensorOrigin_part_partOrigin(self) -> np.ndarray:
        return self._sensorOrigin_part_partOrigin

    @property
    def angles_part_to_sensor_izyx(self) -> np.ndarray:
        return self._angles_part_to_sensor_izyx

    @property
    def sample_rate_hz(self) -> float:
        return self._sample_rate_hz

    @property
    def sensor_names(self) -> dict[str, str]:
        return dict(self._sensor_names)

    @property
    def sensorOrigin_world_cgP1(self) -> np.ndarray:
        return self._sensorOrigin_world_cgP1

    @property
    def sensorOrigin_datum_datum(self) -> np.ndarray:
        return self._sensorOrigin_datum_datum

    @property
    def noise_parameters(self) -> dict[str, float | np.ndarray] | None:
        return None if self._noise_parameters is None else dict(self._noise_parameters)


class RobotSensorNoise:
    """A class used to add noise to one sensor's readings during a run: white noise, a
    constant bias, and, for an IMU, a random walk bias, from its sensors file's noise
    block.

    It exists because a simulated controller should work from what the robot measures,
    not from the true state. RobotSensor is immutable and holds the noise's parameters;
    this class holds one run's random state (its generator, the constant biases it drew,
    and the random walk biases so far), which save_state and restore_state let a
    coupling trial rewind along with the MuJoCo state. Each call to apply is one sample,
    at the sensor's sample rate.

    The readings that get noise: an IMU's gyro and accelerometer (its framequat stays
    noiseless), and a GPS's framepos and framelinvel. A sensor without a noise block
    gets none, so apply returns copies of the true readings.
    """

    __slots__ = (
        "_sensor",
        "_generator",
        "_models",
        "_constant_biases",
        "_random_walk_biases",
    )

    def __init__(self, sensor: RobotSensor, seed: int) -> None:
        """The initialization method.

        :param sensor: The sensor whose readings get the noise.
        :param seed: The random generator's seed (an int), so a run repeats exactly.
        :return: None
        """
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an int.")
        self._sensor = sensor
        parameters = sensor.noise_parameters or {}
        sample_period_s = 1.0 / sensor.sample_rate_hz

        def one_number(key: str) -> np.ndarray:
            # A key taking one number, the same on all three axes (zero if not given).
            return np.full(3, float(parameters.get(key, 0.0)))

        def three_numbers(key: str) -> np.ndarray:
            # A key taking one number per axis (zeros if not given).
            return np.array(parameters.get(key, np.zeros(3)), dtype=float)

        # For each reading that gets noise: each sample's white noise standard
        # deviation, the constant bias's standard deviation, and the random walk's
        # standard deviation per sample, each (3,).
        models: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if sensor.type == "imu":
            for reading, unit in (("gyro", "rad_s"), ("accelerometer", "m_s2")):
                # White noise: a density (per square root hertz) times the square root
                # of the sample rate gives each sample's standard deviation.
                white = one_number(f"{reading}_noise_density_{unit}_per_sqrt_hz") * (
                    np.sqrt(sensor.sample_rate_hz)
                )
                constant = one_number(f"{reading}_bias_std_{unit}")
                # A random walk (per square root second) times the square root of the
                # sample period gives each sample's step's standard deviation.
                walk = one_number(f"{reading}_bias_random_walk_{unit}_per_sqrt_s") * (
                    np.sqrt(sample_period_s)
                )
                models[reading] = (white, constant, walk)
        else:
            models["framepos"] = (
                three_numbers("position_noise_std_m"),
                three_numbers("position_bias_std_m"),
                np.zeros(3),
            )
            models["framelinvel"] = (
                three_numbers("velocity_noise_std_m_s"),
                np.zeros(3),
                np.zeros(3),
            )
        self._models = models

        # The generator, and the run's constant biases, drawn once, in the readings'
        # order so a seed always gives the same biases.
        self._generator = np.random.default_rng(seed)
        self._constant_biases = {
            reading: self._generator.normal(0.0, constant)
            for reading, (_, constant, _) in models.items()
        }
        # The random walk biases start at zero.
        self._random_walk_biases = {reading: np.zeros(3) for reading in models}

    def apply(self, readings: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Returns one sample of the sensor's readings with its noise added, and steps
        its random walk biases.

        :param readings: The true readings, by name, as RobotSensor.readings gives them.
            They aren't changed.
        :return: The noisy readings (new arrays), by name. Readings without noise are
            copies of the true ones.
        """
        noisy = {name: np.array(value, dtype=float) for name, value in readings.items()}
        for reading, (white, _, walk) in self._models.items():
            if reading not in noisy:
                raise ValueError(
                    f'The readings have no "{reading}", which sensor '
                    f'"{self._sensor.name}" adds noise to.'
                )
            # The true reading, plus the constant bias, plus the random walk bias so
            # far, plus this sample's white noise.
            noisy[reading] = (
                noisy[reading]
                + self._constant_biases[reading]
                + self._random_walk_biases[reading]
                + self._generator.normal(0.0, white)
            )
            # The random walk bias steps once per sample, after it is used.
            self._random_walk_biases[reading] = self._random_walk_biases[
                reading
            ] + self._generator.normal(0.0, walk)
        return noisy

    def save_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Returns the noise's random state, for restore_state.

        :return: A tuple of the generator's state and copies of the random walk biases.
        """
        return (
            copy.deepcopy(dict(self._generator.bit_generator.state)),
            {
                reading: bias.copy()
                for reading, bias in self._random_walk_biases.items()
            },
        )

    def restore_state(
        self, state: tuple[dict[str, Any], dict[str, np.ndarray]]
    ) -> None:
        """Puts back a random state from save_state, so the next samples repeat.

        :param state: The state save_state returned.
        :return: None
        """
        generator_state, random_walk_biases = state
        self._generator.bit_generator.state = copy.deepcopy(generator_state)
        self._random_walk_biases = {
            reading: np.array(bias, dtype=float)
            for reading, bias in random_walk_biases.items()
        }

    # --- Read only properties (copies, so the state can't be changed through them) ---
    @property
    def sensor(self) -> RobotSensor:
        return self._sensor

    @property
    def constant_biases(self) -> dict[str, np.ndarray]:
        return {reading: bias.copy() for reading, bias in self._constant_biases.items()}

    @property
    def random_walk_biases(self) -> dict[str, np.ndarray]:
        return {
            reading: bias.copy() for reading, bias in self._random_walk_biases.items()
        }


class RobotDescription:
    """A class used to load a robot's MuJoCo model from its CAD export and Ptera
    Software's overlay.

    See this module's docstring for what it does and the overlay's format.
    """

    __slots__ = (
        "_overlay_path",
        "_mjcf_path",
        "_base_body",
        "_model",
        "_drives",
        "_snaps",
        "_mass_report",
        "_cgP1_world_worldOrigin",
        "_sensors_path",
        "_wings_path",
        "_sensors",
        "_sensor_report",
        "_datum_body",
        "_datumOrigin_part_partOrigin",
        "_angles_part_to_datum_izyx",
        "_cgP1_datum_datum",
        "_datum_report",
        "_surface_bodies",
    )

    def __init__(self, overlay_path: str | Path) -> None:
        """The initialization method.

        :param overlay_path: The overlay file's path (a str or a Path).
        :return: None
        """
        overlay_path = Path(overlay_path)
        overlay = _read_json(overlay_path, "overlay")
        where = f"The overlay {overlay_path}"
        folder = overlay_path.parent

        # The overlay's format and the CAD's axes.
        format_version = _require(overlay, "format_version", int, where)
        if format_version != _FORMAT_VERSION:
            raise ValueError(
                f"{where} has format_version {format_version}, but this version of "
                f"Ptera Software reads {_FORMAT_VERSION}."
            )
        cad_axes = _require(overlay, "cad_axes", str, where)
        if cad_axes != "FRD":
            raise ValueError(f'{where}\'s "cad_axes" must be "FRD", got "{cad_axes}".')

        # The CAD export.
        mjcf_path = folder / str(_require(overlay, "mjcf_path", str, where))
        if not mjcf_path.is_file():
            raise ValueError(
                f"The CAD export {mjcf_path} doesn't exist. Put the robot's CAD export "
                f"there (it isn't in version control)."
            )
        spec = mujoco.MjSpec.from_file(str(mjcf_path))

        # Zero gravity: gravity belongs to each run (an OperatingPoint's g_E), so
        # whoever runs the model sets it, not the CAD export's default.
        spec.option.gravity = np.zeros(3)

        # The base body, which gets the free joint.
        base_body = str(_require(overlay, "base_body", str, where))
        if spec.body(base_body) is None:
            raise ValueError(f'The CAD export has no body named "{base_body}".')

        # Remove the listed soft equality constraints.
        equalities = {equality.name: equality for equality in spec.equalities}
        for name in _require(overlay, "removed_equalities", list, where):
            if name not in equalities:
                raise ValueError(f'The CAD export has no equality named "{name}".')
            spec.delete(equalities[name])

        # Weld the listed joints at their CAD pose by removing them.
        for name in _require(overlay, "welded_joints", list, where):
            joint = spec.joint(name)
            if joint is None:
                raise ValueError(f'The CAD export has no joint named "{name}".')
            spec.delete(joint)

        # Free the base body.
        spec.body(base_body).add_freejoint()

        # The datum, a site at the point and axes the overlay fixes on the airframe.
        datum_body, datumOrigin_part_partOrigin, angles_part_to_datum_izyx = _add_datum(
            spec, overlay, base_body, where
        )
        datum_mesh_extents_m, datum_mesh_tolerance_m = _datum_mesh_check(overlay, where)

        # With a datum block, move the robot so the datum is the world origin with the
        # world's axes at the reference pose, before anything is read in world axes.
        if "datum" in overlay:
            _move_world_to_datum(spec, base_body, datum_body)

        # Each drive: its CrankLinkage, its CAD linkage checked (and snapped) against
        # it.
        drive_entries = _require(overlay, "drives", list, where)
        if not drive_entries:
            raise ValueError(f"{where} lists no drives.")
        drive_inputs = []
        snaps: list[str] = []
        mass_report: list[str] = []
        # Where each wing's root frame's axes came from, by its drive's name and its
        # joint key, for the datum report.
        root_frame_sources: dict[tuple[str, str], str] = {}
        # The wings file, whose "drive_wings" entries give each drive's wings' masses,
        # if any drive has wings (its path is relative to the overlay's folder).
        wings_path = None
        wings_entries: list[Any] = []
        if any(isinstance(entry, dict) and "wings" in entry for entry in drive_entries):
            wings_path = folder / str(_require(overlay, "wings_path", str, where))
            wings_entries = _require(
                _read_json(wings_path, "wings file"),
                "drive_wings",
                list,
                f"The wings file {wings_path}",
            )
        for index, entry in enumerate(drive_entries):
            entry_where = f"{where}'s drive {index}"
            if not isinstance(entry, dict):
                raise ValueError(f"{entry_where} must be a JSON object.")
            name = _require(entry, "name", str, entry_where)
            side = _require(entry, "side", str, entry_where)
            if side not in _OUTBOARD_DIRECTIONS:
                raise ValueError(
                    f'{entry_where}\'s "side" must be "left" or "right", got "{side}".'
                )
            crank_linkage_path = folder / _require(
                entry, "crank_linkage_path", str, entry_where
            )
            powertrain_path = folder / _require(
                entry, "powertrain_path", str, entry_where
            )
            joints = _require(entry, "joints", dict, entry_where)
            for key in _REQUIRED_DRIVE_JOINTS:
                _require(joints, key, str, f"{entry_where}'s joints")
            for key in joints:
                if key not in _REQUIRED_DRIVE_JOINTS + _OPTIONAL_DRIVE_JOINTS:
                    raise ValueError(
                        f'{entry_where}\'s joints has an unknown key "{key}".'
                    )
            for joint_name in joints.values():
                if spec.joint(joint_name) is None:
                    raise ValueError(
                        f'The CAD export has no joint named "{joint_name}".'
                    )
            linkage = _crank_linkage_from_files(crank_linkage_path, powertrain_path)
            outboardDirection_world = _OUTBOARD_DIRECTIONS[side]
            drive_snaps = _snap_linkage(
                spec, linkage, joints, outboardDirection_world, _UP_DIRECTION, name
            )
            if drive_snaps:
                message = (
                    f'Snapped the drive "{name}"\'s CAD linkage to its crank linkage file '
                    f"(the export's float precision): " + "; ".join(drive_snaps) + "."
                )
                # A warning, not a log message, so it shows on every load without the
                # package's logging set up (the package logger has a NullHandler).
                warnings.warn(message, stacklevel=2)
                snaps.append(message)
            # The rotor: the CAD motor split into a stator and a spinning rotor body.
            rotor_joint = None
            rotor_direction = 1.0
            if "rotor" in entry:
                rotor_joint, rotor_direction, rotor_report = _add_rotor(
                    spec,
                    name,
                    _require(entry, "rotor", dict, entry_where),
                    powertrain_path,
                    joints["gearbox_crank"],
                    entry_where,
                )
                mass_report.extend(
                    f'drive "{name}" rotor: {line}' for line in rotor_report
                )
            # The wings: each part's mass from its source, and each wing's root frame.
            wing_root_bodies = {}
            wing_root_sites = {}
            wing_part_bodies = {}
            for wing_index, wing_entry in enumerate(entry.get("wings", [])):
                wing_where = f"{entry_where}'s wing {wing_index}"
                if not isinstance(wing_entry, dict):
                    raise ValueError(f"{wing_where} must be a JSON object.")
                joint_key = str(_require(wing_entry, "joint", str, wing_where))
                if (
                    joint_key not in ("wing", "mirrored_wing")
                    or joint_key not in joints
                ):
                    raise ValueError(
                        f'{wing_where}\'s "joint" must be "wing" or "mirrored_wing" (one '
                        f'of the drive\'s joints), got "{joint_key}".'
                    )
                # The drive's entry in the wings file, the same for each of its
                # wings.
                parameters_where = f'{wings_path}\'s "drive_wings" entry {index}'
                if index >= len(wings_entries) or not isinstance(
                    wings_entries[index], dict
                ):
                    raise ValueError(
                        f"{parameters_where} is missing: the wings file needs one entry "
                        "per drive, in the overlay's drive order."
                    )
                root_body, wing_report = _set_wing_masses(
                    spec,
                    wing_entry,
                    joints[joint_key],
                    wings_entries[index],
                    parameters_where,
                    wing_where,
                )
                wing_root_bodies[joint_key] = root_body
                # The wing's parts' bodies, which multibody_airplane measures its shape
                # from.
                wing_part_bodies[joint_key] = (
                    str(wing_entry["leading_edge"]["body"]),
                    str(wing_entry["membrane"]["body"]),
                )
                # The wing's outboard direction: the drive's side's, or the other side's
                # for its mirrored wing.
                outboard_world = _OUTBOARD_DIRECTIONS[side].copy()
                if joint_key == "mirrored_wing":
                    outboard_world[1] = -outboard_world[1]
                wing_root_sites[joint_key], root_frame_source = _add_wing_root_site(
                    spec,
                    wing_entry,
                    name,
                    joint_key,
                    root_body,
                    outboard_world,
                    wing_where,
                )
                root_frame_sources[(name, joint_key)] = root_frame_source
                mass_report.extend(
                    f'drive "{name}" {joint_key} {line}' for line in wing_report
                )
            drive_inputs.append(
                (
                    name,
                    side,
                    crank_linkage_path,
                    powertrain_path,
                    linkage,
                    joints,
                    rotor_joint,
                    rotor_direction,
                    wing_root_bodies,
                    wing_root_sites,
                    wing_part_bodies,
                )
            )

        # The CAD surfaces (a tail's, for one): each one's name and its CAD bodies,
        # which multibody_airplane measures a Wing from, so every CAD body name is in
        # the overlay.
        surface_bodies = _surface_bodies(spec, overlay, where)

        # The sensors, if the overlay has a sensors file.
        sensors_path = None
        sensor_inputs: list[
            tuple[
                str,
                str,
                str,
                np.ndarray,
                np.ndarray,
                float,
                dict[str, str],
                dict[str, float | np.ndarray] | None,
            ]
        ] = []
        if "sensors_path" in overlay:
            sensors_path = folder / str(_require(overlay, "sensors_path", str, where))
            sensor_inputs = _add_sensors(spec, sensors_path)

        # Compile the model, and build each drive's MuJoCoCrankLinkageJoints on it.
        model = spec.compile()
        drives = []
        for (
            name,
            side,
            crank_linkage_path,
            powertrain_path,
            linkage,
            joints,
            rotor_joint,
            rotor_direction,
            wing_root_bodies,
            wing_root_sites,
            wing_part_bodies,
        ) in drive_inputs:
            drive_joints = _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints(
                model,
                linkage,
                gearbox_crank_joint=joints["gearbox_crank"],
                link_on_wing_crank_joint=joints["link_on_wing_crank"],
                link_on_gearbox_crank_joint=joints["link_on_gearbox_crank"],
                wing_joint=joints["wing"],
                outboard_direction=_OUTBOARD_DIRECTIONS[side],
                up_direction=_UP_DIRECTION,
                mirrored_wing_joint=joints.get("mirrored_wing"),
                rotor_joint=rotor_joint,
                rotor_direction=rotor_direction,
            )
            drives.append(
                RobotDrive(
                    name,
                    side,
                    crank_linkage_path,
                    powertrain_path,
                    linkage,
                    drive_joints,
                    wing_root_bodies,
                    wing_root_sites,
                    _level_joint_angle_rad(drive_joints),
                    rotor_joint,
                    wing_part_bodies,
                )
            )

        # The mass report, a warning on every load (decided), so the CAD's and the
        # parameter files' masses are seen side by side.
        if mass_report:
            warnings.warn(
                "The robot model's masses (CAD against parameter files):\n"
                + "\n".join(f"  {line}" for line in mass_report),
                stacklevel=2,
            )

        # CgP1: the robot's center of mass with every drive's wings level.
        data = mujoco.MjData(model)
        for drive in drives:
            data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
                drive.level_gearbox_crank_joint_angle_rad
            )
        mujoco.mj_kinematics(model, data)
        masses = model.body_mass[1:]
        cgP1_world_worldOrigin = (masses[:, None] * data.xipos[1:]).sum(
            axis=0
        ) / masses.sum()

        # Each wing's root frame must point aft and outboard in this pose. A drive's
        # mirrored wing is on the other side, so its outboard direction is the drive's
        # with y negated.
        for drive in drives:
            for joint_key, site_name in drive.wing_root_sites.items():
                outboard_world = _OUTBOARD_DIRECTIONS[drive.side].copy()
                if joint_key == "mirrored_wing":
                    outboard_world[1] = -outboard_world[1]
                _check_wing_root_site(
                    model,
                    data,
                    site_name,
                    outboard_world,
                    f'The drive "{drive.name}"\'s {joint_key}',
                )

        # The datum mesh check: the datum part's mesh must reach as far along each of
        # the datum's axes' six directions as the overlay says.
        datum_mesh_line = None
        if datum_mesh_extents_m is not None:
            measured_m = _datum_mesh_extents(model, datum_body)
            if np.any(
                np.abs(measured_m - datum_mesh_extents_m) > datum_mesh_tolerance_m
            ):
                raise ValueError(
                    f'The datum\'s body "{datum_body}" has its mesh spanning '
                    f"{_extents_millimeters(measured_m)} mm in the datum's axes, but "
                    f"the overlay's mesh_extents_m says "
                    f"{_extents_millimeters(datum_mesh_extents_m)} mm (tolerance "
                    f"{datum_mesh_tolerance_m * 1e3:.2f} mm). The datum part's frame in "
                    f"the export is turned, flipped, or moved, or the body isn't the "
                    f"datum part alone."
                )
            datum_mesh_line = (
                f"datum part mesh spans {_extents_millimeters(measured_m)} mm "
                f"(checked)"
            )

        # The datum's place in this pose (the wings level): its origin relative to the
        # world origin, and the passive rotation from its axes to world axes (a site's
        # xmat has its axes as columns).
        datum_site_id = model.site(_DATUM_SITE).id
        datumOrigin_world_worldOrigin = np.array(
            data.site_xpos[datum_site_id], dtype=float
        )
        R_pas_datum_to_world = np.array(
            data.site_xmat[datum_site_id], dtype=float
        ).reshape(3, 3)

        def from_datum(point_world_worldOrigin: np.ndarray) -> np.ndarray:
            # A point's position relative to the datum's origin, in the datum's axes
            # (the transpose turns world axes into the datum's).
            return np.asarray(
                R_pas_datum_to_world.T
                @ (point_world_worldOrigin - datumOrigin_world_worldOrigin),
                dtype=float,
            )

        # CgP1 and each wing's leading edge root (its root frame's origin) from the
        # datum, for the datum report.
        cgP1_datum_datum = from_datum(cgP1_world_worldOrigin)
        datum_report = [f"CgP1: {_millimeters(cgP1_datum_datum)} mm"]
        if datum_mesh_line is not None:
            datum_report.insert(0, datum_mesh_line)
        for drive in drives:
            for joint_key, root_body in drive.wing_root_bodies.items():
                root_site_id = model.site(drive.wing_root_sites[joint_key]).id
                ler_datum_datum = from_datum(data.site_xpos[root_site_id])
                # The root frame's x and y axes in the datum's axes (the transpose turns
                # world axes into the datum's).
                R_pas_root_to_datum = R_pas_datum_to_world.T @ data.site_xmat[
                    root_site_id
                ].reshape(3, 3)
                datum_report.append(
                    f'drive "{drive.name}" {joint_key} leading edge root '
                    f'("{root_body}"): {_millimeters(ler_datum_datum)} mm, with root '
                    f"frame axes {root_frame_sources[(drive.name, joint_key)]}: x "
                    f"{_direction(R_pas_root_to_datum[:, 0])} and y "
                    f"{_direction(R_pas_root_to_datum[:, 1])}"
                )

        # Each sensor, with its place in the same pose (the wings level), from the world
        # origin and from CgP1, reported on every load so a typo in an offset is seen.
        sensors = []
        sensor_report = []
        for (
            sensor_name,
            sensor_type,
            body_name,
            sensorOrigin_part_partOrigin,
            angles_part_to_sensor_izyx,
            sample_rate_hz,
            sensor_names,
            noise_parameters,
        ) in sensor_inputs:
            sensorOrigin_world_worldOrigin = np.array(
                data.site_xpos[model.site(sensor_name).id], dtype=float
            )
            sensorOrigin_world_cgP1 = (
                sensorOrigin_world_worldOrigin - cgP1_world_worldOrigin
            )
            sensorOrigin_datum_datum = from_datum(sensorOrigin_world_worldOrigin)
            datum_report.append(
                f'{sensor_type} "{sensor_name}": '
                f"{_millimeters(sensorOrigin_datum_datum)} mm"
            )
            sensors.append(
                RobotSensor(
                    sensor_name,
                    sensor_type,
                    body_name,
                    sensorOrigin_part_partOrigin,
                    angles_part_to_sensor_izyx,
                    sample_rate_hz,
                    sensor_names,
                    model,
                    sensorOrigin_world_cgP1,
                    sensorOrigin_datum_datum,
                    noise_parameters,
                )
            )
            sensor_report.append(
                f'{sensor_type} "{sensor_name}" ({sample_rate_hz:g} Hz) on '
                f"{body_name}: at {_millimeters(sensorOrigin_world_worldOrigin)} mm from "
                f"the world origin, {_millimeters(sensorOrigin_world_cgP1)} mm from "
                f"CgP1"
            )
        if sensor_report:
            warnings.warn(
                "The robot model's sensors (in MuJoCo's world axes, with the wings "
                "level):\n" + "\n".join(f"  {line}" for line in sensor_report),
                stacklevel=2,
            )

        # The datum report, a warning on every load of an overlay with a datum block, so
        # CgP1 and the parts' places are seen against the fixed mark. Without the block,
        # the report is only kept as a property.
        if "datum" in overlay:
            datum_offset_text = (
                f"{_millimeters(datumOrigin_part_partOrigin)} mm and "
                f"{_numbers(angles_part_to_datum_izyx)} deg"
            )
            warnings.warn(
                f'The robot model\'s places from its datum (on "{datum_body}", at '
                f"{datum_offset_text} from its origin and axes; in the datum's axes, "
                "with the wings level):\n"
                + "\n".join(f"  {line}" for line in datum_report),
                stacklevel=2,
            )

        self._overlay_path = overlay_path
        self._mjcf_path = mjcf_path
        self._base_body = base_body
        self._model = model
        self._drives = tuple(drives)
        self._snaps = tuple(snaps)
        self._mass_report = tuple(mass_report)
        self._cgP1_world_worldOrigin = np.asarray(cgP1_world_worldOrigin, dtype=float)
        self._cgP1_world_worldOrigin.flags.writeable = False
        self._sensors_path = sensors_path
        self._wings_path = wings_path
        self._sensors = tuple(sensors)
        self._sensor_report = tuple(sensor_report)
        self._surface_bodies = dict(surface_bodies)
        self._datum_body = datum_body
        self._datumOrigin_part_partOrigin = np.array(
            datumOrigin_part_partOrigin, dtype=float
        )
        self._datumOrigin_part_partOrigin.flags.writeable = False
        self._angles_part_to_datum_izyx = np.array(
            angles_part_to_datum_izyx, dtype=float
        )
        self._angles_part_to_datum_izyx.flags.writeable = False
        self._cgP1_datum_datum = cgP1_datum_datum
        self._cgP1_datum_datum.flags.writeable = False
        self._datum_report = tuple(datum_report)

    # --- Immutable: read only properties ---
    @property
    def overlay_path(self) -> Path:
        return self._overlay_path

    @property
    def mjcf_path(self) -> Path:
        return self._mjcf_path

    @property
    def base_body(self) -> str:
        return self._base_body

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def drives(self) -> tuple[RobotDrive, ...]:
        return self._drives

    @property
    def snaps(self) -> tuple[str, ...]:
        return self._snaps

    @property
    def mass_report(self) -> tuple[str, ...]:
        return self._mass_report

    @property
    def cgP1_world_worldOrigin(self) -> np.ndarray:
        return self._cgP1_world_worldOrigin

    @property
    def sensors_path(self) -> Path | None:
        return self._sensors_path

    @property
    def wings_path(self) -> Path | None:
        """The robot's wings file (the overlay's "wings_path"), or None if no drive has
        wings: each drive's wings' masses, which the loader reads, and every Ptera
        Software Wing's shape and meshing, which multibody_airplane reads."""
        return self._wings_path

    @property
    def sensors(self) -> tuple[RobotSensor, ...]:
        return self._sensors

    @property
    def surface_bodies(self) -> dict[str, tuple[str, ...]]:
        """Each CAD surface's CAD bodies, by the surface's name (the overlay's
        "surfaces"), which multibody_airplane.cad_surface_wings measures its Wing
        from."""
        return dict(self._surface_bodies)

    @property
    def datum_body(self) -> str:
        return self._datum_body

    @property
    def datumOrigin_part_partOrigin(self) -> np.ndarray:
        return self._datumOrigin_part_partOrigin

    @property
    def angles_part_to_datum_izyx(self) -> np.ndarray:
        return self._angles_part_to_datum_izyx

    @property
    def cgP1_datum_datum(self) -> np.ndarray:
        return self._cgP1_datum_datum

    @property
    def datum_report(self) -> tuple[str, ...]:
        return self._datum_report

    @property
    def sensor_report(self) -> tuple[str, ...]:
        return self._sensor_report
