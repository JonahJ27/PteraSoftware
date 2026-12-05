# MuJoCo Conventions

This document gives the definitive interpretation of MuJoCo's state variables and compiled geometry constants, and how they map onto Ptera Software's conventions for axes, points, frames, angle vectors, and transformations. Every interpretation below was verified empirically through systematic testing during the development of free flight. The mapping is implemented by `MuJoCoModel` in `pterasoftware/_mujoco_model.py`, which is the one place the package interfaces with MuJoCo.

The sections up to the robot model describe `MuJoCoModel`, today's free flight model. [The Robot Model](#the-robot-model-robotdescription) describes the multibody robot model that `RobotDescription` loads from a CAD export, which free flight doesn't use yet.

Free flight support is single-airplane for now, so this document describes the state of the one free-jointed body in terms of the first `Airplane`'s body axes (BP1). We define MuJoCo's world coordinates to be identical to Ptera Software's Earth axes (E), so no transformation is needed between MuJoCo's world and our Earth axes.

## MuJoCo Freejoint State Variables

A body with a freejoint is a six degree of freedom floating body. MuJoCo describes its configuration with a seven element generalized position array (`qpos`: three position components followed by a four component orientation quaternion) and its motion with a six element generalized velocity array (`qvel`: three linear components followed by three angular components). External loads are applied through the body's six element `xfrc_applied` entry (three force components followed by three torque components). The sections below interpret each block.

### Position (`qpos[0:3]`)

`qpos[0:3]` is the position of the first `Airplane`'s CG (in Earth axes, relative to the Earth origin), in meters. No transformation is needed.

```python
position_E_Eo = qpos[0:3]
```

### Orientation Quaternion (`qpos[3:7]`)

`qpos[3:7]` is the body's orientation quaternion in scalar-first format, [w, x, y, z]. It encodes the active rotation from Earth axes to the first `Airplane`'s body axes (the active rotation that carries a frame from the Earth orientation to the body orientation). `MuJoCoModel` sets it from the initial passive orientation matrix `R_pas_BP1_to_E` (the rotation block of `T_pas_BP1_CgP1_to_E_CgP1`):

```python
R_pas_BP1_to_E = T_pas_BP1_CgP1_to_E_CgP1[:3, :3]
R_act_BP1_to_E = np.linalg.inv(R_pas_BP1_to_E)
R_act_E_to_BP1 = R_act_BP1_to_E.T
quat_act_E_to_BP1_wxyz = _transformations.R_to_quat_wxyz(R_act_E_to_BP1)
qpos[3:7] = quat_act_E_to_BP1_wxyz
```

### Orientation Matrix (`xmat`)

MuJoCo also exposes the body orientation as a 3x3 rotation matrix, `xmat`. This is `R_pas_BP1_to_E`, the passive rotation matrix that maps from the first `Airplane`'s body axes to Earth axes. Equivalently, the columns of `xmat` are the body axes' basis directions expressed in Earth axes: column 0 is the body's +x direction in Earth axes, column 1 is the body's +y direction, and column 2 is the body's +z direction. To obtain `R_pas_E_to_BP1`, take the transpose.

```python
R_pas_BP1_to_E = data.xmat[body_id].reshape(3, 3)
R_pas_E_to_BP1 = R_pas_BP1_to_E.T
```

Verification: with the body rotated 90 degrees about the Earth y axis, the body's +x direction points along Earth -z. The test showed `xmat[:, 0] = [0, 0, -1]`, confirming that the columns of `xmat` are the body axes expressed in Earth axes.

### Linear Velocity (`qvel[0:3]`)

`qvel[0:3]` is the linear velocity of the first `Airplane`'s CG (in Earth axes, observed from the Earth frame), in meters per second. No transformation is needed.

```python
velocity_E__E = qvel[0:3]
```

Verification: when a force along Earth +x is applied to a rotated body, the velocity grows along Earth +x regardless of the body's orientation.

### Angular Velocity (`qvel[3:6]`)

This is the most error-prone block. `qvel[3:6]` is in body axes, not Earth axes. It is the angular velocity of the first `Airplane`'s body axes (in the first `Airplane`'s body axes, observed from the Earth frame), in radians per second. Ptera Software works in degrees per second, so `MuJoCoModel` converts:

```python
omegas_BP1__E = np.rad2deg(qvel[3:6])
```

To express the same angular velocity in Earth axes instead, left-multiply by `xmat` (which is `R_pas_BP1_to_E`):

```python
omegas_E__E = np.rad2deg(xmat @ qvel[3:6])
```

Verification: with the body rotated 90 degrees about the y axis (so the body's +x direction equals Earth -z), setting `qvel[3:6] = [1, 0, 0]` produced rotation about Earth -z, not Earth +x, proving that `qvel[3:6]` is expressed in body axes.

### Applied Forces (`xfrc_applied[body_id][0:3]`)

`xfrc_applied[body_id][0:3]` is the external force applied to the body at its CG (in Earth axes), in Newtons. No transformation is needed when the force is already in Earth axes.

```python
xfrc_applied[body_id][0:3] = forces_E
```

### Applied Torques (`xfrc_applied[body_id][3:6]`)

`xfrc_applied[body_id][3:6]` is the external torque applied to the body about its CG (in Earth axes, relative to the first `Airplane`'s CG), in Newton meters. No transformation is needed when the moment is already in Earth axes.

```python
xfrc_applied[body_id][3:6] = moments_E_CgP1
```

Verification: a torque of [10, 0, 0] applied to a rotated body always produced angular acceleration about Earth +x, regardless of the body's orientation.

## MuJoCo Geom and Mesh Arrays

The generated model XML contains no geoms of its own, so every geom in the compiled model comes from `extra_xml`. `MuJoCoModel.get_render_geometry` rebuilds their renderable surfaces from the compiled model's constant arrays alone, using the interpretations below, rather than parsing XML fragments or asset bytes.

### Informal Axes and Point IDs (geom, geomOrigin, parent, and parentOrigin)

The geom arrays involve two systems that are MuJoCo-internal, so their variables take informal lowercase IDs rather than IDs registered in [Axes, Points, and Frames](AXES_POINTS_AND_FRAMES.md). The axes ID geom denotes a geom's own local axes, and the point ID geomOrigin denotes the geom origin, the point where MuJoCo anchors the geom's local coordinates. The axes ID parent denotes the parent body's axes, and the point ID parentOrigin denotes the parent origin, the point where MuJoCo anchors the parent body's coordinates. For a geom attached to the free-jointed body, parent axes are the first `Airplane`'s body axes and the parent origin is the first `Airplane`'s CG, since the generated body is anchored at the CG. For a worldbody geom, parent axes are Earth axes and the parent origin is the Earth origin. A single variable over the geom arrays spans both cases, which is why no registered ID can be pinned on it.

### Geom Ownership (`geom_bodyid`)

`geom_bodyid` gives the index of the body a geom is attached to. The worldbody is body 0, and the generated model contains exactly one other body, so a geom is attached to the free-jointed body exactly when its `geom_bodyid` equals that body's ID. Worldbody geoms are static in Earth axes (MuJoCo's world coordinates are Earth axes), while body geoms ride with the first `Airplane`'s body axes.

### Geom Pose (`geom_pos` and `geom_quat`)

`geom_pos` and `geom_quat` give the geom's position and orientation relative to its parent body. `geom_pos` is `geomOrigin_parent_parentOrigin`, the position of the geom origin (in parent axes, relative to the parent origin). `geom_quat` is scalar first, [w, x, y, z], and `mju_quat2Mat` converts it to `R_pas_geom_to_parent`, the passive rotation matrix which maps from geom axes to parent axes. Together they build the passive transformation which maps in homogeneous coordinates from geom axes relative to the geom origin to parent axes relative to the parent origin:

```python
R_pas_geom_to_parent = np.zeros(9, dtype=float)
mujoco.mju_quat2Mat(R_pas_geom_to_parent, model.geom_quat[geom_id])
R_pas_geom_to_parent = R_pas_geom_to_parent.reshape(3, 3)

T_pas_geom_geomOrigin_to_parent_geomOrigin = np.eye(4, dtype=float)
T_pas_geom_geomOrigin_to_parent_geomOrigin[:3, :3] = R_pas_geom_to_parent

geomOrigin_parent_parentOrigin = model.geom_pos[geom_id]
T_pas_parent_geomOrigin_to_parent_parentOrigin = _transformations.generate_trans_T(
    translations=-geomOrigin_parent_parentOrigin, passive=True
)

T_pas_geom_geomOrigin_to_parent_parentOrigin = _transformations.compose_T_pas(
    T_pas_geom_geomOrigin_to_parent_geomOrigin,
    T_pas_parent_geomOrigin_to_parent_parentOrigin,
)
stackPoints_parent_parentOrigin = _transformations.apply_T_to_vectors(
    T_pas_geom_geomOrigin_to_parent_parentOrigin,
    stackPoints_geom_geomOrigin,
    is_position=True,
)
```

Verification: a geom authored with `euler="0 90 0"` produced a matrix mapping local +z to parent +x, which is the 90 degree rotation about y applied to geom-local coordinates.

### Geom Sizes (`geom_size`)

`geom_size` holds three slots whose meaning depends on `geom_type`:

- plane: the half-extents of the rendered rectangle in the local x and y directions, then the spacing of its rendered grid lines. A zero half-extent marks the plane as infinite in that direction.
- sphere: the radius, then two unused slots.
- capsule: the radius, then the half-length of the cylindrical section (the axis is the local z axis), then an unused slot.
- ellipsoid: the three radii.
- cylinder: the radius, then the half-length (the axis is the local z axis), then an unused slot.
- box: the three half-extents.
- mesh: derived bounding information that the rendering path does not use.

### Mesh Data (`geom_dataid`, `mesh_vert`, `mesh_face`, and their address arrays)

`geom_dataid` gives a mesh geom's index into the mesh arrays, and is -1 for every other geom type. `mesh_vertadr` and `mesh_vertnum` locate a mesh's block in `mesh_vert`, and `mesh_faceadr` and `mesh_facenum` locate its block in `mesh_face`. Each face's three vertex indices are local to the mesh's own vertex block, not global into `mesh_vert`. The compiler re-centers and re-orients each mesh's stored vertices and folds the offset into the owning geom's `geom_pos` and `geom_quat`, so `mesh_vert` does not hold the authored vertices, and composing the stored vertices with the compiled geom pose is what reconstructs the authored placement.

Verification: a tetrahedron authored with known vertices and posed with `pos="1 2 3"` and `euler="0 90 0"` compiled to re-centered vertices and a different geom pose, and applying that pose to the stored vertices reproduced the authored vertices under the authored pose. In a model with two meshes, the second mesh's face indices began at 0, confirming that face indices are local.

### Geom Colors (`geom_rgba`, `geom_matid`, and `mat_rgba`)

`geom_rgba` holds the geom's own display color and defaults to (0.5, 0.5, 0.5, 1.0). `geom_matid` is the index of the geom's material in `mat_rgba`, or -1 when no material is assigned. When a material is assigned, its rgba is the geom's display color.

## The Robot Model (`RobotDescription`)

`RobotDescription` (`pterasoftware/robot_description.py`) loads a robot's multibody MuJoCo model from its CAD export (an MJCF file) and Ptera Software's overlay (`robots/<robot>/<robot>_mujoco_overlay.json`). Its module docstring gives the overlay's format. Free flight uses it through `FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem` (beta, below). The other free flight problems still use `MuJoCoModel`, one rigid body.

### The CAD Axes and the Reference Pose

The CAD's design axes must be FRD: x forward, y right, z down, the same directions as Ptera Software's body axes (the overlay's `"cad_axes"` states it, and the loader accepts nothing else). The model's reference pose is the CAD pose: every joint's `qpos` is zero there, including the free joint, whose `qpos0` is the base body's CAD position and orientation. So at the reference pose MuJoCo's world axes are the CAD's axes, and the loader's world quantities (named with the informal axes ID world and point ID worldOrigin, for example `cgP1_world_worldOrigin`) are read there: in the CAD's FRD axes, relative to the CAD's origin. Nothing physical depends on where that origin is, but every such position does, so keep it fixed between exports.

### Frames, Poses, and Markers: The Decisions

Every frame and pose the robot model uses, what it is, and why it was chosen:

- The reference pose: every joint's `qpos` zero, which is the pose the CAD was exported in (the FAAV's wings are 21.2 degrees up there). MuJoCo's joint angles are zero at the pose the MJCF is written in, so the loader keeps that pose rather than moving it, and computes each mechanism hinge's offset from it.
- World axes at the reference pose (informal ID world, with worldOrigin its origin): MuJoCo's world axes with the robot in the reference pose, which are the CAD's FRD axes, relative to the CAD's origin. The loader's `..._world_worldOrigin` values are in them. FRD is required because it has the same directions as Ptera Software's body axes, so no rotation is needed between the CAD and the body axes. During a run, the world axes are the z up world (below, `RobotWorld`), not these.
- The level pose: each drive's gearbox crank at its level angle (`RobotDrive.level_gearbox_crank_joint_angle_rad`), the joint angle at which its wings are level (flap angle zero) on the upstroke. The upstroke is where the flap angle increases as `CrankLinkage`'s crank angle increases, the direction its motor trajectories turn the crank, so the choice is the same as `CrankLinkage.crank_angles(0.0, upstroke=True)`. Ptera Software's `Wing`s are defined at flap angle zero, so this is the pose CgP1 and the reported places use. The wings are level twice per turn, with the crank and the link in different places, so one crossing is chosen by a rule that depends only on the linkage, not on the pose the CAD was exported in. The loader raises an error unless the wings are level exactly once on the upstroke per turn.
- CgP1 (`cgP1_world_worldOrigin`): the robot's center of mass in the level pose, computed once on load and then a fixed point on the airframe. The moments and moment coefficients are taken about it, so it is kept near the center of mass; the real center of mass moves around it as the wings flap, and the multibody dynamics carry that.
- Body frames: each CAD body's own frame, as the export writes it. MuJoCo stores a body's inertial (`ipos` and `fullinertia`) in its own frame, so the loader computes inertias in world axes at the reference pose and turns them into the body's frame (`R' T R` for a tensor and `R' r` for an offset, with `R` the body's `xmat`) before writing them. Values in a body's frame are named with that body's informal axes ID, for example `stator_tensor_motorBody`.
- The stator: the CAD motor body, whose frame is unchanged; its new mass, center of mass, and tensor (the motor minus the rotor) are written in that frame.
- The rotor body: attached to the motor body through a frame at the rotor's center of mass with the motor body's orientation, so its frame has the motor body's axes. Its inertial is written in principal form, `diaginertia` (half of `rotor_inertia_kg_m2`, half of it, and all of it), with a quaternion that turns the inertial's z axis onto the motor's axis, from MJCF text, because MjSpec drops an inertial's orientation on a new body. The motor's axis is parallel to the gearbox crank hinge's, pointed toward the gearbox body (the output side), which a positive rotor offset moves toward.
- The wing root frame: a site on each wing's root body (the wing block's `"root_body"`), named `ptera_<drive>_<joint>_root`. Its origin is the leading edge root, its x axis points aft, and its y axis points along the span, outboard, so its x and y axes are the Ptera Software `Wing`'s wing axes' x and y axes. Its z axis completes a right handed set: up on a right wing, down on a left wing, whose mirror only `Wing` has left handed wing axes, so only the x and y axes are compared. A CAD part's own frame is wherever the CAD tool put it (the FAAV's leading edge sleeves have x along the span and z forward), so the root frame is placed on it by an offset and angles. Its origin is the root body's origin moved by the wing block's `"root_offset_m"` (zeros by default). Its axes are the wing block's `"root_angles_izyx_deg"` (the root frame's axes relative to the root body's, intrinsic zy'x", the sensors' and the datum's convention), best stated from a CAD part whose frame is exact. The FAAV's are: each sleeve's origin is the shoulder's pivot (the pivot hole's center, on the 1.5 mm root plate's mid plane), its x axis is along the spar, and its z axis is the plate's normal, so the angles are (0, 90, -90) deg on both sides. The given axes are cross checked against axes derived from the wing's parts at the reference pose: y is the leading edge part's length (its least inertia axis), pointed outboard; x is perpendicular to it in the membrane's plane (the membrane's greatest inertia axis is the plane's normal), pointed aft; and z is x crossed with y. A difference over 1 deg warns. The derived axes are biased by the parts' fittings (on the FAAV the sleeves' rod tubes turn them 0.25 deg from the spar), which is why they are only a cross check. Without the angles, the derived axes are used, and each part's axis must then be separated from its next principal axis by a ratio of moments of at least 1.1 (the FAAV's leading edge has 6.3e3, and its membrane 1.24), or the loader raises an error, since a round rod's cross axes or a thick membrane's normal could point anywhere. The loader raises an error unless, with the wings level, the x axis is within 45 deg of aft and the y axis within 45 deg of outboard, and the datum report gives both axes in the datum's axes. Stage 3 checks each Ptera Software `Wing`'s leading edge root, wing axes, and flap axis against it, and the wing's loads are applied to its root body.
- Sensor frames: each sensor's site, at its offset from its part's origin (in the part's axes) and turned by its angles (the passive rotation from the part's axes to the sensor's axes, intrinsic zy'x"). A site's quaternion is the opposite direction of rotation, the passive rotation from the sensor's axes to the part's axes.
- The datum: the overlay's `"datum"` block, a point and axes on a body welded to the base body, the site `ptera_datum` (the base body's origin and axes without the block). It is the fixed mark every place is reported from (`..._datum_datum`, in the datum's axes, in the level pose), so a change to the masses shows against it. With the block, the loader also makes it the world origin and axes at the reference pose, so the world axes above are the datum's, not the CAD's, and its mesh can be checked against `"mesh_extents_m"`.
- The flap and linkage axes: see the informal IDs below.

### Informal Axes, Point, and Frame IDs

A crank linkage's systems are MuJoCo internal or particular to the linkage, so, like the geom arrays above, they take informal lowercase IDs rather than IDs registered in [Axes, Points, and Frames](AXES_POINTS_AND_FRAMES.md). `pterasoftware/_mujoco_crank_linkage_joints.py` defines them in full:

- Axes: world (MuJoCo's world axes, read at the reference pose); flap (the model's flap plane axes: two unit vectors perpendicular to the gearbox crank hinge's axis, the first the world y axis's projection onto the plane, and the second completing a right handed set with the hinge's axis); linkage (`CrankLinkage`'s flap plane axes, the y and z axes of the driven `Wing`'s geometry axes, after accounting for symmetry, on its reference side).
- Points: worldOrigin; gearboxAxis (where the gearbox crank hinge's axis crosses the flap plane); shoulder (where the wing hinge's axis crosses it); gearboxCrankTip (the gearbox crank's tip, where the link's end bearing sits); wingCrankTip (the wing crank's tip, where the link's other hinge sits).
- Frame: airframe (the airframe's frame; the gearbox axis and the shoulder are fixed in it).
- `R_pas_flap_to_linkage`: the passive rotation, or reflection, that maps from flap axes to linkage axes.

The map from flap axes to linkage axes comes from the drive's stated directions, never from a hidden flip: the overlay's `"side"` gives the linkage's outboard direction in body axes (left: (0, -1, 0); right: (0, 1, 0)), and its up direction is (0, 0, -1) for both. Whether the map is a rotation or a reflection is the drive's `handedness` (+1 or -1), since geometry alone can't tell a reflected linkage from one on its other assembly branch.

### The Exact Linkage and the Mechanism Hinges

The CAD export closes each linkage's loop with soft equality constraints, which stretch under load. The loader removes them (the overlay's `"removed_equalities"`) and keeps every mechanism body and hinge, and every mechanism hinge then follows the drive's one coordinate, the gearbox crank hinge's joint angle, exactly, through `MuJoCoCrankLinkageJoints`:

- Each mechanism hinge's `qpos` is its MuJoCo joint angle, in radians, about its MJCF axis, zero at the reference pose. Its `qvel` is the joint angle's rate, in radians per second.
- Each hinge's sign (`signs`, +1 or -1) says whether its MJCF axis points along or against the gearbox crank hinge's axis.
- The gearbox crank's angle as `CrankLinkage` measures it is `reference_linkage_crank_angle_rad + handedness * signs[0] * q`, where `q` is the gearbox crank hinge's joint angle. The flap angle is `CrankLinkage`'s at that angle.
- A joint's angle is its body's turn in the flap plane minus its parent body's turn, divided by its sign. `joint_angles` gives every mechanism hinge's angle from `q`, and `jacobian_and_hessian` their first and second derivatives with respect to `q`.
- The CAD's linkage must match the crank linkage file: a dimension 1 micrometer or more off raises a `ValueError`, and a smaller one (the export's float precision) is snapped to the file's, with a warning.

### The Rotor, the Wings, CgP1, the Datum, and Gravity

- A drive's `"rotor"` block splits the CAD's one piece motor into a stator (the CAD motor body, with the rotor's mass, center of mass shift, and inertia subtracted) and a rotor body on its own hinge, named `<drive>_rotor_hinge`, which turns at the gear ratio times the gearbox crank as one more prescribed mechanism hinge.
- A drive's `"wings"` list sets each wing part's mass from the CAD or scales the CAD part to the wing file's mass. Each wing's root frame (above) is a site on its root body: its origin is the leading edge root, x is aft, and y is along the span, outboard.
- CgP1 (`cgP1_world_worldOrigin`) is the robot's center of mass with every drive's wings level (flap angle zero) on the upstroke. It is computed once, on load, and is then a fixed point on the airframe: during a run, the robot's real center of mass moves around it as the wings flap, and the multibody dynamics carry that motion. CgP1 is the point the moments and moment coefficients are taken about, which is why it is kept near the center of mass.
- The datum (the overlay's optional `"datum"` block) is a point and axes the user fixes on the airframe: a CAD body welded to the base body, an offset (the position of the datum's origin relative to the body's origin, in the body's axes), and angles (describing the orientation of the datum's axes relative to the body's axes using an intrinsic zy'x" sequence). Without the block, it is the base body's origin and axes. It is the MuJoCo site `ptera_datum`. It moves with nothing but the airframe, so CgP1 (`cgP1_datum_datum`), each wing's leading edge root, and each sensor (`sensorOrigin_datum_datum`) are reported from it, in its axes, with the wings level, and a change to the masses or the export shows against a fixed mark.
- With a datum block, the loader moves the whole robot (the base body's pose, which the free joint starts from) so that at the reference pose the datum's origin is the world origin and its axes are the world axes. Every world quantity is then measured from the datum, and the CAD tool's own origin and placement of the assembly don't matter. It also re-frames the base body at the datum: everything attached to the base body (its child bodies, geoms, sites, cameras, lights, and frames) moves into one new frame on it, posed where the base body's old frame was, and its own inertial is rewritten in the new frame, so nothing moves physically, but the base body's own frame, and so the free joint's state, is the datum's. The datum defines the robot. The datum's axes must be FRD, since the linkage's directions and the `"cad_axes"` entry are read in them. A datum part in the CAD (a small part, welded by a rigid joint rather than merged in a rigid group, modeled on its own component's origin) carries the robot's axes and origin through the export.
- The datum block's optional `"mesh_extents_m"` checks the datum part: the lowest and highest coordinates of its mesh along each of the datum's axes, as `[[x_min, x_max], [y_min, y_max], [z_min, z_max]]`. A part that reaches different distances along its axes' six directions then shows a turned, flipped, swapped, or offset frame, which raises an error beyond `"mesh_tolerance_m"` (0.5 mm by default).
- The loader sets the model's gravity to zero. Gravity is a property of each run (an `OperatingPoint`'s `g_E`), so whoever runs the model sets `model.opt.gravity`.

### The Loads (`RobotLoads`)

`RobotLoads` (`pterasoftware/_robot_loads.py`) puts the first `Airplane`'s aerodynamic loads on the robot's bodies, one body per `Wing` (a drive's wing's root body, or the base body):

- The first `Airplane`'s body axes are MuJoCo's world axes at the reference pose (FRD), carried with the airframe, so they are fixed in the base body. With a datum block they are the datum's axes, which are also the base body's own axes (the loader re-frames the base body at the datum, see above); without one, the base body's own axes. Its geometry axes are its body axes turned 180 deg about y.
- CgP1 is `RobotDescription`'s, a fixed point on the base body.
- Each `Wing`'s force (in the first `Airplane`'s geometry axes) and its moment (in the same axes, relative to CgP1), as the solvers keep them (`StepLoads.stackWingForces_GP1` and `stackWingMoments_GP1_CgP1`), have their moment moved to the body's center of mass (`xipos`, where MuJoCo applies `xfrc_applied`) by M_c = M_CgP1 - r_c x F, and are turned into the body's own axes, which `RobotDynamics.set_body_wrenches` holds while the body moves. A body's `Wing`s' wrenches add.
- The geometry check compares a `Wing` on a drive's wing with the robot at the same pose: its leading edge root with the root frame's origin, its wing axes' x and y axes with the root frame's, and its rotation point and flap axis with the wing's hinge (the hinge nearest up the root body's ancestors). It warns over 1 mm or 0.5 deg.

### Sensors

The sensors file (the overlay's `"sensors_path"`) places each sensor on a CAD body (a part) with an offset (the position of the sensor's origin relative to the part's origin, in the part's axes) and angles (describing the orientation of the sensor's axes relative to the part's axes using an intrinsic zy'x" sequence). Each sensor is a MuJoCo site named after it, whose `site_xmat` columns are the sensor's axes in world axes, with MuJoCo sensors named `<sensor>_<reading>`:

| Type | Reading | Meaning |
|------|---------|---------|
| `imu` | `gyro` | The sensor's angular velocity (in sensor axes, observed from the world frame), in radians per second |
| `imu` | `accelerometer` | The sensor's acceleration minus the model's gravity, the specific force (in sensor axes), in meters per second squared. Held still, it reads the opposite of gravity |
| `imu` | `framequat` | The sensor axes' orientation relative to world axes, a scalar first quaternion whose matrix is the sensor's `site_xmat` |
| `gps` | `framepos` | The sensor's position (in world axes, relative to the world origin), in meters |
| `gps` | `framelinvel` | The sensor's velocity (in world axes, observed from the world frame), in meters per second |

`RobotSensor.readings(data)` returns them from a `MjData` whose sensors MuJoCo has computed.

Noise is Ptera Software's, not MuJoCo's: MuJoCo's sensor `noise` attribute is only stored, never applied. A sensor's optional `"noise"` block in the sensors file gives white noise, a constant bias drawn once per run, and, for an IMU, a random walk bias; `RobotSensorNoise(sensor, seed).apply(readings)` adds them to one sample, from a seeded generator, so runs repeat. An IMU's white noise is given as its datasheet's density, and each sample's standard deviation is the density times the square root of the sample rate; its random walk's step per sample is the random walk times the square root of the sample period. Its `framequat` stays noiseless (a real IMU doesn't measure its orientation; it is there to check an attitude filter against). A GPS's noise and bias are per MuJoCo world axis. The robot module's docstring lists the keys.

### The Z Up World During a Run (`RobotWorld`)

On the robot model's path, MuJoCo's world axes during a run are their own stated axis system: x north, y west, and z up, so MuJoCo's viewer, floor plane, and default gravity see z up. They are the Earth axes turned 180 degrees about north, so the passive rotation from Earth axes to world axes is

```python
R_pas_E_to_world = np.diag([1.0, -1.0, -1.0])  # its own inverse and transpose
```

and the world origin is the Earth origin. `RobotWorld` (`pterasoftware/_robot_world.py`) is the one place this map is applied. `MuJoCoModel`, the one body free flight model, is unchanged: its world axes are still the Earth axes.

- What crosses the map: everything in world axes. The base's free joint position, linear velocity, and orientation (`base_state` and `earth_state`), gravity (`gravity_world` and `set_gravity`: a normal `g_E` of (0, 0, 9.80665) is (0, 0, -9.80665) in world axes), the GPS's `framepos` and `framelinvel` (`gps_readings_E`), and the IMU's `framequat` (`imu_R_pas_sensor_to_E`).
- What doesn't: everything in a body's or a sensor's own axes. The free joint's angular velocity (`qvel[3:6]`, in the base body's axes), the IMU's `gyro` and `accelerometer`, the joint angles, and the body wrenches `RobotDynamics` holds in each body's axes.
- The state: a run gives the first `Airplane`'s state as Ptera Software keeps it: CgP1's position (`cgP1_E_Eo`), the passive rotation from body axes to Earth axes (`R_pas_BP1_to_E`), CgP1's velocity (`velocity_E__E`), and the body axes' angular velocity (`omegasRad_BP1__E`, in radians per second). `base_state` turns them into the base's free joint `qpos` and `qvel` for `RobotDynamics.set_state`, and `earth_state` turns them back.
- The free joint is the datum's: MuJoCo's free joint is on the base body, so its quaternion is the base body's orientation (its matrix is the base's `xmat`), its position and linear velocity are the base body's origin's, and its angular velocity is in the base body's own axes. With a datum block, the loader makes the base body's own frame the datum's, so these are the datum's origin and the robot's body axes, whatever frame the CAD drew the base part in (the FAAV's carbon frame's own axes are the datum's turned -90 deg about z: its x points left and its y forward). The datum's origin isn't CgP1, so `RobotWorld` moves the position by CgP1's fixed offset, and the linear velocity by the angular velocity crossed with it. The rotation and the offset are measured once, at the reference pose, where the world axes are the body axes (`body_axes_on_base`, which `RobotLoads` uses too): with a datum block the rotation is the identity, and without one it is whatever the base body's own frame is, so the code is right either way.
- The reference pose isn't a run's: at `RobotDescription`'s reference pose the world axes are the robot's FRD body axes, so a `RobotDynamics` left at its default state is upside down in the z up world. A run sets its state through `base_state`; level and facing north, the robot is upright, with its body z axis (down) along world -z.

### Multibody Free Flight (`FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem`)

`FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem` (`pterasoftware/free_flight_multibody_flap_driven_aeroelastic_unsteady_problem.py`, beta) flies a `RobotDescription` with the free flight aeroelastic solver. It is a subclass of `FreeFlightFlapDrivenAeroelasticUnsteadyProblem` whose rigid body is the robot's multibody model, not `MuJoCoModel`'s one body. The airframe, each drive's rotor, linkage, and wings move in one `RobotDynamics` integration with every linkage exact, the drives' controllers run against it (`RobotFlapDrives`), each `Wing`'s loads act on its own body (`RobotLoads`), and the state crosses between Earth axes and the z up world in `RobotWorld`. So the airframe feels what one rigid body leaves out: the motors' reaction torques, the rotors' gyroscopic torques, the wings' inertial loads, the moving mass distribution, and each wing's own weight. It is option L of the robot model plan: each time step's flap angles are fixed across its sub-iteration's trials. [Multibody Dynamics](MULTIBODY_DYNAMICS.md) describes its equations of motion, where each load enters, and how often each part is updated.

What it takes:

- `robot`: the `RobotDescription`. The problem's mass and inertia come from it (the whole robot's mass, and its inertia about CgP1 in body axes with every drive's wings level), so it takes no `mass`, `I_BP1_CgP1`, `integrator`, `extra_xml`, or `mujoco_assets`. The `Airplane`'s weight must still equal the mass times the magnitude of `g_E`.
- `wing_bodies`: one entry per `Wing` of the first `Airplane`, in order: the robot body that carries its loads (a drive's wing's root body, as `RobotDrive.wing_root_bodies` gives it), or `None` for the base body (a `Wing` no drive flaps, such as a tail surface). Each `FlapDrive`'s `Wing`s must be on its own drive's wing root bodies.
- `flap_drives`: one `FlapDrive` per robot drive, in the robot's drive order.
- `mujoco_step_s`: the longest MuJoCo step (0.25 ms by default). Each time step is split into the fewest equal MuJoCo steps no longer than it (`mujoco_steps_per_time_step`, 30 for the FAAV's 7.4 ms time step). It must be under each drive's stability limit (`mujoco_step_limits_s`, from its controller's gains and its rotor's inertia), or the problem warns; see [Multibody Dynamics](MULTIBODY_DYNAMICS.md).
- `control_period_s`: the controllers' period, or `None` for continuous control (see `RobotFlapDrives`).

The robot starts at the initial `OperatingPoint`'s state, through `RobotWorld.base_state`, with each drive's motor at its `FlapDrive`'s initial state. MuJoCo's gravity is the `OperatingPoint`'s `g_E`, set through `RobotWorld.set_gravity`, so it acts on every body.

One time step: the solver solves time step s, then calls `initialize_next_problem`, which does three things in order.

1. The seed pass, in place of the `FlapDrive`s' own integration. From the robot's state at s, one pass of MuJoCo steps over the interval with step s's loads held. Its crank angles at s + 1 set each drive's `Wing`s' flap angles there, its hinge accelerations over the interval force the torsional springs, and each flap history gets one entry. The robot is then put back to its state at s.
2. The torsional springs and the next `Airplane`, built at the seed pass's flap angles, as in the parent.
3. The body. In the prescribed phase, one pass with the airframe held (its acceleration zero, so it coasts, while the wings still feel the fluid). In the free flight phase, the parent's strongly coupled sub-iteration: each trial restores the robot and its controllers' state and runs the full pass (the airframe and the drives) under the trial's loads. The accepted pass is the robot's state at s + 1, crank angles included.

`FreeFlightAeroelasticUnsteadyProblem` reaches the body only through four hooks, `_save_body`, `_restore_body`, `_body_state` (the state as `MuJoCoModel.get_state` gives it), and `_advance_body_under_loads`, which its own class implements with `MuJoCoModel` and this class with the robot. Each trial restores the body before it assembles its loads.

The loads:

- Each `Wing`'s force and moment go to its body in `wing_bodies`, moved to the body's center of mass and turned into its axes (`RobotLoads.body_wrenches`), and are held in the body's axes over the pass. They are found with the robot posed at the crank angles the loads' time step's geometry was built at, not at the robot's current pose. A wrong pose turns each wing's wrench about its hinge, which leaves the hinge's torque unchanged but moves the reactions on the airframe.
- `Wing`s with no body (`None`) and `external_loads_fn`'s loads go to the base body.
- For the first `step_discards` time steps the aerodynamic loads are withheld, as the parent withholds the fluid torque from its `FlapDrive`s.

What it records:

- `seed_crank_angle_differences_rad`: per drive, for each time step after the first, the accepted pass's crank angle minus the seed pass's, which built the geometry. The two differ because the trials change the airframe's motion. It is exactly zero while the airframe is held, since both passes then run the same loads from the same state. Strongly coupling the flap (option S, the plan's stage 4) puts the crank's state in the trials and removes it.
- The flap histories, from `RobotFlapDrives`' samples. `flap_transmission_torques` holds NaN from the start: the robot has no single transmission torque, since its linkage's loads are inside MuJoCo.

Placing the `Airplane` on the robot (`build_multibody_airplane` in `pterasoftware/multibody_airplane.py` does all of this from the robot and its wings file (the overlay's `wings_path`, for example `robots/faav/faav_mujoco_wings.json`), and returns `wing_bodies` and each drive's Wing indices with the `Airplane`):

- The Wings' shapes come from the CAD. Each wing is sliced, at its meshing block's spanwise stations, from its two parts (`RobotDrive.wing_part_bodies`, which the overlay's wing blocks name) in its root frame's axes with the wings level: the trailing edge is the membrane's, and the leading edge is the spar's where it touches the membrane (within 3 mm) and the membrane's own where the spar runs ahead alone, so a root cutout is followed (the FAAV's membrane starts 117.6 mm aft of the pivot at the root and reaches the spar 25 mm out). With the meshing block's optional `outline_tolerance_m` (0.5 mm on the FAAV), stations are added where the outline bends until the straight edges between them stay within it, no narrower than an eighth of the panel width. Each side is its own `Wing` (plain on the right, mirror only on the left).
- The centerline gap is the least distance between the robot's centerline (the plane midway between its outermost wing roots) and a main `Wing`'s inboard edge: a drive wings entry's `centerline_gap_m`, or 5 mm by default. A `Wing` starts at its membrane's inboard edge, which can be inboard of its pivot, unless that is nearer the centerline than the gap, so the left and right `Wing`s are at least twice the gap apart when level.
- A `Wing` that starts away from its pivot flaps about its hinge, not its root: its movement's rotation point (`rotationPointOffset_Gs_Ler`, from `MultibodyAirplane.rotation_point_offsets`) is the pivot. A movement places a `Wing` turned about an offset rotation point from its root at zero angles, so `MultibodyAirplane.airplane_movement` starts from a copy of the `Airplane` with the wings level, while `MultibodyAirplane.airplane` is placed at the given flap angles. A tail surface starts no nearer the tail's centerline than its surfaces entry's `centerline_gap_m` (5 mm by default, as the main wings'), measured across the centerline at its root, so the inverted V's fins, which touch there, don't shed opposite root vortices on top of each other (a surface in the centerline's plane, the vertical fin, starts at its root). A tail surface is measured from its own plate: its plane from its mesh's vertices (each counted once), its chord the body's aft direction in that plane, its root its most forward vertex near its innermost span, and a ruddervator's hinge its fin's span (keeping its deflection as exported).
- Each `Wing` on a drive's wing must sit on the robot's wing at the first time step. `RobotLoads.check_wing_geometry` checks it there and warns over 1 mm or 0.5 deg: its leading edge root's distance from the root frame's plane (anywhere in the wing's plane passes, so a `Wing` starting aft of its pivot or inboard of it does), its wing axes against the root frame's, and its rotation point and flap axis against the hinge (which is what says it flaps about the hinge).
- A symmetric or mirror only `Wing`'s plane of symmetry must be the robot's centerline (midway between the two wings' root frames), not a plane through CgP1. A robot whose masses aren't symmetric has CgP1 off its centerline: the FAAV's is 3.84 mm right of it, so a plane through CgP1 puts the mirrored left `Wing` 7.68 mm off the robot's left wing. The same holds for the tail's plane.

Validated: with the airframe held, gravity off, and a nearly massless linkage, it agrees with `FlapDrivenAeroelasticUnsteadyProblem`, a `FlapDrive` on a fixed body, to 4e-9 deg of flap angle and 1e-11 N\*m of motor torque. The sensor histories, saving and loading, and rendering the robot's bodies are later pieces of the plan.

## Common Pitfalls

1. Angular velocity axes: the most common mistake is assuming `qvel[3:6]` is in Earth axes. It is in the body axes.
2. Orientation matrix direction: `xmat` maps from body axes to Earth axes (`R_pas_BP1_to_E`), not the other way around. Use its transpose for `R_pas_E_to_BP1`.
3. Torque axes versus angular velocity axes: even though the applied torque (`xfrc_applied[3:6]`) is in Earth axes, the resulting angular velocity (`qvel[3:6]`) is reported in body axes.
4. Quaternion ordering: MuJoCo uses scalar-first quaternions, [w, x, y, z]. Libraries that use scalar-last quaternions, [x, y, z, w], will silently misinterpret the orientation.
5. Angular velocity units: `qvel[3:6]` is in radians per second, while Ptera Software uses degrees per second for angular quantities.
6. Robot model world quantities: `RobotDescription`'s world positions (CgP1 and the sensors' places) are in the CAD's FRD axes at the reference pose, not in Earth axes at a run's state. During a run, the robot model's world axes are north, west, and up, not Earth axes: go through `RobotWorld`. With a datum block, the reference pose's world is the datum's (its origin and axes), not the CAD's, so `..._world_worldOrigin` and `..._datum_datum` agree.
