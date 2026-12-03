"""Contains the MultibodyAirplane class and the functions that build a robot's Ptera
Software Airplane for FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem.

BETA: part of the robot model's coupling (stage 3 of the robot model plan).

The multibody problem needs an Airplane whose Wings sit on the robot's wings, and the
list saying which robot body carries each Wing's loads. This module builds both from the
robot (a RobotDescription) and each drive's wing file, so neither is placed by hand.

The placement. Each drive's wings become Ptera Software Wings with their leading edge
roots at the robot's root frames (RobotDrive.wing_root_sites), read with every drive's
wings level and given relative to CgP1 in the first Airplane's geometry axes. A drive
with a mirrored wing (one motor flapping both wings through a gear mesh, as the FAAV's
does) becomes one symmetric Wing, whose reflection Ptera Software adds as the next Wing.
A drive with one wing (one motor per wing, as the pterosaur's) becomes one Wing: a plain
Wing on the right, or a mirror only Wing on the left.

The plane of symmetry. Every plane of symmetry is the robot's centerline: midway between
its rightmost and leftmost wing roots, or the datum's xz plane if all its wings are on
one side. It is not a plane through CgP1, which is off the centerline when the robot's
masses aren't symmetric (the FAAV's is 3.84 mm right of it).

The sections. Each Wing's sections come from its wing file's outline and meshing block
(outline_wing_cross_sections), as the flap driven examples build them, with the spanwise
spacing over the whole span.

**Contains the following classes:**

MultibodyAirplane: A robot's Ptera Software Airplane, with the robot body that carries
each of its Wings' loads and the Wings each drive flaps.

**Contains the following functions:**

outline_wing_cross_sections: Returns a wing file's outline as WingCrossSections.

build_multibody_airplane: Returns a robot's Airplane, its Wings placed on the robot's
wings, as a MultibodyAirplane.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import _robot_loads, geometry
from . import robot_description as robot_description_mod
from .movements import (
    aeroelastic_airplane_movement as aeroelastic_airplane_movement_mod,
)
from .movements import (
    aeroelastic_wing_cross_section_movement as aeroelastic_section_movement_mod,
)
from .movements import flap_driven_aeroelastic_wing_movement as flap_wing_movement_mod
from .movements import wing_cross_section_movement as section_movement_mod
from .movements import wing_movement as wing_movement_mod

# The spacings a wing file's meshing block may give.
_SPACINGS = ("uniform", "cosine")


class MultibodyAirplane:
    """A robot's Ptera Software Airplane, with the robot body that carries each of its
    Wings' loads and the Wings each drive flaps.

    It exists because the multibody problem needs both the Airplane and, for each of its
    Wings in order, the robot body its loads act on (wing_bodies), and a FlapDrive needs
    the indices of the Wings its drive flaps (drive_wing_indices). They come from the
    same placement, so they are kept together. Build one with build_multibody_airplane.
    """

    __slots__ = (
        "_airplane",
        "_wing_bodies",
        "_drive_wing_indices",
        "_symmetryPoint_G_Cg",
    )

    def __init__(
        self,
        airplane: geometry.airplane.Airplane,
        wing_bodies: Sequence[str | None],
        drive_wing_indices: Sequence[Sequence[int]],
        symmetryPoint_G_Cg: np.ndarray,
    ) -> None:
        """The initialization method.

        :param airplane: The Airplane.
        :param wing_bodies: For each of the Airplane's Wings, in order, the robot body
            that carries its loads, or None for the base body.
        :param drive_wing_indices: For each of the robot's drives, in order, the indices
            of the Wings it flaps.
        :param symmetryPoint_G_Cg: A (3,) array of floats, a point on the robot's
            centerline plane (in geometry axes, relative to the CG). The units are in
            meters.
        :return: None
        """
        self._airplane = airplane
        self._wing_bodies = tuple(wing_bodies)
        self._drive_wing_indices = tuple(
            tuple(int(index) for index in indices) for indices in drive_wing_indices
        )
        self._symmetryPoint_G_Cg = np.array(symmetryPoint_G_Cg, dtype=float)
        self._symmetryPoint_G_Cg.flags.writeable = False

    # --- Immutable: read only properties ---
    @property
    def airplane(self) -> geometry.airplane.Airplane:
        return self._airplane

    @property
    def wing_bodies(self) -> tuple[str | None, ...]:
        """For each of the Airplane's Wings, in order, the robot body that carries its
        loads (a drive's wing's root body), or None for the base body, as the multibody
        problem's wing_bodies takes it."""
        return self._wing_bodies

    @property
    def drive_wing_indices(self) -> tuple[tuple[int, ...], ...]:
        """For each of the robot's drives, in order, the indices of the Wings it flaps,
        as its FlapDrive's wing_indices takes them."""
        return self._drive_wing_indices

    @property
    def symmetryPoint_G_Cg(self) -> np.ndarray:
        """A point on the robot's centerline plane (in geometry axes, relative to the
        CG, in meters), every Wing's plane of symmetry."""
        return self._symmetryPoint_G_Cg

    def airplane_movement(
        self,
    ) -> aeroelastic_airplane_movement_mod.AeroelasticAirplaneMovement:
        """Returns an AeroelasticAirplaneMovement of the Airplane, with each driven
        Wing's movement a FlapDrivenAeroelasticWingMovement (its flap angle from its
        drive) and every other Wing's a WingMovement that holds it still.

        It exists so the movement's Wings line up with wing_bodies and
        drive_wing_indices, which a hand built list of movements could get out of order.

        :return: The AeroelasticAirplaneMovement.
        """
        wing_movements: list[Any] = []
        for wing, body in zip(self._airplane.wings, self._wing_bodies):
            if body is not None:
                # A drive's wing: its flap angle comes from its FlapDrive, and its
                # strips twist on the torsional springs.
                wing_movements.append(
                    flap_wing_movement_mod.FlapDrivenAeroelasticWingMovement(
                        base_wing=wing,
                        wing_cross_section_movements=[
                            aeroelastic_section_movement_mod.AeroelasticWingCrossSectionMovement(
                                base_wing_cross_section=section
                            )
                            for section in wing.wing_cross_sections
                        ],
                    )
                )
            else:
                # A Wing on the base body (a tail surface, for one), held still.
                wing_movements.append(
                    wing_movement_mod.WingMovement(
                        base_wing=wing,
                        wing_cross_section_movements=[
                            section_movement_mod.WingCrossSectionMovement(
                                base_wing_cross_section=section
                            )
                            for section in wing.wing_cross_sections
                        ],
                    )
                )
        return aeroelastic_airplane_movement_mod.AeroelasticAirplaneMovement(
            base_airplane=self._airplane, wing_movements=wing_movements
        )


def _load_wing_parameters(wing_parameters: dict[str, Any] | str | Path) -> dict:
    """Returns a wing file's contents, from its path or as given."""
    if isinstance(wing_parameters, dict):
        return wing_parameters
    return dict(json.loads(Path(wing_parameters).read_text(encoding="utf-8")))


def _meshing(wing_parameters: dict[str, Any]) -> dict[str, Any]:
    """Returns a wing file's meshing block, checked: its panel counts and widths
    positive and its spacings known."""
    meshing = wing_parameters.get("meshing")
    if not isinstance(meshing, dict):
        raise ValueError('The wing file has no "meshing" block.')
    for key in (
        "num_chordwise_panels",
        "chordwise_spacing",
        "spanwise_panel_width_m",
        "spanwise_spacing",
        "root_chord_m",
        "merge_tolerance_mm",
    ):
        if key not in meshing:
            raise ValueError(f'The wing file\'s "meshing" block has no "{key}".')
    if (
        isinstance(meshing["num_chordwise_panels"], bool)
        or not isinstance(meshing["num_chordwise_panels"], int)
        or meshing["num_chordwise_panels"] < 1
    ):
        raise ValueError('"num_chordwise_panels" must be a positive int.')
    for key in ("spanwise_panel_width_m", "root_chord_m"):
        value = meshing[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f'"{key}" must be a positive number.')
    for key in ("chordwise_spacing", "spanwise_spacing"):
        if meshing[key] not in _SPACINGS:
            raise ValueError(
                f'"{key}" must be one of {_SPACINGS}, not {meshing[key]!r}.'
            )
    return meshing


def outline_wing_cross_sections(
    wing_parameters: dict[str, Any] | str | Path,
    control_surface_symmetry_type: str | None = None,
) -> list[geometry.wing_cross_section.WingCrossSection]:
    """Returns a wing file's outline as WingCrossSections, root to tip, their leading
    edges relative to the root's.

    It exists so the flap driven examples and the robot model's builder mesh a wing file
    the same way, from one place. It replaces the outline loop each flap driven example
    had, and the copy in experimental/mujoco_faav/wing_overlay.py's build_airplane.

    The outline (the wing file's leading and trailing edge points, in millimeters, x aft
    and y outboard from the shoulder) is scaled to the wing's span, spar_length_m plus
    shoulder_offset_m. The meshing block sets the panels:

    - "uniform" spanwise spacing: a WingCrossSection at every outline point (a leading
      edge point within merge_tolerance_mm of a trailing edge point shares its station),
      so the straight edges between them trace the outline exactly, each section with
      as many uniform panels as its width over spanwise_panel_width_m, rounded, and at
      least one. This is the flap driven examples' meshing.
    - "cosine" spanwise spacing: the span over spanwise_panel_width_m, rounded, panels
      in all, with the stations at s = span (1 - cos(pi k / n)) / 2, clustered at the
      root and the tip, each a WingCrossSection one panel wide with its edges
      interpolated from the outline. Ptera Software's own "cosine" spacing would
      cluster within each section instead, at every outline point.

    A chord under root_chord_m (the tip's zero chord, where the edges meet) is raised to
    it, since a WingCrossSection's chord must be positive.

    :param wing_parameters: The wing file's contents, or its path.
    :param control_surface_symmetry_type: Each WingCrossSection's control surface
        symmetry type: "symmetric" for a symmetric Wing's, or None for a plain or
        mirror only Wing's, which Ptera Software requires. The default is None.
    :return: The WingCrossSections, root first.
    """
    wing_parameters = _load_wing_parameters(wing_parameters)
    meshing = _meshing(wing_parameters)
    # The scale from the outline's millimeters to meters at the wing's span.
    span_m = float(wing_parameters["spar_length_m"]) + float(
        wing_parameters["shoulder_offset_m"]
    )
    scale_m_per_mm = (
        2.0 * span_m / float(wing_parameters["outline_reference_length_m"]) / 1000.0
    )
    leading_edge_x_mm = np.array(wing_parameters["leading_edge_x_mm"], dtype=float)
    leading_edge_y_mm = np.array(wing_parameters["leading_edge_y_mm"], dtype=float)
    trailing_edge_x_mm = np.array(wing_parameters["trailing_edge_x_mm"], dtype=float)
    trailing_edge_y_mm = np.array(wing_parameters["trailing_edge_y_mm"], dtype=float)
    panel_width_m = float(meshing["spanwise_panel_width_m"])

    if meshing["spanwise_spacing"] == "uniform":
        # A station at every outline point, with a leading edge point close to a
        # trailing edge point merged into its station (the examples' rule).
        tolerance_mm = float(meshing["merge_tolerance_mm"])
        station_y_mm = np.array(
            sorted(
                set(trailing_edge_y_mm.tolist())
                | {
                    float(y)
                    for y in leading_edge_y_mm
                    if np.min(np.abs(y - trailing_edge_y_mm)) > tolerance_mm
                }
            )
        )
        # Each section's panels: its width over the panel width, at least one.
        section_panels = [
            max(1, round(float(width) * scale_m_per_mm / panel_width_m))
            for width in np.diff(station_y_mm)
        ]
    else:
        # The stations on a cosine over the whole span (from the root's to the tip's
        # outline point), one panel per section.
        root_mm = float(min(leading_edge_y_mm.min(), trailing_edge_y_mm.min()))
        tip_mm = float(max(leading_edge_y_mm.max(), trailing_edge_y_mm.max()))
        count = max(1, round((tip_mm - root_mm) * scale_m_per_mm / panel_width_m))
        fractions = (1.0 - np.cos(np.pi * np.arange(count + 1) / count)) / 2.0
        station_y_mm = root_mm + (tip_mm - root_mm) * fractions
        section_panels = [1] * count

    # The edges at each station, interpolated along the outline (exact at its points).
    station_le_x_mm = np.interp(station_y_mm, leading_edge_y_mm, leading_edge_x_mm)
    station_te_x_mm = np.interp(station_y_mm, trailing_edge_y_mm, trailing_edge_x_mm)
    airfoil_name = str(wing_parameters["airfoil"])
    sections = []
    for index, y_mm in enumerate(station_y_mm):
        last = index == len(station_y_mm) - 1
        # The chord (m), at least the root chord.
        chord = max(
            float(station_te_x_mm[index] - station_le_x_mm[index]) * scale_m_per_mm,
            float(meshing["root_chord_m"]),
        )
        # The leading edge's offset from the previous station's (m, x aft and y
        # outboard), zero at the root.
        if index == 0:
            Lp_Wcsp_Lpp = (0.0, 0.0, 0.0)
        else:
            Lp_Wcsp_Lpp = (
                float(station_le_x_mm[index] - station_le_x_mm[index - 1])
                * scale_m_per_mm,
                float(y_mm - station_y_mm[index - 1]) * scale_m_per_mm,
                0.0,
            )
        sections.append(
            geometry.wing_cross_section.WingCrossSection(
                num_spanwise_panels=None if last else section_panels[index],
                chord=chord,
                Lp_Wcsp_Lpp=Lp_Wcsp_Lpp,
                angles_Wcsp_to_Wcs_ixyz=(0.0, 0.0, 0.0),
                control_surface_symmetry_type=control_surface_symmetry_type,
                control_surface_hinge_point=0.75,
                control_surface_deflection=0.0,
                spanwise_spacing=None if last else "uniform",
                airfoil=geometry.airfoil.Airfoil(name=airfoil_name),
            )
        )
    return sections


def _level_data(robot: robot_description_mod.RobotDescription) -> mujoco.MjData:
    """Returns the robot posed at its reference pose with every drive's wings level, its
    kinematics computed."""
    model = robot.model
    data = mujoco.MjData(model)
    for drive in robot.drives:
        data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
            drive.level_gearbox_crank_joint_angle_rad
        )
    mujoco.mj_kinematics(model, data)
    return data


def build_multibody_airplane(
    robot: robot_description_mod.RobotDescription,
    wing_parameters: Sequence[dict[str, Any] | str | Path],
    flap_angles_deg: Sequence[float] | None = None,
    weight: float = 0.0,
    extra_wings: Sequence[geometry.wing.Wing] = (),
    name: str = "Robot",
) -> MultibodyAirplane:
    """Returns a robot's Airplane, its Wings placed on the robot's wings, as a
    MultibodyAirplane.

    It exists so a multibody run's Wings are placed from the robot itself, not by hand:
    each Wing's leading edge root is its root frame's origin and every plane of symmetry
    is the robot's centerline (see the module docstring). It replaces the placement in
    experimental/mujoco_faav/wing_overlay.py and robot_free_flight.py.

    The Airplane's CG is CgP1 (its geometry axes are the body axes turned 180 deg about
    y). Its Wings are each drive's, in the robot's drive order, then extra_wings, which
    are on the base body (a tail, for one). A drive with a mirrored wing gives a
    symmetric Wing on its right wing's root, which Ptera Software follows with its
    reflection, so it flaps two Wings. Each Wing's wing axes are turned by its drive's
    flap angle about the geometry axes' x axis, as a FlapDrivenAeroelasticWingMovement
    turns them.

    :param robot: The RobotDescription.
    :param wing_parameters: One wing file's contents, or its path, per drive, in the
        robot's drive order.
    :param flap_angles_deg: Each drive's flap angle at the start, in degrees, or None
        for every drive's wings level (zero). The default is None.
    :param weight: The Airplane's weight, in Newtons (the robot's mass times the
        magnitude of g_E for the multibody problem). The default is 0.0.
    :param extra_wings: Wings on the base body, after the drives' Wings. The default is
        an empty tuple.
    :param name: The Airplane's name. The default is "Robot".
    :return: The MultibodyAirplane.
    """
    if not isinstance(robot, robot_description_mod.RobotDescription):
        raise TypeError("robot must be a RobotDescription.")
    drives = robot.drives
    wing_parameters = list(wing_parameters)
    if len(wing_parameters) != len(drives):
        raise ValueError(
            f"wing_parameters has {len(wing_parameters)} entries, but the robot has "
            f"{len(drives)} drives."
        )
    flap_angles = (
        [0.0] * len(drives) if flap_angles_deg is None else list(flap_angles_deg)
    )
    if len(flap_angles) != len(drives) or not all(
        math.isfinite(float(angle)) and abs(float(angle)) <= 90.0
        for angle in flap_angles
    ):
        raise ValueError(
            "flap_angles_deg must give each drive a finite flap angle within 90 deg."
        )

    # Every wing root's place with the wings level, relative to CgP1 in geometry axes:
    # its root frame's origin (on its hinge), fixed on its root body.
    data = _level_data(robot)
    model = robot.model
    bodies = [body for drive in drives for body in drive.wing_root_bodies.values()]
    loads = _robot_loads.RobotLoads(robot, bodies)
    roots: list[dict[str, np.ndarray]] = []
    for drive in drives:
        roots.append(
            {
                key: loads.point_GP1_CgP1(
                    data, data.site_xpos[model.site(site).id].copy()
                )
                for key, site in drive.wing_root_sites.items()
            }
        )

    # The robot's centerline: midway between its rightmost and leftmost wing roots
    # (geometry axes' y is to the right), or the datum's xz plane if all its wings are
    # on one side.
    datum = loads.point_GP1_CgP1(
        data, data.site_xpos[model.site(robot_description_mod._DATUM_SITE).id].copy()
    )
    root_ys = [
        float(point[1]) for drive_roots in roots for point in drive_roots.values()
    ]
    if max(root_ys) > datum[1] and min(root_ys) < datum[1]:
        center_y = 0.5 * (max(root_ys) + min(root_ys))
    else:
        center_y = float(datum[1])
    symmetryPoint_G_Cg = np.array([0.0, center_y, 0.0])

    wings: list[geometry.wing.Wing] = []
    wing_bodies: list[str | None] = []
    drive_wing_indices: list[list[int]] = []
    for drive, drive_roots, parameters, flap_angle in zip(
        drives, roots, wing_parameters, flap_angles
    ):
        parameters = _load_wing_parameters(parameters)
        meshing = _meshing(parameters)
        angles = (float(flap_angle), 0.0, 0.0)
        first_index = len(wing_bodies)
        if "mirrored_wing" in drive_roots:
            # One symmetric Wing on the right root, and its reflection (Ptera Software
            # adds it as the next Wing) on the left root.
            right_key, left_key = sorted(
                ("wing", "mirrored_wing"), key=lambda key: -drive_roots[key][1]
            )
            wings.append(
                geometry.wing.Wing(
                    wing_cross_sections=outline_wing_cross_sections(
                        parameters, control_surface_symmetry_type="symmetric"
                    ),
                    name=f"{drive.name} Wing",
                    Ler_Gs_Cgs=tuple(float(v) for v in drive_roots[right_key]),
                    angles_Gs_to_Wn_ixyz=angles,
                    symmetric=True,
                    mirror_only=False,
                    symmetryNormal_G=(0.0, 1.0, 0.0),
                    symmetryPoint_G_Cg=tuple(symmetryPoint_G_Cg),
                    explode_into_strips=True,
                    num_chordwise_panels=meshing["num_chordwise_panels"],
                    chordwise_spacing=meshing["chordwise_spacing"],
                )
            )
            wing_bodies += [
                drive.wing_root_bodies[right_key],
                drive.wing_root_bodies[left_key],
            ]
        else:
            # One Wing: plain on the right, or on the left a mirror only Wing given at
            # its root's reflection across the centerline.
            root = drive_roots["wing"].copy()
            left = root[1] < center_y
            if left:
                root[1] = 2.0 * center_y - root[1]
            wings.append(
                geometry.wing.Wing(
                    wing_cross_sections=outline_wing_cross_sections(parameters),
                    name=f"{drive.name} Wing",
                    Ler_Gs_Cgs=tuple(float(v) for v in root),
                    angles_Gs_to_Wn_ixyz=angles,
                    symmetric=False,
                    mirror_only=left,
                    symmetryNormal_G=(0.0, 1.0, 0.0) if left else None,
                    symmetryPoint_G_Cg=tuple(symmetryPoint_G_Cg) if left else None,
                    explode_into_strips=True,
                    num_chordwise_panels=meshing["num_chordwise_panels"],
                    chordwise_spacing=meshing["chordwise_spacing"],
                )
            )
            wing_bodies.append(drive.wing_root_bodies["wing"])
        drive_wing_indices.append(list(range(first_index, len(wing_bodies))))

    # The extra Wings, after the drives'. Ptera Software adds a symmetric Wing's
    # reflection after it, so every Wing the Airplane has after the drives' (each extra
    # Wing and any reflection) is on the base body.
    wings += list(extra_wings)
    airplane = geometry.airplane.Airplane(
        wings=wings, name=name, Cg_GP1_CgP1=(0.0, 0.0, 0.0), weight=weight
    )
    wing_bodies += [None] * (len(airplane.wings) - len(wing_bodies))
    return MultibodyAirplane(
        airplane, wing_bodies, drive_wing_indices, symmetryPoint_G_Cg
    )
