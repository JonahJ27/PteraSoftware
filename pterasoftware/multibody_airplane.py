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

import copy
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import _robot_loads, _transformations, geometry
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

# The least distance from the robot's centerline at which a wing's Wing may start (m),
# unless a drive wings entry's "centerline_gap_m" says otherwise. A Wing starts at its
# membrane's inboard edge, which can be inboard of its pivot (the FAAV's two membranes
# overlap at the centerline by 3.8 mm), so this keeps the left and right Wings 10 mm
# apart at level, away from each other's opposite root vortices; a membrane that stops
# farther out keeps its own edge. Measured on the FAAV (free wake, 81 time steps): the
# wings' forces and root wakes at 0.5, 5, and 12.5 mm agreed (a 2.5% larger peak force
# at 0.5 mm, from the strip's area).
_CENTERLINE_GAP_M = 5e-3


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
        "_level_airplane",
        "_rotation_point_offsets",
    )

    def __init__(
        self,
        airplane: geometry.airplane.Airplane,
        wing_bodies: Sequence[str | None],
        drive_wing_indices: Sequence[Sequence[int]],
        symmetryPoint_G_Cg: np.ndarray,
        level_airplane: geometry.airplane.Airplane | None = None,
        rotation_point_offsets: Sequence[np.ndarray] | None = None,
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
        :param level_airplane: The same Airplane with every drive's wings level (its
            Wings' angles zero), which the movement starts from, or None for airplane.
            The default is None.
        :param rotation_point_offsets: For each of the Airplane's Wings, its rotation
            point's offset from its leading edge root at zero angles (in its geometry
            axes after accounting for symmetry, m), as a WingMovement's
            rotationPointOffset_Gs_Ler takes it, or None for all zero. The default is
            None.
        :return: None
        """
        self._airplane = airplane
        self._level_airplane = airplane if level_airplane is None else level_airplane
        self._rotation_point_offsets = tuple(
            np.zeros(3) if offset is None else np.array(offset, dtype=float)
            for offset in (
                rotation_point_offsets
                if rotation_point_offsets is not None
                else [None] * len(airplane.wings)
            )
        )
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
    def rotation_point_offsets(self) -> tuple[np.ndarray, ...]:
        """For each of the Airplane's Wings, its rotation point's offset from its
        leading edge root at zero angles (in its geometry axes after accounting for
        symmetry, m): on its hinge's line for a driven Wing, zero otherwise.

        Its movement (airplane_movement) takes it as rotationPointOffset_Gs_Ler.
        """
        return tuple(offset.copy() for offset in self._rotation_point_offsets)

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
        It starts from the Airplane with the wings level, since a movement places a Wing
        turned about a rotation point off its leading edge root from that Wing's root at
        zero angles, and gives each driven Wing its rotation point on its hinge.

        :return: The AeroelasticAirplaneMovement.
        """
        wing_movements: list[Any] = []
        for wing, body, offset in zip(
            self._level_airplane.wings, self._wing_bodies, self._rotation_point_offsets
        ):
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
                        rotationPointOffset_Gs_Ler=tuple(float(v) for v in offset),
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
            base_airplane=self._level_airplane, wing_movements=wing_movements
        )


def _load_wing_parameters(wing_parameters: dict[str, Any] | str | Path) -> dict:
    """Returns a wing file's contents, from its path or as given."""
    if isinstance(wing_parameters, dict):
        return wing_parameters
    return dict(json.loads(Path(wing_parameters).read_text(encoding="utf-8")))


def _meshing(wing_parameters: dict[str, Any], outline: bool = True) -> dict[str, Any]:
    """Returns a wing file's (or a tail surface's) meshing block, checked: its panel
    counts and widths positive and its spacings known.

    An outline's block also needs merge_tolerance_mm, which a shape measured from the
    CAD doesn't use.
    """
    meshing = wing_parameters.get("meshing")
    if not isinstance(meshing, dict):
        raise ValueError('The wing file has no "meshing" block.')
    required = [
        "num_chordwise_panels",
        "chordwise_spacing",
        "spanwise_panel_width_m",
        "spanwise_spacing",
        "root_chord_m",
    ]
    if outline:
        required.append("merge_tolerance_mm")
    tolerance = meshing.get("outline_tolerance_m")
    if tolerance is not None and (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or tolerance <= 0
    ):
        raise ValueError('"outline_tolerance_m" must be a positive number.')
    for key in required:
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


def _triangles(
    model: mujoco.MjModel, data: mujoco.MjData, bodies: Sequence[str]
) -> np.ndarray:
    """Returns the mesh triangles of the given bodies' geoms, posed, in world axes
    relative to the world origin, as an (n, 3, 3) ndarray of floats in meters."""
    body_ids = {model.body(name).id for name in bodies}
    triangles = []
    for geom in range(model.ngeom):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if int(model.geom_bodyid[geom]) not in body_ids:
            continue
        mesh = model.geom_dataid[geom]
        vertex_start = model.mesh_vertadr[mesh]
        # The mesh's vertices in its geom's frame, turned and moved into world axes.
        vertices = (
            model.mesh_vert[vertex_start : vertex_start + model.mesh_vertnum[mesh]]
            @ data.geom_xmat[geom].reshape(3, 3).T
            + data.geom_xpos[geom]
        )
        face_start = model.mesh_faceadr[mesh]
        faces = model.mesh_face[face_start : face_start + model.mesh_facenum[mesh]]
        triangles.append(vertices[faces])
    if not triangles:
        raise ValueError(
            f"The CAD bodies {list(bodies)} have no mesh geoms to measure."
        )
    return np.concatenate(triangles)


def _slice_edges(
    triangles: np.ndarray,
    origin: np.ndarray,
    chord: np.ndarray,
    span: np.ndarray,
    station: float,
) -> tuple[float, float] | None:
    """Returns the leading and trailing edges' chordwise coordinates (m, along chord
    from origin) where the plane at a spanwise station (m, along span from origin,
    perpendicular to span) cuts a surface's triangles, or None where it misses them.

    The leading edge is the cut's least chordwise coordinate and the trailing edge its
    greatest, so a surface is its outline in the plane its chord and span directions
    span (its thickness doesn't matter).
    """
    chordwise = (triangles - origin) @ chord
    spanwise = (triangles - origin) @ span
    cuts = []
    # Each triangle's three edges: where an edge's ends lie on either side of the
    # station, the cut point's chordwise coordinate by linear interpolation along it.
    for start in range(3):
        end = (start + 1) % 3
        start_s, end_s = spanwise[:, start], spanwise[:, end]
        crossing = ((start_s - station) * (end_s - station) <= 0.0) & (start_s != end_s)
        fraction = (station - start_s[crossing]) / (end_s[crossing] - start_s[crossing])
        cuts.append(
            chordwise[crossing, start]
            + fraction * (chordwise[crossing, end] - chordwise[crossing, start])
        )
    all_cuts = np.concatenate(cuts)
    if all_cuts.size == 0:
        return None
    return float(all_cuts.min()), float(all_cuts.max())


def _span_stations(length_m: float, meshing: dict[str, Any]) -> np.ndarray:
    """Returns the spanwise stations (m from the root) for a surface of a span length:

    the length over the panel width, rounded (at least one), panels, equally spaced for
    "uniform" spanwise spacing or on a cosine over the span for "cosine".
    """
    count = max(1, round(length_m / float(meshing["spanwise_panel_width_m"])))
    if meshing["spanwise_spacing"] == "uniform":
        fractions = np.arange(count + 1) / count
    else:
        fractions = (1.0 - np.cos(np.pi * np.arange(count + 1) / count)) / 2.0
    return np.asarray(length_m * fractions, dtype=float)


# How close a wing's leading edge part must come to its membrane, chordwise, to count as
# the membrane's leading edge at a station (m). Where it's farther (a cutout in the
# membrane at the root, as the FAAV's has), the spar runs ahead on its own and the
# membrane's own leading edge is the wing's.
_ATTACHED_GAP_M = 3e-3

# The narrowest strip the outline refinement can add, as a fraction of the meshing
# block's spanwise panel width. A narrow strip is a long, thin ring vortex (a 2.5 mm
# strip on the FAAV's 34 mm trailing edge panels has an aspect ratio of about 13), whose
# collocation point sits close to its own long legs and its neighbors', so its row of
# the bound system is dominated by a few large, nearly equal terms and its strength is
# sensitive to anything nearby, such as a freshly shed wake row. The bound system is
# then poorly conditioned (its solution amplifies small changes in its matrix or right
# hand side). It was an eighth of the panel width, which on the FAAV made 2.5 mm strips
# at the tip, and in a tumbling free flight their strengths grew 150 times over three
# time steps before the run broke down. Half the panel width keeps every strip at least
# half as wide as the panels around it.
_NARROWEST_STRIP_FRACTION = 0.5


def _wing_cut(
    leading_edge_triangles: np.ndarray,
    membrane_triangles: np.ndarray,
    origin: np.ndarray,
    chord: np.ndarray,
    span: np.ndarray,
    station: float,
) -> tuple[float, float] | None:
    """Returns a wing's leading and trailing edges at a station (see _slice_edges),
    following its CAD outline: the membrane's slice, extended forward to the leading
    edge part's where that part touches it (within _ATTACHED_GAP_M), and the membrane's
    own leading edge where the part runs ahead alone (a cutout at the root)."""
    membrane = _slice_edges(membrane_triangles, origin, chord, span, station)
    leading_edge = _slice_edges(leading_edge_triangles, origin, chord, span, station)
    if membrane is None:
        return None
    if leading_edge is not None and leading_edge[1] >= membrane[0] - _ATTACHED_GAP_M:
        return min(leading_edge[0], membrane[0]), max(leading_edge[1], membrane[1])
    return membrane


def _refined_stations(
    stations: np.ndarray, cut_at: Any, tolerance: float | None, narrowest: float
) -> list[float]:
    """Returns stations with more added where the outline bends: each interval whose
    straight edges (the leading and trailing edges at its ends, joined) stray more than
    tolerance (m) from the outline's at its middle is halved, until none do or halving
    would make it narrower than narrowest (m), so no panel gets too thin for the UVLM.

    Without a tolerance, the stations are returned as they are.
    """
    if tolerance is None:
        return [float(station) for station in stations]
    refined = [float(stations[0])]
    for start, end in zip(stations[:-1], stations[1:]):
        pending = [(float(start), float(end))]
        added: list[float] = []
        while pending:
            low, high = pending.pop()
            middle = 0.5 * (low + high)
            low_cut, high_cut, middle_cut = cut_at(low), cut_at(high), cut_at(middle)
            if None in (low_cut, high_cut, middle_cut) or high - low < 2.0 * narrowest:
                continue
            straight = [0.5 * (low_cut[edge] + high_cut[edge]) for edge in (0, 1)]
            if (
                max(abs(middle_cut[edge] - straight[edge]) for edge in (0, 1))
                > tolerance
            ):
                added.append(middle)
                pending += [(low, middle), (middle, high)]
        refined += sorted(added) + [float(end)]
    return refined


def _cad_cross_sections(
    cut_at: Any,
    tip: float,
    meshing: dict[str, Any],
    airfoil_name: str,
    name: str,
    start: float = 0.0,
) -> tuple[list[geometry.wing_cross_section.WingCrossSection], float]:
    """Returns WingCrossSections tracing a CAD surface's outline from its root station
    to its tip, and the root station's leading edge.

    It exists so a Wing's shape comes from the CAD itself, which defines the robot's
    surfaces, rather than from a separately drawn outline. It replaces
    experimental/mujoco_faav/tail_from_cad.py's _sections.

    The outline is cut at the meshing block's spanwise stations (from start out to tip),
    with more stations where it bends if the block gives "outline_tolerance_m" (see
    _refined_stations, no narrower than _NARROWEST_STRIP_FRACTION of the panel width),
    and each station becomes a WingCrossSection one spanwise panel wide: its chord the
    cut's trailing edge minus its leading edge (at least root_chord_m), and its leading
    edge's offset from the previous station's in the surface's own axes (x along chord,
    aft, and y along span). The root station's leading edge is returned, so the Wing's
    leading edge root can be placed where the CAD's outline starts: on the chord's line
    through the origin, which for a wing is its hinge's. The root and the tip are cut a
    hundredth of a millimeter inside, where the plane would graze an edge.

    :param cut_at: A function of a spanwise station (m from the origin) that returns the
        outline's leading and trailing edges there (m along the chord from the origin),
        or None where it misses (see _slice_edges and _wing_cut).
    :param tip: The surface's span out to its tip (m).
    :param meshing: The surface's meshing block (checked).
    :param airfoil_name: Each WingCrossSection's airfoil.
    :param name: The surface's name, for errors.
    :param start: The root station (m from the origin along the span, negative inboard
        of it). The default is 0.0.
    :return: A tuple of the WingCrossSections, root first, and the root station's
        leading edge (m along the chord from the origin).
    """
    if tip <= start:
        raise ValueError(f"The CAD surface of {name} has no span outboard of its root.")
    tolerance = meshing.get("outline_tolerance_m")

    def probed(station: float) -> Any:
        # The cut a hundredth of a millimeter inside the root and the tip.
        return cut_at(min(max(float(station), start + 1e-5), tip - 1e-5))

    stations = np.array(
        _refined_stations(
            start + _span_stations(tip - start, meshing),
            probed,
            None if tolerance is None else float(tolerance),
            # No refined strip narrower than _NARROWEST_STRIP_FRACTION of the panel
            # width. It was an eighth (0.125), which made poorly conditioned strips.
            _NARROWEST_STRIP_FRACTION * float(meshing["spanwise_panel_width_m"]),
        )
    )
    cuts = []
    for station in stations:
        probe = min(max(float(station), start + 1e-5), tip - 1e-5)
        cut = cut_at(probe)
        if cut is None:
            raise ValueError(
                f"The CAD surface of {name} has a gap {station * 1e3:.2f} mm out along "
                "its span, so its outline can't be cut there."
            )
        cuts.append(cut)
    sections = []
    for index, (station, (leading_edge, trailing_edge)) in enumerate(
        zip(stations, cuts)
    ):
        last = index == len(stations) - 1
        Lp_Wcsp_Lpp = (
            (0.0, 0.0, 0.0)
            if index == 0
            else (
                leading_edge - cuts[index - 1][0],
                float(station - stations[index - 1]),
                0.0,
            )
        )
        sections.append(
            geometry.wing_cross_section.WingCrossSection(
                num_spanwise_panels=None if last else 1,
                chord=max(trailing_edge - leading_edge, float(meshing["root_chord_m"])),
                Lp_Wcsp_Lpp=Lp_Wcsp_Lpp,
                angles_Wcsp_to_Wcs_ixyz=(0.0, 0.0, 0.0),
                control_surface_symmetry_type=None,
                control_surface_hinge_point=0.75,
                control_surface_deflection=0.0,
                spanwise_spacing=None if last else "uniform",
                airfoil=geometry.airfoil.Airfoil(name=airfoil_name),
            )
        )
    return sections, float(cuts[0][0])


def _measure_surface(
    triangles: np.ndarray,
    outboard_world: np.ndarray,
    parent: dict[str, np.ndarray] | None,
    name: str,
) -> dict[str, np.ndarray]:
    """Returns a thin CAD surface's root leading edge and its chordwise and spanwise
    unit vectors, in world axes at the reference pose (the robot's body axes).

    It exists so a surface's Wing is measured from its plate, not typed: its plane is
    its vertices' least spread direction (a principal component of the points, not the
    mass), its chord the body's aft direction projected into the plane, and its span
    perpendicular to the chord in the plane, toward outboard_world. Its root leading
    edge is its most forward vertex within 2 mm of its innermost span. A hinged surface
    (a ruddervator, with its parent the fin it hinges on) instead takes the parent's
    span as its hinge and span, its chord perpendicular to the hinge in its own plate
    (so its deflection as the CAD exports it is kept), and its root where its slice at
    the parent's root station starts along the parent's chord. It replaces
    experimental/mujoco_faav/tail_from_cad.py's plate and _root_leading_edge.

    :param triangles: The surface's triangles, (n, 3, 3), in world axes (m).
    :param outboard_world: Its outboard direction, in world axes.
    :param parent: The parent surface's measurement for a hinged surface, or None.
    :param name: The surface's name, for errors.
    :return: A dict of its "root" (m), "chord", and "span" (unit vectors).
    """
    # Each vertex once: a triangle list repeats a vertex for every triangle that uses
    # it, which would weight the plane's fit toward the most shared vertices and tilt it
    # by up to the plate's thickness over its size.
    points = np.unique(triangles.reshape(-1, 3), axis=0)
    centroid = points.mean(axis=0)
    # The plate's normal: the vertices' direction of least spread.
    _, _, principal = np.linalg.svd(points - centroid, full_matrices=False)
    normal = principal[2]
    if parent is not None:
        # Hinged: the parent's span is the hinge, and the chord is perpendicular to it
        # in this plate, pointed aft like the parent's.
        span = parent["span"]
        chord = np.cross(span, normal)
        chord /= np.linalg.norm(chord)
        if chord @ parent["chord"] < 0.0:
            chord = -chord
        cut = _slice_edges(
            triangles, parent["root"], parent["chord"], parent["span"], 1e-5
        )
        if cut is None:
            raise ValueError(f"{name} doesn't reach its parent surface's root.")
        root = parent["root"] + cut[0] * parent["chord"]
        return {"root": root, "chord": chord, "span": span}
    # The body's aft direction (world -x at the reference pose) projected into the
    # plane, and the span perpendicular to it in the plane, outboard.
    aft = np.array([-1.0, 0.0, 0.0])
    chord = aft - (aft @ normal) * normal
    if np.linalg.norm(chord) < 1e-6:
        raise ValueError(f"{name}'s plane is perpendicular to the body's x axis.")
    chord /= np.linalg.norm(chord)
    span = np.cross(normal, chord)
    if span @ np.asarray(outboard_world, dtype=float) < 0.0:
        span = -span
    # The root leading edge: the most forward vertex near the innermost span.
    spans = (points - centroid) @ span
    band = points[spans < spans.min() + 2e-3]
    root = band[np.argmin(band @ chord)]
    return {"root": np.array(root, dtype=float), "chord": chord, "span": span}


def cad_surface_wings(
    robot: robot_description_mod.RobotDescription,
    surfaces: dict[str, Any] | str | Path,
) -> list[geometry.wing.Wing]:
    """Returns Wings measured from a robot's CAD surfaces (a tail's, for one), each on
    the base body, for build_multibody_airplane's extra_wings.

    It exists so a robot's fixed surfaces come from its CAD, as its wings do, with the
    CAD's names and meshing in a file rather than in code. It replaces
    experimental/mujoco_faav/tail_from_cad.py's build_tail_wings.

    The surfaces (for example robots/faav/faav_mujoco_wings.json's) are a "surfaces"
    list and a "centerline_surfaces" pair. Each surface has a "name" (the robot's
    overlay names its CAD bodies, RobotDescription.surface_bodies, so this file holds no
    CAD names), its "outboard" direction (in the robot's body axes, FRD), an "airfoil",
    a meshing block (as a wing file's, without merge_tolerance_mm), and optionally
    "hinged_to", an earlier surface it is hinged on (see _measure_surface). Each is
    measured at the reference pose, sliced into WingCrossSections (_cad_cross_sections),
    and placed relative to CgP1 in geometry axes, its wing axes turned so its span and
    chord are the measured ones: by its span's angle about the geometry axes' x axis,
    then by its chord's about its own y axis. A surface whose outboard points left is a
    mirror only Wing, given at its reflection across the plane midway between the two
    centerline_surfaces' roots (the tail's centerline, which needn't be the robot's).
    Each surface starts no nearer that centerline than its entry's "centerline_gap_m" (5
    mm by default, as the main wings' gap), measured across the centerline at its root,
    so surfaces meeting there (an inverted V's fins) don't shed opposite root vortices
    on top of each other. A surface in the centerline's plane starts at its root.

    :param robot: The RobotDescription.
    :param surfaces: The surfaces file's contents, or its path.
    :return: The Wings, in the file's order.
    """
    if not isinstance(robot, robot_description_mod.RobotDescription):
        raise TypeError("robot must be a RobotDescription.")
    if not isinstance(surfaces, dict):
        surfaces = dict(json.loads(Path(surfaces).read_text(encoding="utf-8")))
    entries = surfaces.get("surfaces")
    if not isinstance(entries, list) or not entries:
        raise ValueError('The surfaces file needs a "surfaces" list.')
    model = robot.model
    data = _level_data(robot)
    loads = _robot_loads.RobotLoads(robot, [None])
    # The passive rotation from geometry axes to world axes (the body axes here).
    R_pas_GP1_to_world = loads.R_pas_GP1_to_world(data)

    # Measure every surface in world axes, a hinged one after its parent.
    measured: dict[str, dict[str, Any]] = {}
    for entry in entries:
        name = str(entry["name"])
        parent_name = entry.get("hinged_to")
        if parent_name is not None and parent_name not in measured:
            raise ValueError(
                f'{name} is hinged to "{parent_name}", which must be listed before it.'
            )
        # The surface's CAD bodies, which the robot's overlay names.
        surface_bodies = robot.surface_bodies
        if name not in surface_bodies:
            raise ValueError(
                f'The robot\'s overlay names no surface "{name}" (its "surfaces" list '
                "gives each surface's CAD bodies)."
            )
        triangles = _triangles(model, data, list(surface_bodies[name]))
        outboard = np.array(entry["outboard"], dtype=float)
        measurement: dict[str, Any] = dict(
            _measure_surface(
                triangles,
                outboard,
                None if parent_name is None else measured[parent_name],
                name,
            )
        )
        measurement["triangles"] = triangles
        measurement["left"] = bool(outboard[1] < 0.0)
        measured[name] = measurement

    # The centerline (y in geometry axes, from CgP1): midway between two surfaces'
    # roots.
    pair = surfaces.get("centerline_surfaces")
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or any(surface not in measured for surface in pair)
    ):
        raise ValueError(
            '"centerline_surfaces" must name two of the surfaces, whose roots the '
            "centerline is midway between."
        )
    center_y = 0.5 * sum(
        float(loads.point_GP1_CgP1(data, measured[surface]["root"])[1])
        for surface in pair
    )

    wings = []
    for entry in entries:
        name = str(entry["name"])
        measurement = measured[name]
        meshing = _meshing(entry, outline=False)
        # The root, chord, and span in geometry axes; a left surface's reflected across
        # the centerline, since its Wing is given as its reflection.
        root_G = loads.point_GP1_CgP1(data, measurement["root"])
        chord_G = R_pas_GP1_to_world.T @ measurement["chord"]
        span_G = R_pas_GP1_to_world.T @ measurement["span"]
        left = measurement["left"]
        if left:
            root_G[1] = 2.0 * center_y - root_G[1]
            chord_G[1] = -chord_G[1]
            span_G[1] = -span_G[1]
        # The wing axes' turn: first about the geometry axes' x axis by the span's angle
        # (positive raises the tip), then about the turned y axis (the span) so the
        # chord, (cos b, 0, -sin b) in the first turn's axes, is the measured one.
        angle_x = math.atan2(float(span_G[2]), float(span_G[1]))
        R_x = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(angle_x), -math.sin(angle_x)],
                [0.0, math.sin(angle_x), math.cos(angle_x)],
            ]
        )
        chord_turned = R_x.T @ chord_G
        angle_y = math.atan2(-float(chord_turned[2]), float(chord_turned[0]))
        # A Wing's angles must be within 90 deg. A surface measured exactly at 90 deg (a
        # vertical fin) can come out a hair past it from the plate's fit, so within 1e-6
        # deg it is held to 90 deg; farther past, it leans to the other side, and its
        # outboard direction should say so.
        angles_deg = []
        for angle in (angle_x, angle_y):
            degrees = math.degrees(angle)
            if abs(degrees) > 90.0 + 1e-6:
                raise ValueError(
                    f"{name} is turned {degrees:.4f} deg, past 90 deg, so its outboard "
                    "direction points to the wrong side."
                )
            angles_deg.append(max(-90.0, min(90.0, degrees)))
        triangles = measurement["triangles"]
        origin, chord, span = (
            measurement["root"],
            measurement["chord"],
            measurement["span"],
        )
        # The span station the surface starts at: its root, unless that is nearer the
        # tail's centerline than the entry's "centerline_gap_m" (_CENTERLINE_GAP_M by
        # default), as the main wings' are. It exists because two surfaces meeting at
        # the centerline (an inverted V's fins) shed opposite root vortices a fraction
        # of a millimeter apart, which flung their wakes' root points (on the FAAV, the
        # fins' roots were 0.77 mm apart and the right fin's newest root wake point
        # moved at up to 5000 m/s). A surface in the centerline's plane (a vertical fin)
        # has no sideways span, so it starts at its root.
        gap = entry.get("centerline_gap_m", _CENTERLINE_GAP_M)
        if isinstance(gap, bool) or not isinstance(gap, (int, float)) or gap <= 0:
            raise ValueError(f'{name}\'s "centerline_gap_m" must be a positive number.')
        # The root's distance from the centerline, and how fast the span moves away from
        # it (both in geometry axes, m and m per m of span).
        root_distance = abs(float(root_G[1]) - center_y)
        sideways = abs(float(span_G[1]))
        start = 0.0
        if sideways > 1e-6 and root_distance < float(gap):
            start = (float(gap) - root_distance) / sideways
        sections, root_leading_edge = _cad_cross_sections(
            lambda station: _slice_edges(triangles, origin, chord, span, station),
            float(np.max((triangles - origin) @ span)),
            meshing,
            str(entry["airfoil"]),
            name,
            start=start,
        )
        # The measured root is the surface's most forward point at its root, so its root
        # station's leading edge is there to the slice's precision; place the Wing where
        # the slice starts (start along the span, then the station's leading edge along
        # the chord).
        root_G = root_G + start * span_G + root_leading_edge * chord_G
        wings.append(
            geometry.wing.Wing(
                wing_cross_sections=sections,
                name=name,
                Ler_Gs_Cgs=tuple(float(v) for v in root_G),
                angles_Gs_to_Wn_ixyz=(angles_deg[0], angles_deg[1], 0.0),
                symmetric=False,
                mirror_only=left,
                symmetryNormal_G=(0.0, 1.0, 0.0) if left else None,
                symmetryPoint_G_Cg=(0.0, center_y, 0.0) if left else None,
                explode_into_strips=False,
                num_chordwise_panels=meshing["num_chordwise_panels"],
                chordwise_spacing=meshing["chordwise_spacing"],
            )
        )
    return wings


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


def _load_wings_file(
    wings_file: dict[str, Any] | str | Path,
) -> tuple[dict[str, Any], Path]:
    """Returns a wings file's contents and the folder its relative paths are in (the
    file's own, or the working directory for contents given directly)."""
    if isinstance(wings_file, dict):
        return wings_file, Path.cwd()
    path = Path(wings_file)
    return dict(json.loads(path.read_text(encoding="utf-8"))), path.parent


def build_multibody_airplane(
    robot: robot_description_mod.RobotDescription,
    wings_file: dict[str, Any] | str | Path | None = None,
    flap_angles_deg: Sequence[float] | None = None,
    weight: float = 0.0,
    extra_wings: Sequence[geometry.wing.Wing] = (),
    name: str = "Robot",
) -> MultibodyAirplane:
    """Returns a robot's Airplane, its Wings placed on the robot's wings and measured
    from its CAD, as a MultibodyAirplane.

    It exists so a multibody run's Wings are placed from the robot itself, not by hand:
    each Wing's leading edge root is its root frame's origin and every plane of symmetry
    is the robot's centerline (see the module docstring). It replaces the placement in
    experimental/mujoco_faav/wing_overlay.py and robot_free_flight.py.

    The wings file (the robot's, RobotDescription.wings_path, by default; for example
    robots/faav/faav_mujoco_wings.json) holds everything about the robot's Ptera
    Software Wings: its "drive_wings" list, one entry per drive in the robot's drive
    order, and optionally its "surfaces" on the base body (a tail's) with their
    "centerline_surfaces" (see cad_surface_wings). A drive wings entry's "shape" says
    where its Wings' shapes come from. With "cad", each wing's outline is sliced from
    its parts' meshes (RobotDrive.wing_part_bodies, its leading edge and membrane, which
    the robot's overlay names) in its root frame's axes (x aft, y outboard) with the
    wings level, at the entry's meshing block's stations, with the entry's "airfoil",
    and each wing is its own Wing (plain on the right, mirror only on the left about the
    centerline), so each side has its own CAD shape. Each such Wing starts at its
    membrane's inboard edge, which can be inboard of its pivot, but no nearer the
    robot's centerline than its centerline gap: the least distance between the
    centerline (the plane midway between the robot's outermost wing roots) and a Wing's
    inboard edge, the entry's "centerline_gap_m", or 5 mm by default
    (_CENTERLINE_GAP_M). So the left and right Wings are at least twice the gap apart
    when level, never overlap (the FAAV's two membranes overlap at the centerline by 3.8
    mm), and keep their opposite root vortices apart. A Wing that starts inboard of its
    pivot flaps about its hinge, not its root: its movement's rotation point
    (rotation_point_offsets) is back on the hinge's line. With "outline", the entry's
    "wing_file" (a path relative to the wings file, or its contents) gives the outline
    (outline_wing_cross_sections), for a robot whose CAD has no wing shape, and a drive
    with a mirrored wing gives one symmetric Wing and its reflection.

    The Airplane's CG is CgP1 (its geometry axes are the body axes turned 180 deg about
    y). Its Wings are each drive's, in the robot's drive order, then the surfaces, then
    extra_wings, all after the drives' on the base body. Each driven Wing's wing axes
    are turned by its drive's flap angle about the geometry axes' x axis, as a
    FlapDrivenAeroelasticWingMovement turns them.

    :param robot: The RobotDescription.
    :param wings_file: The wings file's contents, its path, or None for the robot's
        (RobotDescription.wings_path). The default is None.
    :param flap_angles_deg: Each drive's flap angle at the start, in degrees, or None
        for every drive's wings level (zero). The default is None.
    :param weight: The Airplane's weight, in Newtons (the robot's mass times the
        magnitude of g_E for the multibody problem). The default is 0.0.
    :param extra_wings: More Wings on the base body, after the surfaces. The default is
        an empty tuple.
    :param name: The Airplane's name. The default is "Robot".
    :return: The MultibodyAirplane.
    """
    if not isinstance(robot, robot_description_mod.RobotDescription):
        raise TypeError("robot must be a RobotDescription.")
    # The robot's own wings file unless one is given.
    if wings_file is None:
        wings_file = robot.wings_path
        if wings_file is None:
            raise ValueError(
                'The robot\'s overlay has no "wings_path", so give the wings file.'
            )
    contents, folder = _load_wings_file(wings_file)
    drives = robot.drives
    drive_wings = contents.get("drive_wings")
    if not isinstance(drive_wings, list) or len(drive_wings) != len(drives):
        raise ValueError(
            'The wings file\'s "drive_wings" must have one entry per drive '
            f"({len(drives)})."
        )
    for entry in drive_wings:
        if not isinstance(entry, dict) or entry.get("shape") not in ("cad", "outline"):
            raise ValueError(
                'Each "drive_wings" entry must be an object whose "shape" is "cad" or '
                '"outline".'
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
    level_wings: list[geometry.wing.Wing] = []
    rotation_point_offsets: list[np.ndarray] = []
    wing_bodies: list[str | None] = []
    drive_wing_indices: list[list[int]] = []
    for drive, drive_roots, entry, flap_angle in zip(
        drives, roots, drive_wings, flap_angles
    ):
        angles = (float(flap_angle), 0.0, 0.0)
        first_index = len(wing_bodies)
        if entry["shape"] == "cad":
            # The entry itself holds the airfoil and the meshing block.
            parameters = entry
            # Each wing sliced from its CAD parts, its own Wing, the right one first.
            meshing = _meshing(parameters, outline=False)
            airfoil_name = parameters.get("airfoil")
            if not isinstance(airfoil_name, str):
                raise ValueError('A "cad" drive wings entry needs an "airfoil".')
            for key in sorted(drive_roots, key=lambda key: -drive_roots[key][1]):
                part_bodies = drive.wing_part_bodies.get(key)
                if part_bodies is None:
                    raise ValueError(
                        f'The {key} of drive "{drive.name}" names no CAD parts, so its '
                        "shape cannot be sliced from the CAD. Give its drive wings entry the "
                        '"outline" shape.'
                    )
                # The wing's parts' triangles and its root frame (its origin on the
                # hinge at the shoulder, its x axis aft along the chord and its y axis
                # outboard), in world axes with the wings level.
                leading_edge_body, membrane_body = part_bodies
                leading_edge_triangles = _triangles(model, data, [leading_edge_body])
                membrane_triangles = _triangles(model, data, [membrane_body])
                site_id = model.site(drive.wing_root_sites[key]).id
                origin = data.site_xpos[site_id].copy()
                R_pas_root_to_world = data.site_xmat[site_id].reshape(3, 3)
                chord = R_pas_root_to_world[:, 0].copy()
                span = R_pas_root_to_world[:, 1].copy()
                # Where the Wing starts: at the membrane's inboard edge (which can be
                # inboard of the pivot, beside the body), but short of the robot's
                # centerline by the entry's "centerline_gap_m" (_CENTERLINE_GAP_M by
                # default), so the left and right Wings don't meet. The centerline's
                # station along the span: where the span's line from the pivot crosses
                # it, in geometry axes.
                R_pas_GP1_to_world = loads.R_pas_GP1_to_world(data)
                span_G = R_pas_GP1_to_world.T @ span
                chord_G = R_pas_GP1_to_world.T @ chord
                centerline_station = (center_y - drive_roots[key][1]) / span_G[1]
                gap = entry.get("centerline_gap_m", _CENTERLINE_GAP_M)
                if (
                    isinstance(gap, bool)
                    or not isinstance(gap, (int, float))
                    or gap <= 0
                ):
                    raise ValueError('"centerline_gap_m" must be a positive number.')
                start = max(
                    float(np.min((membrane_triangles - origin) @ span)),
                    float(centerline_station) + float(gap),
                )
                start = min(start, 0.0)
                # Follow the CAD outline from there out to the membrane's tip.
                sections, root_leading_edge = _cad_cross_sections(
                    lambda station: _wing_cut(
                        leading_edge_triangles,
                        membrane_triangles,
                        origin,
                        chord,
                        span,
                        station,
                    ),
                    float(np.max((membrane_triangles - origin) @ span)),
                    meshing,
                    airfoil_name,
                    f'The {key} of drive "{drive.name}"',
                    start=start,
                )
                # Plain on the right; on the left, a mirror only Wing given at its
                # root's reflection across the centerline. The Wing's leading edge root
                # with the wings level: the outline's start, along the span from the
                # pivot and along the chord; and its rotation point's offset from it,
                # back to the pivot (on the hinge, for any root frame, whether or not
                # its x axis is along the hinge), in geometry axes.
                root = drive_roots[key] + start * span_G + root_leading_edge * chord_G
                offset = -(start * span_G + root_leading_edge * chord_G)
                left = bool(drive_roots[key][1] < center_y)
                if left:
                    # The Wing is given as its reflection across the centerline.
                    root[1] = 2.0 * center_y - root[1]
                    offset[1] = -offset[1]
                # At the flap angle, turned about the rotation point (as a movement
                # turns it): the root moves by (I - R) times the offset.
                R_flap = _transformations.generate_rot_T(
                    np.array(angles), passive=False, intrinsic=True, order="xyz"
                )[:3, :3]
                flapped_root = root + (np.eye(3) - R_flap) @ offset
                # The Wing at the flap angle, and its level twin, which the movement
                # starts from.
                for wing_list, ler, wing_angles in (
                    (wings, flapped_root, angles),
                    (level_wings, root, (0.0, 0.0, 0.0)),
                ):
                    wing_list.append(
                        geometry.wing.Wing(
                            wing_cross_sections=[
                                section.__deepcopy__({}) for section in sections
                            ],
                            name=f"{drive.name} {'Left' if left else 'Right'} Wing",
                            Ler_Gs_Cgs=tuple(float(v) for v in ler),
                            angles_Gs_to_Wn_ixyz=wing_angles,
                            symmetric=False,
                            mirror_only=left,
                            symmetryNormal_G=(0.0, 1.0, 0.0) if left else None,
                            symmetryPoint_G_Cg=(
                                tuple(symmetryPoint_G_Cg) if left else None
                            ),
                            explode_into_strips=True,
                            num_chordwise_panels=meshing["num_chordwise_panels"],
                            chordwise_spacing=meshing["chordwise_spacing"],
                        )
                    )
                rotation_point_offsets.append(offset)
                wing_bodies.append(drive.wing_root_bodies[key])
            drive_wing_indices.append(list(range(first_index, len(wing_bodies))))
            continue
        # An outline: the wing file the entry names (relative to the wings file), or its
        # contents.
        wing_file = entry.get("wing_file")
        if isinstance(wing_file, str):
            wing_file = folder / wing_file
        if wing_file is None:
            raise ValueError('An "outline" drive wings entry needs a "wing_file".')
        parameters = _load_wing_parameters(wing_file)
        meshing = _meshing(parameters)
        # The outline's Wings flap about their leading edge roots, on the hinge, so
        # their rotation points are their roots. Each is built at the flap angle and
        # level (for the movement).
        if "mirrored_wing" in drive_roots:
            # One symmetric Wing on the right root, and its reflection (Ptera Software
            # adds it as the next Wing) on the left root.
            right_key, left_key = sorted(
                ("wing", "mirrored_wing"), key=lambda key: -drive_roots[key][1]
            )
            for wing_list, wing_angles in (
                (wings, angles),
                (level_wings, (0.0, 0.0, 0.0)),
            ):
                wing_list.append(
                    geometry.wing.Wing(
                        wing_cross_sections=outline_wing_cross_sections(
                            parameters, control_surface_symmetry_type="symmetric"
                        ),
                        name=f"{drive.name} Wing",
                        Ler_Gs_Cgs=tuple(float(v) for v in drive_roots[right_key]),
                        angles_Gs_to_Wn_ixyz=wing_angles,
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
            rotation_point_offsets += [np.zeros(3), np.zeros(3)]
        else:
            # One Wing: plain on the right, or on the left a mirror only Wing given at
            # its root's reflection across the centerline.
            root = drive_roots["wing"].copy()
            left = bool(root[1] < center_y)
            if left:
                root[1] = 2.0 * center_y - root[1]
            for wing_list, wing_angles in (
                (wings, angles),
                (level_wings, (0.0, 0.0, 0.0)),
            ):
                wing_list.append(
                    geometry.wing.Wing(
                        wing_cross_sections=outline_wing_cross_sections(parameters),
                        name=f"{drive.name} Wing",
                        Ler_Gs_Cgs=tuple(float(v) for v in root),
                        angles_Gs_to_Wn_ixyz=wing_angles,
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
            rotation_point_offsets.append(np.zeros(3))
        drive_wing_indices.append(list(range(first_index, len(wing_bodies))))

    # The surfaces and the extra Wings, after the drives'. Ptera Software adds a
    # symmetric Wing's reflection after it, so every Wing the Airplane has after the
    # drives' (each surface, extra Wing, and any reflection) is on the base body. The
    # level Airplane gets its own copies, since a Wing belongs to one Airplane.
    if "surfaces" in contents:
        wings += cad_surface_wings(robot, contents)
        level_wings += cad_surface_wings(robot, contents)
    wings += list(extra_wings)
    level_wings += [copy.deepcopy(wing) for wing in extra_wings]
    airplane = geometry.airplane.Airplane(
        wings=wings, name=name, Cg_GP1_CgP1=(0.0, 0.0, 0.0), weight=weight
    )
    level_airplane = geometry.airplane.Airplane(
        wings=level_wings, name=name, Cg_GP1_CgP1=(0.0, 0.0, 0.0), weight=weight
    )
    wing_bodies += [None] * (len(airplane.wings) - len(wing_bodies))
    rotation_point_offsets += [np.zeros(3)] * (
        len(airplane.wings) - len(rotation_point_offsets)
    )
    return MultibodyAirplane(
        airplane,
        wing_bodies,
        drive_wing_indices,
        symmetryPoint_G_Cg,
        level_airplane=level_airplane,
        rotation_point_offsets=rotation_point_offsets,
    )
