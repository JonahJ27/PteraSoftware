"""Contains the UnsteadyRingVortexLatticeMethodSolver class."""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Sequence
from typing import NamedTuple, cast

import numpy as np
import scipy.linalg
from tqdm import tqdm

from . import (
    _aerodynamics_functions,
    _core,
    _functions,
    _gpu,
    _gpu_kernels,
    _loads_arrays,
    _logging,
    _mesh_arrays,
    _panel,
    _parameter_validation,
    _step_geometry,
    _step_parameters,
    _transformations,
    _wake_arrays,
    geometry,
    operating_point,
    problems,
    run_checks,
)

# The StepLoads field each Airplane load attribute is kept in, for the array path's
# averaged loads (the attributes apply_step_loads_to_objects writes).
_STEP_LOADS_AIRPLANE_FIELDS: dict[str, str] = {
    "forces_W": "stackAirplaneForces_W",
    "forces_G": "stackAirplaneForces_G",
    "moments_W_CgP1": "stackAirplaneMoments_W_CgP1",
    "moments_G_Cg": "stackAirplaneMoments_G_Cg",
    "moments_W_Cg": "stackAirplaneMoments_W_Cg",
    "forceCoefficients_W": "stackAirplaneForceCoefficients_W",
    "forceCoefficients_G": "stackAirplaneForceCoefficients_G",
    "momentCoefficients_W_CgP1": "stackAirplaneMomentCoefficients_W_CgP1",
    "momentCoefficients_G_Cg": "stackAirplaneMomentCoefficients_G_Cg",
    "momentCoefficients_W_Cg": "stackAirplaneMomentCoefficients_W_Cg",
}

_logger = _logging.get_logger("unsteady_ring_vortex_lattice_method")

# The free flight solvers' LU reuse (see _calculate_vortex_strengths) refines a solve
# from an earlier factorization at the same time step until a correction is at most this
# fraction of the solution's largest magnitude, which leaves it within a few units in
# the last place of a fresh solve (measured on the FAAV example's systems: a median of 5
# passes, a worst difference of 3e-15 relative).
_LU_REFINEMENT_TOLERANCE = 1e-13

# The most refinement passes before the solve factors its matrix afresh instead (none of
# the FAAV example's solves needed more than 7).
_LU_REFINEMENT_MAX_PASSES = 8


def _condition_number_estimate(
    lu_and_pivots: tuple[np.ndarray, np.ndarray], matrix: np.ndarray
) -> float:
    """Returns an estimate of a matrix's condition number in the 1-norm, from its LU
    factorization.

    It exists so the free flight solvers can tell when their bound system becomes nearly
    singular (see run_checks.RunChecks) for little cost: LAPACK's dgecon estimates it
    from the factors in O(N^2), against the factorization's O(N^3).

    :param lu_and_pivots: The (lu, piv) tuple of the matrix's factorization.
    :param matrix: The (N,N) ndarray of floats the factorization is of.
    :return: The estimated condition number, or infinity for a singular matrix.
    """
    norm = float(np.linalg.norm(matrix, 1))
    reciprocal, _ = scipy.linalg.lapack.dgecon(lu_and_pivots[0], norm, norm="1")
    if reciprocal <= 0.0 or not np.isfinite(reciprocal):
        return float("inf")
    return float(1.0 / reciprocal)


def _lu_factor_quietly(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the LU factorization of a square matrix, without the warning
    scipy.linalg.lu_factor gives for a singular one.

    It exists for the free flight solvers' LU reuse, which handles a singular matrix
    itself: an exactly zero pivot makes the solution infinite or nan, and a solution
    that isn't finite goes to np.linalg.solve (see _calculate_vortex_strengths), which
    then raises, or returns, exactly what it always did. Like np.linalg.solve, it
    doesn't check that the matrix is finite.

    :param matrix: A (N,N) ndarray of floats.
    :return: The (lu, piv) tuple scipy.linalg.lu_factor returns.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
        lu_and_pivots: tuple[np.ndarray, np.ndarray] = scipy.linalg.lu_factor(
            matrix, check_finite=False
        )
    return lu_and_pivots


def _refine_with_lu(
    lu_and_pivots: tuple[np.ndarray, np.ndarray],
    matrix: np.ndarray,
    right_hand_side: np.ndarray,
) -> np.ndarray | None:
    """Solves a linear system with another, nearby matrix's LU factorization and
    iterative refinement, or returns None if the refinement doesn't converge.

    It exists for the free flight solvers' LU reuse: within a time step, the coupling
    trials' matrices differ only in a few columns (the trailing edge bound ring
    vortices'), so refining from the first trial's factors (one residual, a matrix times
    a vector, and one triangular solve per pass) is much cheaper than factoring each
    matrix afresh.

    :param lu_and_pivots: The (lu, piv) tuple of the nearby matrix's factorization.
    :param matrix: The (N,N) ndarray of floats of this system.
    :param right_hand_side: The (N,) ndarray of floats of this system.
    :return: The (N,) ndarray of floats solution, or None if it didn't converge within
        _LU_REFINEMENT_MAX_PASSES passes or isn't finite.
    """
    solution = scipy.linalg.lu_solve(lu_and_pivots, right_hand_side, check_finite=False)
    for _ in range(_LU_REFINEMENT_MAX_PASSES):
        correction = scipy.linalg.lu_solve(
            lu_and_pivots, right_hand_side - matrix @ solution, check_finite=False
        )
        solution = solution + correction
        if not np.all(np.isfinite(solution)):
            return None
        if np.max(np.abs(correction)) <= _LU_REFINEMENT_TOLERANCE * np.max(
            np.abs(solution)
        ):
            return solution
    return None


class _WingWingInfluenceCache(NamedTuple):
    """The inputs and result of the last Wing Wing influence calculation without an
    image surface, kept so that the next one only recomputes the columns that changed.

    It exists because the coupling trials within a free flight time step all calculate
    the Wing Wing influences with the same collocation points, unit normals, strengths,
    and nu, and with the same bound ring vortices except those whose back corners follow
    the trial's freestream (the trailing edge rings). Each column of the influences
    comes from one bound ring vortex alone, so recomputing only the changed columns
    gives bit for bit the full calculation's result.
    """

    # The bytes of the collocation points, the unit normals, the strengths, and nu.
    key: tuple[bytes, ...]
    # Copies of the bound ring vortices' back right, front right, front left, and back
    # left corners, each a (N,3) ndarray of floats, in the kernel's argument order.
    corners: tuple[np.ndarray, ...]
    # A copy of the bound ring vortices' initial core radii.
    r_c0s: np.ndarray
    # The (N,N) read only ndarray of floats of Wing Wing influence coefficients.
    influences: np.ndarray
    # A copy of the calculation's (3,) ndarray of ints of singularity counts.
    singularity_counts: np.ndarray


# TODO: Add unit tests for trapezoid-rule-based averages for the mean and RMS loads and
#  load coefficients.
# TEST: Assess how comprehensive this function's integration tests are and update or
#  extend them if needed.
class UnsteadyRingVortexLatticeMethodSolver:
    """A class used to solve UnsteadyProblems with the unsteady ring vortex lattice
    method."""

    __slots__ = (
        "unsteady_problem",
        "_max_wake_rows",
        "num_steps",
        "delta_time",
        "first_results_step",
        "_first_averaging_step",
        "_current_step",
        "_prescribed_wake",
        "_force_method",
        "_use_arrays",
        "_mesh_plans",
        "_wing_mesh_cache",
        "_last_step_geometry_build",
        "_wing_wing_influence_cache",
        "_lu_factors",
        "_run_check_monitor",
        "_step_condition_numbers",
        "_largest_accepted_strength",
        "_first_growth_step",
        "_mixed_precision_kernels",
        "_layout_plan",
        "_step_geometries",
        "_current_step_loads",
        "_wake_grids",
        "_first_airplanes",
        "_step_loads_history",
        "current_airplanes",
        "current_operating_point",
        "num_airplanes",
        "num_panels",
        "_currentVInf_GP1__E",
        "_currentStackFreestreamWingInfluences__E",
        "_currentGridWingWingInfluences__E",
        "_currentStackWakeWingInfluences__E",
        "_current_bound_vortex_strengths",
        "_last_bound_vortex_strengths",
        "panels",
        "stackUnitNormals_GP1",
        "panel_areas",
        "stackCpp_GP1_CgP1",
        "_stackLastCpp_GP1_CgP1",
        "stackBrbrvp_GP1_CgP1",
        "stackFrbrvp_GP1_CgP1",
        "stackFlbrvp_GP1_CgP1",
        "stackBlbrvp_GP1_CgP1",
        "_lastStackBrbrvp_GP1_CgP1",
        "_lastStackFrbrvp_GP1_CgP1",
        "_lastStackFlbrvp_GP1_CgP1",
        "_lastStackBlbrvp_GP1_CgP1",
        "_listStackBrbrvp_GP1_CgP1",
        "_listStackFrbrvp_GP1_CgP1",
        "_listStackFlbrvp_GP1_CgP1",
        "_listStackBlbrvp_GP1_CgP1",
        "_per_wing_panel_offsets",
        "_per_wing_num_chordwise_panels",
        "_per_wing_num_spanwise_panels",
        "_per_wing_spanwise_cumsum",
        "stackCblvpr_GP1_CgP1",
        "stackCblvpf_GP1_CgP1",
        "stackCblvpl_GP1_CgP1",
        "stackCblvpb_GP1_CgP1",
        "_lastStackCblvpr_GP1_CgP1",
        "_lastStackCblvpf_GP1_CgP1",
        "_lastStackCblvpl_GP1_CgP1",
        "_lastStackCblvpb_GP1_CgP1",
        "stackRbrv_GP1",
        "stackFbrv_GP1",
        "stackLbrv_GP1",
        "stackBbrv_GP1",
        "_panel_chord_lengths",
        "_panel_span_lengths",
        "_stackChordwiseTangents_GP1",
        "_stackSpanwiseTangents_GP1",
        "panel_is_trailing_edge",
        "panel_is_leading_edge",
        "panel_is_left_edge",
        "panel_is_right_edge",
        "_current_wake_vortex_strengths",
        "_current_wake_vortex_ages",
        "_currentStackBrwrvp_GP1_CgP1",
        "_currentStackFrwrvp_GP1_CgP1",
        "_currentStackFlwrvp_GP1_CgP1",
        "_currentStackBlwrvp_GP1_CgP1",
        "list_num_wake_vortices",
        "_list_wake_vortex_strengths",
        "_list_wake_r_c0s",
        "listStackBrwrvp_GP1_CgP1",
        "listStackFrwrvp_GP1_CgP1",
        "listStackFlwrvp_GP1_CgP1",
        "listStackBlwrvp_GP1_CgP1",
        "_current_bound_r_c0s",
        "_current_wake_r_c0s",
        "stackSeedPoints_GP1_CgP1",
        "gridStreamlinePoints_GP1_CgP1",
        "_ran",
    )

    # This attribute indicates whether _calculate_vortex_strengths reuses one LU
    # factorization across the solves of a time step. Only the free flight solvers solve
    # a time step several times (once per coupling trial), so only they set it. Every
    # other solver solves each time step once, with np.linalg.solve, as before.
    _reuses_lu_within_step = False

    # This attribute indicates whether the solver models body angular rates (a non-zero
    # omegas_BP1__E on an OperatingPoint). The base solver and its coupled and
    # aeroelastic subclasses do not, so they reject any non-zero body rate at
    # construction. The free-flight solver, which contributes the omega cross r velocity
    # at every evaluation point, overrides this to True.
    _models_body_rates = False

    def __init__(self, unsteady_problem: _core.CoreUnsteadyProblem) -> None:
        """The initialization method.

        :param unsteady_problem: The UnsteadyProblem to be solved. The derived solvers
            pass their own problem types through this parameter.
        :return: None
        """
        # Guard direct instantiation of the base solver against coupled problems while
        # allowing subclasses to pass their own CoreUnsteadyProblem variants via
        # super().
        if type(self) is UnsteadyRingVortexLatticeMethodSolver and not isinstance(
            unsteady_problem, problems.UnsteadyProblem
        ):
            raise TypeError("unsteady_problem must be an UnsteadyProblem.")
        if not self._models_body_rates:
            for step, steady_problem in enumerate(unsteady_problem.steady_problems):
                if np.any(steady_problem.operating_point.omegas_BP1__E != 0.0):
                    raise ValueError(
                        f"operating_point.omegas_BP1__E must be all zeros for solvers "
                        f"that do not model body rates (step {step})."
                    )
        self.unsteady_problem = unsteady_problem

        self._max_wake_rows = self.unsteady_problem.max_wake_rows
        self.num_steps = self.unsteady_problem.num_steps
        self.delta_time = self.unsteady_problem.delta_time
        self.first_results_step = self.unsteady_problem.first_results_step
        self._first_averaging_step = self.unsteady_problem.first_averaging_step
        self._current_step: int = 0

        # These backing slots hold the configuration of the most recent run. They are
        # None until the first call to run assigns them validated values.
        self._prescribed_wake: bool | None = None
        self._force_method: str | None = None
        self._use_arrays: bool | None = None

        # The array path's per run plans: each Wing's MeshPlan and the global
        # LayoutPlan. They are built at the start of a run with use_arrays=True, and
        # cleared when the run ends, since they are rebuilt from the problem whenever
        # they are needed.
        self._mesh_plans: tuple[_mesh_arrays.MeshPlan, ...] | None = None
        self._layout_plan: _step_geometry.LayoutPlan | None = None

        # Changed for speed: the array path's mesh cache, which holds each Wing's last
        # step parameters' key (_step_parameters.wing_step_parameters_key) and WingMesh,
        # in global Wing order, so that a Wing meshed again with bit for bit the same
        # parameters reuses its WingMesh (see _wing_meshes_from_parameters). Like the
        # plans, it is run scoped: a list with one None per Wing at the start of a run
        # with use_arrays=True, and None otherwise.
        self._wing_mesh_cache: (
            list[
                tuple[
                    tuple[tuple[tuple[int, ...], str, bytes], ...],
                    _mesh_arrays.WingMesh,
                ]
                | None
            ]
            | None
        ) = None

        # Changed for speed: the array path's last full geometry build, so that a
        # coupling trial building the same time step's geometry from the same WingMeshes
        # and CGs only finds its freestream dependent corners again (see
        # _build_step_geometry_at). It holds the time step, the WingMeshes, the CGs'
        # bytes, the previous time step's StepGeometry, and the StepGeometry built. Run
        # scoped: None at the start and end of a run.
        self._last_step_geometry_build: (
            tuple[
                int,
                tuple[_mesh_arrays.WingMesh, ...],
                bytes,
                _step_geometry.StepGeometry | None,
                _step_geometry.StepGeometry,
            ]
            | None
        ) = None

        # Changed for speed: the last Wing Wing influence calculation's inputs and
        # result, so that a calculation with the same collocation points, unit normals,
        # strengths, and nu (which a time step's coupling trials share) only recomputes
        # the columns of the bound ring vortices whose corners or core radii changed
        # (see _calculate_wing_wing_influences). Run scoped: None at the start and end
        # of a run, on both paths.
        self._wing_wing_influence_cache: _WingWingInfluenceCache | None = None

        # Changed for speed: the free flight solvers' LU reuse, the time step and the
        # (lu, piv) factorization of the last fresh solve, so that later solves at the
        # same time step refine from it (see _calculate_vortex_strengths). Run scoped:
        # None at the start and end of a run.
        self._lu_factors: tuple[int, tuple[np.ndarray, np.ndarray]] | None = None

        # The run's operating range checks (see run_checks.RunChecks), only for a
        # problem that has them (the free flight problems): the monitor, each time
        # step's largest estimated condition number over its solves, and the largest
        # bound ring vortex strength of every finished time step.
        self._run_check_monitor: run_checks._RunCheckMonitor | None = None
        self._step_condition_numbers: dict[int, float] = {}
        self._largest_accepted_strength = 0.0
        self._first_growth_step = 0

        # Changed for speed: whether this run computes the collapsed ring vortex
        # velocities with the GPU's mixed precision kernel instead of the CPU's float64
        # one (a free flight problem's Approximations.kernel_precision, see
        # _collapsed_velocities_from_ring_vortices). Run scoped: False at the start and
        # end of a run, so calls after a run use the CPU kernel.
        self._mixed_precision_kernels = False

        # The array path's step geometries, keyed by time step. Only the most recent
        # three are kept (the previous, current, and next time steps'), since a time
        # step's collapse reads its own and the previous one's, and its wake shedding
        # reads the next one's ring vortex corners. Like the plans, they are run scoped:
        # an empty dict during a run with use_arrays=True, and None otherwise.
        self._step_geometries: dict[int, _step_geometry.StepGeometry] | None = None

        # The array path's loads at the current aerodynamic evaluation, from
        # _loads_arrays.step_loads. Like the plans, they are run scoped: None outside a
        # run with use_arrays=True, and before the first loads of one.
        self._current_step_loads: _loads_arrays.StepLoads | None = None

        # The array path's wake point grids, keyed by time step, each a list with one (R
        # + 1, N + 1, 3) grid per Wing in global Wing order. On the object path they are
        # stored on each time step's Wings instead. Only the current and next time
        # steps' are kept, since a time step's wake update reads its own grids and
        # writes the next one's. Like the plans, they are run scoped: an empty dict
        # during a run with use_arrays=True, and None otherwise.
        self._wake_grids: dict[int, list[np.ndarray]] | None = None

        # The first time step's Airplanes, from which the array path reads what is fixed
        # for the run (each Airplane's Wings and reference dimensions), so it never
        # reads a later time step's Airplanes during the run. Like the plans, it is run
        # scoped: set during a run with use_arrays=True, and None otherwise.
        self._first_airplanes: tuple[geometry.airplane.Airplane, ...] | None = None

        # The array path's official loads at every time step, keyed by time step (None
        # at a time step that finds no loads), which it writes onto the objects when the
        # run ends instead of at every time step. Like the plans, they are run scoped:
        # an empty dict during a run with use_arrays=True, and None otherwise.
        self._step_loads_history: dict[int, _loads_arrays.StepLoads | None] | None = (
            None
        )

        first_steady_problem: problems.SteadyProblem = self._get_steady_problem_at(0)

        self.current_airplanes: tuple[geometry.airplane.Airplane, ...] = ()
        self.current_operating_point: operating_point.OperatingPoint = (
            first_steady_problem.operating_point
        )
        self.num_airplanes: int = len(first_steady_problem.airplanes)

        num_panels = 0
        for airplane in first_steady_problem.airplanes:
            num_panels += airplane.num_panels
        self.num_panels: int = num_panels

        # Initialize attributes to hold aerodynamic data that pertain to the simulation.
        self._currentVInf_GP1__E: np.ndarray = (
            first_steady_problem.operating_point.vInf_GP1__E
        )
        self._currentStackFreestreamWingInfluences__E: np.ndarray = np.empty(
            0, dtype=float
        )
        self._currentGridWingWingInfluences__E: np.ndarray = np.empty(0, dtype=float)
        self._currentStackWakeWingInfluences__E: np.ndarray = np.empty(0, dtype=float)
        # Initialized to ones so that initialize_step_geometry (which can run before any
        # strength solve) finds a sensible placeholder when shedding the next step's
        # wake. run() overwrites this each step before solving.
        self._current_bound_vortex_strengths: np.ndarray = np.ones(
            self.num_panels, dtype=float
        )
        # _last_bound_vortex_strengths starts as zeros so step 0 sees no previous step
        # contribution. At each step's _calculate_vortex_strengths the just solved
        # current strengths are captured here for use by the next step.
        self._last_bound_vortex_strengths: np.ndarray = np.zeros(
            self.num_panels, dtype=float
        )

        # Initialize attributes to hold geometric data that pertain to this
        # UnsteadyProblem.
        self.panels: np.ndarray = np.empty(0, dtype=object)
        self.stackUnitNormals_GP1: np.ndarray = np.empty(0, dtype=float)
        self.panel_areas: np.ndarray = np.empty(0, dtype=float)

        # The current and last time step's collocation panel points (in the first
        # Airplane's geometry axes, relative to the first Airplane's CG).
        self.stackCpp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._stackLastCpp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)

        # The current and last time step's back right, front right, front left, and back
        # left bound ring vortex points (in the first Airplane's geometry axes, relative
        # to the first Airplane's CG).
        self.stackBrbrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self.stackFrbrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self.stackFlbrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self.stackBlbrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._lastStackBrbrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._lastStackFrbrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._lastStackFlbrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._lastStackBlbrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)

        # Per step bound ring vortex corner stacks. Filled by
        # _initialize_panel_vortices_at and read by _collapse_geometry,
        # _populate_next_airplanes_wake_vortex_points, and the last step block of the
        # next step's _collapse_geometry. Pre-allocated in run().
        self._listStackBrbrvp_GP1_CgP1: list[np.ndarray] = []
        self._listStackFrbrvp_GP1_CgP1: list[np.ndarray] = []
        self._listStackFlbrvp_GP1_CgP1: list[np.ndarray] = []
        self._listStackBlbrvp_GP1_CgP1: list[np.ndarray] = []

        # These are the per (Airplane, Wing) flat Panel offsets and shapes. They are
        # built immediately below so the bound vortex pipeline and the wake convection
        # loop can index into the per step list arrays without re-deriving offsets.
        self._per_wing_panel_offsets: list[list[int]] = []
        self._per_wing_num_chordwise_panels: list[list[int]] = []
        self._per_wing_num_spanwise_panels: list[list[int]] = []
        self._per_wing_spanwise_cumsum: list[list[int]] = []
        running_offset = 0
        cumulative_spanwise = 0
        for airplane in first_steady_problem.airplanes:
            airplane_offsets: list[int] = []
            airplane_chordwise: list[int] = []
            airplane_spanwise: list[int] = []
            airplane_cumsum: list[int] = []
            for wing in airplane.wings:
                _wing_num_spanwise_panels = wing.num_spanwise_panels
                assert _wing_num_spanwise_panels is not None

                airplane_offsets.append(running_offset)
                airplane_chordwise.append(wing.num_chordwise_panels)
                airplane_spanwise.append(_wing_num_spanwise_panels)
                airplane_cumsum.append(cumulative_spanwise)
                running_offset += wing.num_chordwise_panels * _wing_num_spanwise_panels
                cumulative_spanwise += _wing_num_spanwise_panels
            self._per_wing_panel_offsets.append(airplane_offsets)
            self._per_wing_num_chordwise_panels.append(airplane_chordwise)
            self._per_wing_num_spanwise_panels.append(airplane_spanwise)
            self._per_wing_spanwise_cumsum.append(airplane_cumsum)
        total_spanwise_panels = cumulative_spanwise

        # Pre-allocate the per step bound ring vortex corner stacks. These are filled by
        # _initialize_panel_vortices_at(step) and read by the bound vortex pipeline
        # thereafter.
        self._listStackBrbrvp_GP1_CgP1 = [
            np.zeros((self.num_panels, 3), dtype=float) for _ in range(self.num_steps)
        ]
        self._listStackFrbrvp_GP1_CgP1 = [
            np.zeros((self.num_panels, 3), dtype=float) for _ in range(self.num_steps)
        ]
        self._listStackFlbrvp_GP1_CgP1 = [
            np.zeros((self.num_panels, 3), dtype=float) for _ in range(self.num_steps)
        ]
        self._listStackBlbrvp_GP1_CgP1 = [
            np.zeros((self.num_panels, 3), dtype=float) for _ in range(self.num_steps)
        ]

        # Pre-allocate the per step wake stacks. The number of wake ring vortices at
        # step S is min(S, max_wake_rows) (or S if no truncation) times the total
        # spanwise panel count summed over all Wings.
        wake_sizes_per_step = []
        for step in range(self.num_steps):
            num_chordwise_wake_rows = step
            if self._max_wake_rows is not None:
                num_chordwise_wake_rows = min(step, self._max_wake_rows)
            wake_sizes_per_step.append(num_chordwise_wake_rows * total_spanwise_panels)

        self.list_num_wake_vortices: list[int] = list(wake_sizes_per_step)
        self._list_wake_vortex_strengths: list[np.ndarray] = [
            np.zeros(n, dtype=float) for n in wake_sizes_per_step
        ]
        # Each wake ring vortex keeps the initial core radius it was shed with, so these
        # are carried forward with the strengths rather than rebuilt from the current
        # step's Wings.
        self._list_wake_r_c0s: list[np.ndarray] = [
            np.zeros(n, dtype=float) for n in wake_sizes_per_step
        ]
        self.listStackBrwrvp_GP1_CgP1: list[np.ndarray] = [
            np.zeros((n, 3), dtype=float) for n in wake_sizes_per_step
        ]
        self.listStackFrwrvp_GP1_CgP1: list[np.ndarray] = [
            np.zeros((n, 3), dtype=float) for n in wake_sizes_per_step
        ]
        self.listStackFlwrvp_GP1_CgP1: list[np.ndarray] = [
            np.zeros((n, 3), dtype=float) for n in wake_sizes_per_step
        ]
        self.listStackBlwrvp_GP1_CgP1: list[np.ndarray] = [
            np.zeros((n, 3), dtype=float) for n in wake_sizes_per_step
        ]

        # The current and last time step's center bound line vortex points for the
        # right, front, left, and back legs (in the first Airplane's geometry axes,
        # relative to the first Airplane's CG).
        self.stackCblvpr_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self.stackCblvpf_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self.stackCblvpl_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self.stackCblvpb_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._lastStackCblvpr_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._lastStackCblvpf_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._lastStackCblvpl_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._lastStackCblvpb_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)

        # Right, front, left, and back bound ring vortex vectors (in the first
        # Airplane's geometry axes).
        self.stackRbrv_GP1: np.ndarray = np.empty(0, dtype=float)
        self.stackFbrv_GP1: np.ndarray = np.empty(0, dtype=float)
        self.stackLbrv_GP1: np.ndarray = np.empty(0, dtype=float)
        self.stackBbrv_GP1: np.ndarray = np.empty(0, dtype=float)

        # Initialize Katz-method-specific arrays for the pressure calculation.
        self._panel_chord_lengths: np.ndarray = np.empty(0, dtype=float)
        self._panel_span_lengths: np.ndarray = np.empty(0, dtype=float)
        self._stackChordwiseTangents_GP1: np.ndarray = np.empty(0, dtype=float)
        self._stackSpanwiseTangents_GP1: np.ndarray = np.empty(0, dtype=float)

        # Initialize variables to hold aerodynamic data about each Panel's location on
        # its Wing.
        self.panel_is_trailing_edge: np.ndarray = np.empty(0, dtype=bool)
        self.panel_is_leading_edge: np.ndarray = np.empty(0, dtype=bool)
        self.panel_is_left_edge: np.ndarray = np.empty(0, dtype=bool)
        self.panel_is_right_edge: np.ndarray = np.empty(0, dtype=bool)

        # Initialize variables to hold aerodynamic data that pertains to the wake at the
        # current time step.
        self._current_wake_vortex_strengths: np.ndarray = np.empty(0, dtype=float)
        self._current_wake_vortex_ages: np.ndarray = np.empty(0, dtype=float)

        # The current time step's back right, front right, front left, and back left
        # wake ring vortex points (in the first Airplane's geometry axes, relative to
        # the first Airplane's CG).
        self._currentStackBrwrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._currentStackFrwrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._currentStackFlwrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self._currentStackBlwrvp_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)

        # The list attributes above (list_num_wake_vortices,
        # _list_wake_vortex_strengths, _list_wake_r_c0s,
        # listStack{Br,Fr,Fl,Bl}wrvp_GP1_CgP1) were pre-allocated above this block.

        self._current_bound_r_c0s: np.ndarray = np.empty((0, 4), dtype=float)
        self._current_wake_r_c0s: np.ndarray = np.empty((0, 4), dtype=float)

        self.stackSeedPoints_GP1_CgP1: np.ndarray = np.empty(0, dtype=float)
        self.gridStreamlinePoints_GP1_CgP1: np.ndarray = np.empty((0, 3), dtype=float)

        self._ran: bool = False

    @property
    def steady_problems(self) -> tuple[problems.SteadyProblem, ...]:
        """The SteadyProblems for this solver's UnsteadyProblem.

        This read-only view always reflects the live state of the underlying
        UnsteadyProblem. For a standard UnsteadyProblem the tuple is fixed over the
        solver's lifetime; for a coupled problem it grows as each step is initialized
        during the run, so successive reads can return different-length tuples.

        :return: A tuple of the SteadyProblems, one per initialized time step.
        """
        return self.unsteady_problem.steady_problems

    @property
    def prescribed_wake(self) -> bool:
        """The wake model selection from the most recent call to run.

        Reading this property before run has been called raises a RuntimeError.

        :return: True if the most recent run used a prescribed wake model and False if
            it used a free wake.
        """
        if self._prescribed_wake is None:
            raise RuntimeError(
                "prescribed_wake is unset because run has not been called."
            )
        return self._prescribed_wake

    @property
    def force_method(self) -> str:
        """The force calculation method selection from the most recent call to run.

        Reading this property before run has been called raises a RuntimeError.

        :return: Either "joukowski" or "katz".
        """
        if self._force_method is None:
            raise RuntimeError("force_method is unset because run has not been called.")
        return self._force_method

    @property
    def use_arrays(self) -> bool:
        """Whether the most recent call to run used the array path.

        It exists so the code that reads the solver during and after a run (the coupled
        problems, and the tests) can tell which path filled its attributes.

        Reading this property before run has been called raises a RuntimeError.

        :return: True if the most recent run used the array path and False if it used
            the geometry objects.
        """
        if self._use_arrays is None:
            raise RuntimeError("use_arrays is unset because run has not been called.")
        return self._use_arrays

    @property
    def ran(self) -> bool:
        """Whether the solver has been run.

        :return: True if a call to run has completed on this solver and False otherwise.
        """
        return self._ran

    def run(
        self,
        prescribed_wake: bool | np.bool = True,
        calculate_streamlines: bool | np.bool = True,
        show_progress: bool | np.bool = True,
        force_method: str = "joukowski",
        use_arrays: bool | np.bool = False,
    ) -> None:
        """Runs the solver on the UnsteadyProblem.

        :param prescribed_wake: Set this to True to solve using a prescribed wake model.
            Set to False to use a free-wake, which may be more accurate but will make
            the fun method significantly slower. Can be a bool or a numpy bool and will
            be converted internally to a bool. The default is True.
        :param calculate_streamlines: Determines whether to calculate the streamlines
            emanating from the back of the wing after running the solver. Can be a bool
            or a numpy bool and will be converted internally to a bool. The default is
            True.
        :param show_progress: Set this to True to show the TQDM progress bar. For
            showing the progress bar and displaying log statements, set up logging using
            the setup_logging function. It can be a bool or a numpy bool and will be
            converted internally to a bool. The default is True.
        :param force_method: The method to use for calculating aerodynamic forces. Valid
            options are "joukowski" which uses the Kutta Joukowski theorem on each
            RingVortex leg, and "katz" which uses the pressure integration method
            adapted from "Low Speed Aerodynamics" by Katz and Plotkin (Section 13.12,
            Eq. 13.150 and 13.151). The default is "joukowski".
        :param use_arrays: Set this to True to run each time step's geometry, loads, and
            wake on arrays rather than on Airplane, Wing, and Panel objects, which is
            faster and gives the same results to round off. It builds no objects during
            the run. The objects a user reads afterwards are all still available: a
            plain problem's are written when the run ends, and a coupled problem builds
            each time step's the first time it is read. It supports every feature the
            object path does, including ground effect and multiple Airplanes. It can be
            a bool or a numpy bool and will be converted internally to a bool. The
            default is False.
        :return: None
        """
        self._prescribed_wake = _parameter_validation.boolLike_return_bool(
            prescribed_wake, "prescribed_wake"
        )
        calculate_streamlines = _parameter_validation.boolLike_return_bool(
            calculate_streamlines, "calculate_streamlines"
        )
        show_progress = _parameter_validation.boolLike_return_bool(
            show_progress, "show_progress"
        )
        force_method = _parameter_validation.str_return_str(
            force_method, "force_method"
        )
        if force_method not in ("joukowski", "katz"):
            raise ValueError(
                f'force_method must be "joukowski" or "katz", got "{force_method}".'
            )
        self._force_method = force_method
        self._use_arrays = _parameter_validation.boolLike_return_bool(
            use_arrays, "use_arrays"
        )

        run_start_time = time.time()

        # The Wing Wing influence cache is run scoped on both paths, and the last
        # geometry build on the array path, so start each run without them.
        self._wing_wing_influence_cache = None
        self._last_step_geometry_build = None
        self._lu_factors = None

        # Set up the operating range checks, if the problem has them (the free flight
        # problems): each time step's values go to the problem's run_check histories.
        checks = getattr(self.unsteady_problem, "run_checks", None)
        self._run_check_monitor = None
        if checks is not None:
            self._run_check_monitor = run_checks._RunCheckMonitor(
                checks,
                {
                    name: getattr(self.unsteady_problem, name)
                    for name in (
                        "run_check_angles_of_attack_deg",
                        "run_check_largest_strengths",
                        "run_check_strength_growths",
                        "run_check_condition_numbers",
                    )
                },
            )
        self._step_condition_numbers = {}
        self._largest_accepted_strength = 0.0
        # The strength growth is checked from the first free flight time step: the held
        # phase's strengths set its scale (at the first time steps they can be tiny, for
        # a wing starting level at no angle of attack, so a growth from them means
        # nothing), and the breakdowns it is for happen in free flight.
        self._first_growth_step = int(
            getattr(self.unsteady_problem.movement, "prescribed_num_steps", 0)
        )

        # Choose the ring vortex kernels for this run. Only the free flight problems
        # have Approximations, so every other problem uses the CPU kernels. Asking for
        # the GPU's libraries here, rather than at the first kernel call, makes a
        # missing library or GPU fail at once with a clear error.
        if isinstance(
            self.unsteady_problem,
            (
                problems.FreeFlightUnsteadyProblem,
                problems.FreeFlightAeroelasticUnsteadyProblem,
            ),
        ):
            self._mixed_precision_kernels = (
                self.unsteady_problem.approximations.kernel_precision == "mixed"
            )
        else:
            self._mixed_precision_kernels = False
        if self._mixed_precision_kernels:
            _gpu.require()

        # Set up the array path: reject what it doesn't support yet, then build its per
        # run plans.
        if self._use_arrays:
            self._check_array_path_support()
            first_airplanes = self._get_steady_problem_at(0).airplanes
            self._mesh_plans = tuple(
                _mesh_arrays.build_mesh_plan(wing)
                for airplane in first_airplanes
                for wing in airplane.wings
            )
            self._wing_mesh_cache = [None] * len(self._mesh_plans)
            self._layout_plan = _step_geometry.build_layout_plan(first_airplanes)
            self._step_geometries = {}
            self._wake_grids = {}
            self._first_airplanes = first_airplanes
            self._step_loads_history = {}
            _logger.info(_logging.indent() + "Running with the array path")

        # Report the thread dispatch settings this run's kernel launches will operate
        # under, and warn if Numba's threading layer will make them slow.
        _aerodynamics_functions.report_thread_settings()

        # The per step list arrays for both bound and wake state were pre-allocated in
        # __init__. Recompute the total Panel count (used by the progress bar weighting)
        # here.
        num_wing_panels = self.num_panels

        # The following loop attempts to predict how much time each time step will take,
        # relative to the other time steps. This data will be used to generate estimates
        # of how much longer a simulation will take, and create a smoothly advancing
        # progress bar.

        # Initialize list that will hold the approximate, relative times. This has one
        # more element than the number of time steps, because I will also use the
        # progress bar during the simulation initialization.
        approx_times = np.zeros(self.num_steps + 1, dtype=float)
        for step in range(1, self.num_steps):
            # Calculate the total number of ring vortices analyzed during this step.
            num_wake_ring_vortices = self.list_num_wake_vortices[step]
            num_ring_vortices = num_wing_panels + num_wake_ring_vortices

            # The following constant multipliers were determined empirically. Thus far,
            # they seem to provide for adequately smooth progress bar updating.
            if step == 1:
                approx_times[step] = num_ring_vortices * 70
            elif step == 2:
                approx_times[step] = num_ring_vortices * 30
            else:
                approx_times[step] = num_ring_vortices * 3

        approx_partial_time = np.sum(approx_times)
        approx_times[0] = round(approx_partial_time / 100)
        approx_total_time = np.sum(approx_times)

        # Run the solve loop with the BLAS threading appropriate for this run's size.
        with (
            _functions.solve_loop_thread_limits(self.num_panels),
            tqdm(
                total=approx_total_time,
                unit="",
                unit_scale=True,
                ncols=100,
                desc="Simulating",
                disable=not show_progress,
                bar_format="{desc}:{percentage:3.0f}% |{bar}| Elapsed: {elapsed}, "
                "Remaining: {remaining}",
            ) as bar,
        ):
            # Update the progress bar based on the initialization step's predicted
            # approximate, relative computing time.
            bar.update(n=float(approx_times[0]))

            # Iterate through the time steps. A run check's stop (see
            # run_checks.RunStoppedError) ends the run: on the array path the completed
            # time steps' results are written onto their objects first, so they stay
            # readable.
            try:
                for step in range(self.num_steps):

                    # Save attributes to hold the current step, Airplanes, and
                    # OperatingPoint, and freestream velocity (in the first Airplane's
                    # geometry axes, observed from the Earth frame).
                    self._current_step = step

                    # Initialize this step's bound ring vortices. The default does an
                    # upfront init for all steps on step 0 and is a no-op thereafter.
                    # Coupled subclasses override this hook to init one step at a time.
                    self._initialize_step_vortices(step)
                    # Changed for the arrays rewrite: the array path reads only the time
                    # step's OperatingPoint, not its Airplanes, which it never builds or
                    # reads during the run (it reads what is fixed for the run from the
                    # first time step's Airplanes instead). The object path is
                    # unchanged.
                    if self._use_arrays:
                        self.current_operating_point = self._operating_point_at(
                            self._current_step
                        )
                        self._current_step_loads = None
                    else:
                        current_problem: problems.SteadyProblem = (
                            self._get_steady_problem_at(self._current_step)
                        )
                        self.current_airplanes = current_problem.airplanes
                        self.current_operating_point = current_problem.operating_point
                    self._currentVInf_GP1__E = self.current_operating_point.vInf_GP1__E

                    # Stop here if the time step's angle of attack is past the run
                    # checks' stop limit (off by default).
                    if self._run_check_monitor is not None:
                        self._run_check_monitor.check_angle_of_attack(
                            step, self.current_operating_point.alpha, self._flight_state
                        )
                    _logger.debug(
                        _logging.indent()
                        + "Beginning time step "
                        + str(self._current_step)
                        + " out of "
                        + str(self.num_steps - 1)
                    )

                    # Reinitialize the per step working arrays, collapse the geometry,
                    # solve the bound ring vortex circulation, and (past the first
                    # results step) calculate the loads for this time step.
                    self._evaluate_step_aerodynamics()

                    # Changed for the arrays rewrite: the array path keeps this time
                    # step's official loads, before a coupled problem's trials overwrite
                    # the solver's, and writes them onto the objects when the run ends.
                    if self._use_arrays:
                        assert self._step_loads_history is not None
                        self._step_loads_history[step] = self._current_step_loads

                    # Record the time step's checked values (warning the first time one
                    # is out of range), and keep its largest strength, which the next
                    # time steps' strength growth is measured against.
                    if self._run_check_monitor is not None:
                        largest = float(
                            np.max(np.abs(self._current_bound_vortex_strengths))
                        )
                        # The accepted solve's strength growth over the largest of every
                        # finished time step (none at the first), checked before the
                        # coupling carries its loads into the dynamics.
                        growth: float | None = None
                        if (
                            step >= self._first_growth_step
                            and self._largest_accepted_strength > 0.0
                        ):
                            growth = largest / self._largest_accepted_strength
                        self._run_check_monitor.check_solve(
                            step, None, growth, True, self._flight_state
                        )
                        self._run_check_monitor.record_step(
                            step,
                            self.current_operating_point.alpha,
                            largest,
                            growth,
                            self._step_condition_numbers.get(step),
                        )
                        self._largest_accepted_strength = max(
                            self._largest_accepted_strength, largest
                        )

                    # Hook: Subclasses may inject work between load calculation and wake
                    # shedding (e.g. coupled problems update the next step's geometry
                    # from this step's solver results).
                    self._update_next_step_hook(step)

                    # Shed ring vortices into the wake.
                    _logger.debug(
                        _logging.indent() + "Shedding ring vortices into the wake"
                    )
                    self._populate_next_airplanes_wake()

                    # Snapshot this step's solved bound ring vortex strengths so the
                    # next step can use them as the "last" strengths in its
                    # _calculate_loads (for the unsteady force term and the back leg
                    # effective strength). The copy is needed because the next step will
                    # rebind _current_bound_vortex_strengths to a new array.
                    self._last_bound_vortex_strengths = (
                        self._current_bound_vortex_strengths.copy()
                    )

                    # Update the progress bar based on this time step's predicted
                    # approximate, relative computing time.
                    bar.update(n=float(approx_times[step + 1]))

            except run_checks.RunStoppedError:
                if self._run_check_monitor is not None:
                    self._run_check_monitor.summarize(self._current_step)
                if self._use_arrays:
                    self._write_array_results_to_objects(self._current_step)
                raise

            # Summarize the run's operating range checks.
            if self._run_check_monitor is not None:
                self._run_check_monitor.summarize(self.num_steps)

            _logger.debug(
                _logging.indent() + "Calculating averaged or final forces and moments"
            )
            self._finalize_loads()

        # Solve for the location of the streamlines coming off the Wings' trailing
        # edges, if requested.
        if calculate_streamlines:
            _logger.debug(_logging.indent() + "Calculating streamlines")
            _functions.calculate_streamlines(self)

        _logger.info(
            _logging.indent()
            + "Unsteady ring vortex lattice method solver completed in "
            + _functions.format_duration(time.time() - run_start_time)
        )

        # Changed for the arrays rewrite: the array path writes its kept results onto
        # the objects now, once, rather than at every time step.
        if self._use_arrays:
            self._write_array_results_to_objects()

        # The array path's plans are only needed during the run.
        self._mesh_plans = None
        self._wing_mesh_cache = None
        self._last_step_geometry_build = None
        self._wing_wing_influence_cache = None
        self._lu_factors = None
        self._mixed_precision_kernels = False
        self._layout_plan = None
        self._step_geometries = None
        self._current_step_loads = None
        self._wake_grids = None
        self._first_airplanes = None
        self._step_loads_history = None

        # Mark that the solver has run.
        self._ran = True

    def _write_array_results_to_objects(self, num_steps: int | None = None) -> None:
        """Writes the array path's kept results onto every time step's objects, when the
        run ends, and points the solver's current Airplanes and Panels at the last time
        step's, as the object path leaves them.

        It replaces the object path's writes at every time step: process_solver_loads'
        writes of the loads onto the Panels and Airplanes, and the wake update's setting
        of each Wing's wake point grid (Wing.gridWrvp_GP1_CgP1).

        It exists because the array path reads and writes no objects during the run, so
        the results a user reads from the objects are written once, here, with
        _loads_arrays.apply_step_loads_to_objects and
        _wake_arrays.wake_grids_from_ring_vortices, which give exactly what the object
        path writes.

        :param num_steps: How many time steps, from the first, to write, or None for
            every time step. A run stopped by a run_checks.RunStoppedError writes only
            its completed time steps. The default is None.
        :return: None
        """
        assert self._layout_plan is not None
        assert self._step_loads_history is not None
        wing_shapes = self._layout_plan.wing_shapes
        if num_steps is None:
            num_steps = self.num_steps
        # A stopped run has no results at or past the step it stopped at, so there is
        # nothing to write.
        if num_steps < 1:
            return
        for step in range(num_steps):
            # The object path sets each time step's wake point grids on its Wings during
            # the previous time step, so the first time step's are never set. The wake
            # ring vortex corners are the solver's own per step arrays, which it keeps
            # after the run, so they are passed, not copied.
            wake_corners: (
                tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
            ) = None
            num_rows = 0
            if step > 0:
                num_rows = step
                if self._max_wake_rows is not None:
                    num_rows = min(step, self._max_wake_rows)
                wake_corners = (
                    self.listStackFlwrvp_GP1_CgP1[step],
                    self.listStackFrwrvp_GP1_CgP1[step],
                    self.listStackBlwrvp_GP1_CgP1[step],
                    self.listStackBrwrvp_GP1_CgP1[step],
                )
            self._store_step_results(
                step,
                self._step_loads_history.get(step),
                wake_corners,
                num_rows,
                wing_shapes,
            )

        last_problem = self._get_steady_problem_at(num_steps - 1)
        self.current_airplanes = last_problem.airplanes
        self.current_operating_point = last_problem.operating_point
        self.panels = np.array(
            [
                panel
                for airplane in last_problem.airplanes
                for wing in airplane.wings
                for panel in np.ravel(cast(np.ndarray, wing.panels))
            ],
            dtype=object,
        )

    def _store_step_results(
        self,
        step: int,
        loads: _loads_arrays.StepLoads | None,
        wake_corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        num_wake_rows: int,
        wing_shapes: tuple[tuple[int, int], ...],
    ) -> None:
        """Writes the array path's results at one time step onto that time step's
        objects, when the run ends.

        It replaces the object path's writes of the loads and wake point grids during
        the run.

        It exists so the coupled solvers can hand the results to their problems instead,
        which build each time step's objects only when they are read. The plain solver's
        objects are built by its movement, so it writes the results onto them here.

        :param step: The time step.
        :param loads: The time step's official StepLoads, or None if it finds no loads.
        :param wake_corners: The time step's wake ring vortex corners, or None at the
            first time step.
        :param num_wake_rows: The number of chordwise wake rows each Wing has at the
            time step.
        :param wing_shapes: Each Wing's (num_chordwise_panels, num_spanwise_panels), in
            global Wing order.
        :return: None
        """
        # noinspection PyProtectedMember
        problems._write_step_results(
            self._get_steady_problem_at(step),
            loads,
            wake_corners,
            num_wake_rows,
            wing_shapes,
        )

    def _check_array_path_support(self) -> None:
        """Raises a ValueError if this run uses a feature the array path doesn't support
        yet.

        It exists so a run that asks for the array path with a feature the array path
        can't handle yet fails at the start, with a clear error, instead of giving wrong
        results.

        :return: None
        """
        # Changed for M2 of the arrays rewrite: every feature this checked is now
        # supported, so nothing is added to this list. The check stays for features
        # added later that the array path doesn't support yet.
        unsupported: list[str] = []
        # Changed for the arrays rewrite: the array path now supports the "katz" force
        # method (step 4), so it is no longer rejected. The old check was:
        # octowrap: off
        # if self._force_method == "katz":
        #     unsupported.append('the "katz" force method')
        # octowrap: on
        # Changed for M2 of the arrays rewrite: multiple Airplanes are supported. The
        # old check was:
        # if self.num_airplanes > 1:
        #     unsupported.append("multiple Airplanes")
        # Changed for M2 of the arrays rewrite: ground effect is supported. Both paths
        # add the image surface's contribution inside the influence and velocity
        # functions they share, which read the current OperatingPoint (including each
        # free flight coupling trial's), so the array path needed no new code. The old
        # check was:
        # if self._get_steady_problem_at(0).operating_point.surfaceNormal_E is not None:
        #     unsupported.append("ground effect")
        if unsupported:
            raise ValueError(
                f"use_arrays=True doesn't support {' or '.join(unsupported)} yet. Use "
                f"use_arrays=False."
            )

    def _evaluate_step_aerodynamics(self) -> None:
        """Evaluates the aerodynamics for the current time step.

        Reinitializes the per step working arrays, collapses the bound and wake geometry
        into the solver's stacks, assembles and solves the bound ring vortex
        circulation, and (once past the first results step) calculates the loads.

        The caller must have already set the current step, Airplanes, and
        OperatingPoint, and built this step's bound ring vortex geometry, before calling
        this method. Resetting the bound ring vortex strengths to ones is owned by this
        method, so it can be re-invoked to re-evaluate the aerodynamics at a new body
        state within a single time step (as the strongly coupled free flight sub-
        iteration does) without the caller managing that precondition.

        :return: None
        """
        # Changed for clarity: the array setup and geometry collapse that used to be
        # written inline here are now in _prepare_step_geometry, unchanged, so that the
        # free flight solvers can build a time step's geometry without solving it (see
        # their _evaluate_step_aerodynamics). This method still does the same work in
        # the same order.
        self._prepare_step_geometry()

        # Find the matrix of Wing Wing influence coefficients associated with the
        # Airplanes' geometries at this time step.
        _logger.debug(_logging.indent() + "Calculating the Wing Wing influences")
        self._calculate_wing_wing_influences()

        # Find the normal velocity (in the first Airplane's geometry axes, observed from
        # the Earth frame) at every collocation point due solely to the freestream.
        _logger.debug(_logging.indent() + "Calculating the freestream Wing influences")
        self._calculate_freestream_wing_influences()

        # Find the normal velocity (in the first Airplane's geometry axes, observed from
        # the Earth frame) at every collocation point due solely to the wake ring
        # vortices.
        _logger.debug(_logging.indent() + "Calculating the wake Wing influences")
        self._calculate_wake_wing_influences()

        # Solve for each bound ring vortex's strength.
        _logger.debug(_logging.indent() + "Calculating bound ring vortex strengths")
        self._calculate_vortex_strengths()

        # Solve for the forces (in the first Airplane's geometry axes) and moments (in
        # the first Airplane's geometry axes, relative to the first Airplane's CG) on
        # each Panel.
        if self._current_step >= self.first_results_step:
            _logger.debug(_logging.indent() + "Calculating forces and moments")
            self._calculate_loads()

    def _prepare_step_geometry(self) -> None:
        """Reinitializes the current time step's working arrays and collapses its bound
        and wake geometry into the solver's stacks.

        This is the first part of _evaluate_step_aerodynamics: everything it does before
        the influence coefficients. The caller must have already set the current step,
        Airplanes, and OperatingPoint, and built this step's bound ring vortex geometry.

        :return: None
        """
        step = self._current_step

        # TODO: I think these steps are redundant, at least during the first time step.
        #  Consider dropping them.
        # Initialize attributes to hold aerodynamic data that pertain to the simulation
        # at this time step.
        self._currentVInf_GP1__E = self.current_operating_point.vInf_GP1__E
        self._currentStackFreestreamWingInfluences__E = np.zeros(
            self.num_panels, dtype=float
        )
        self._currentGridWingWingInfluences__E = np.zeros(
            (self.num_panels, self.num_panels), dtype=float
        )
        self._currentStackWakeWingInfluences__E = np.zeros(self.num_panels, dtype=float)
        self._current_bound_vortex_strengths = np.ones(self.num_panels, dtype=float)
        # _last_bound_vortex_strengths is left alone here. At step 0 it is the zeros
        # allocated in __init__. At step > 0 it holds the previous step's solved
        # strengths, captured at the end of the previous step's
        # _calculate_vortex_strengths.

        # Initialize attributes to hold geometric data that pertain to this
        # UnsteadyProblem.
        self.panels = np.empty(self.num_panels, dtype=object)
        self.stackUnitNormals_GP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.panel_areas = np.zeros(self.num_panels, dtype=float)

        self.stackCpp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._stackLastCpp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)

        self.stackBrbrvp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.stackFrbrvp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.stackFlbrvp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.stackBlbrvp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._lastStackBrbrvp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._lastStackFrbrvp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._lastStackFlbrvp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._lastStackBlbrvp_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)

        self.stackCblvpr_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.stackCblvpf_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.stackCblvpl_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.stackCblvpb_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._lastStackCblvpr_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._lastStackCblvpf_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._lastStackCblvpl_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._lastStackCblvpb_GP1_CgP1 = np.zeros((self.num_panels, 3), dtype=float)

        self.stackRbrv_GP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.stackFbrv_GP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.stackLbrv_GP1 = np.zeros((self.num_panels, 3), dtype=float)
        self.stackBbrv_GP1 = np.zeros((self.num_panels, 3), dtype=float)

        # Reinitialize the Katz-method-specific arrays.
        self._panel_chord_lengths = np.zeros(self.num_panels, dtype=float)
        self._panel_span_lengths = np.zeros(self.num_panels, dtype=float)
        self._stackChordwiseTangents_GP1 = np.zeros((self.num_panels, 3), dtype=float)
        self._stackSpanwiseTangents_GP1 = np.zeros((self.num_panels, 3), dtype=float)

        # Initialize variables to hold details about each Panel's location on its Wing.
        self.panel_is_trailing_edge = np.zeros(self.num_panels, dtype=bool)
        self.panel_is_leading_edge = np.zeros(self.num_panels, dtype=bool)
        self.panel_is_left_edge = np.zeros(self.num_panels, dtype=bool)
        self.panel_is_right_edge = np.zeros(self.num_panels, dtype=bool)

        # Hook: Subclasses may reinitialize step-specific arrays here.
        self._reinitialize_step_arrays_hook()

        # Get the pre-allocated (but still all zero) arrays of wake information that are
        # associated with this time step.
        self._current_wake_vortex_strengths = self._list_wake_vortex_strengths[step]
        self._currentStackBrwrvp_GP1_CgP1 = self.listStackBrwrvp_GP1_CgP1[step]
        self._currentStackFrwrvp_GP1_CgP1 = self.listStackFrwrvp_GP1_CgP1[step]
        self._currentStackFlwrvp_GP1_CgP1 = self.listStackFlwrvp_GP1_CgP1[step]
        self._currentStackBlwrvp_GP1_CgP1 = self.listStackBlwrvp_GP1_CgP1[step]

        self._current_bound_r_c0s = np.zeros((self.num_panels, 4), dtype=float)
        num_wake_vortices = self.list_num_wake_vortices[step]
        self._current_wake_vortex_ages = np.zeros(num_wake_vortices, dtype=float)

        # Every leg of a wake ring vortex shares the initial core radius it was shed
        # with, which _populate_next_airplanes_wake_vortices wrote into this step's
        # entry of the per step list at the previous step.
        self._current_wake_r_c0s = np.repeat(
            self._list_wake_r_c0s[step][:, np.newaxis], 4, axis=1
        )

        self.stackSeedPoints_GP1_CgP1 = np.zeros((0, 3), dtype=float)

        # Collapse the geometry matrices into 1D ndarrays of attributes.
        _logger.debug(_logging.indent() + "Collapsing the geometry")
        self._collapse_geometry()

        # Collapse the Katz-method-specific geometry data if needed.
        if self._force_method == "katz":
            self._collapse_geometry_katz_data()

    def initialize_step_geometry(self, step: int) -> None:
        """Initializes geometry for a specific step without solving.

        Sets up bound ring vortices and wake ring vortices for the specified time step,
        but does not solve the aerodynamic system. Use this for geometry only analysis
        like delta_time optimization.

        This method must be called sequentially for each step starting from 0, as wake
        vortices at step N depend on the geometry from step N - 1.

        :param step: The time step to initialize geometry for. It is zero indexed. It
            must be a non negative int and be less than the total number of steps.
        :return: None
        """
        step = _parameter_validation.int_in_range_return_int(
            step, "step", 0, True, self.num_steps, False
        )

        # Initialize bound ring vortices. The base solver's hook does an upfront init
        # for all steps when step is 0 and is a no-op otherwise. Coupled subclasses
        # override to initialize only the specified step.
        self._initialize_step_vortices(step)

        # Set the current step and related state.
        self._current_step = step
        current_problem: problems.SteadyProblem = self._get_steady_problem_at(step)
        self.current_airplanes = current_problem.airplanes
        self.current_operating_point = current_problem.operating_point
        self._currentVInf_GP1__E = self.current_operating_point.vInf_GP1__E

        # Populate the wake for the next step (if not the last step).
        if step < self.num_steps - 1:
            self._populate_next_airplanes_wake_vortex_points()
            self._populate_next_airplanes_wake_vortices()

    def _initialize_step_vortices(self, step: int) -> None:
        """Initializes this time step's bound ring vortices.

        The default implementation initializes bound ring vortices for all time steps
        upfront on step 0 and is a no-op on subsequent steps. Coupled subclasses
        override this to initialize only the given step, since their geometry is
        determined dynamically from the solver's results at the previous step.

        :param step: The time step to initialize.
        :return: None
        """
        # Changed for the arrays rewrite: the array path builds each time step's
        # geometry when the run reaches it, rather than every time step's at once, so it
        # keeps only a few time steps' geometry. At each time step it builds the next
        # one's, whose ring vortex corners the wake shedding reads.
        if self._use_arrays:
            if step == 0:
                self._initialize_panel_vortices_at(0)
            if step + 1 < self.num_steps:
                self._initialize_panel_vortices_at(step + 1)
            return

        if step == 0:
            _logger.debug(
                _logging.indent() + "Initializing all Airplanes' bound ring vortices"
            )
            self._initialize_panel_vortices()

    def _reinitialize_step_arrays_hook(self) -> None:
        """Hook for subclasses to reinitialize step specific arrays.

        Called once per time step in run(), after the standard per step arrays are
        reinitialized and before the wake arrays are retrieved. The default
        implementation is a no op. Subclasses may override this to zero out or
        reallocate feature specific arrays at the start of each step.

        :return: None
        """

    def _update_next_step_hook(self, step: int) -> None:
        """Hook for subclasses to update the next time step from this step's results.

        Called once per time step in run(), after this step's loads have been calculated
        and before wake ring vortices are shed. The default implementation is a no op.
        Coupled subclasses override this to update the next time step's geometry from
        the current step's solver results.

        :param step: The current time step.
        :return: None
        """

    def _initialize_panel_vortices(self) -> None:
        """Calculates the locations of the bound ring vortex vertices for all time
        steps, and then initializes them.

        Every Panel has a ring vortex, which is a quadrangle whose front leg is a line
        vortex at the Panel's quarter chord. The left and right legs are line vortices
        running along the Panel's left and right legs. If the Panel is not along the
        trailing edge, they extend backwards and meet the back line vortex, at the rear
        Panel's quarter chord. Otherwise, they extend backwards and meet the back line
        vortex one quarter chord back from the Panel's back leg.

        :param steady_problem: The SteadyProblem for which to initialize the bound
            RingVortices.
        :param steady_problem_id: The index of the given SteadyProblem in the list of
            SteadyProblems.
        :return: None
        """
        for step in range(self.num_steps):
            self._initialize_panel_vortices_at(step)

    def _collapse_geometry(self) -> None:
        """Collapses the bound vortex and wake state into 1D ndarrays for the current
        time step.

        Bound ring vortex corner positions for this and the previous step are read from
        the per step list arrays populated by _initialize_panel_vortices_at. Wake ring
        vortex corner positions, strengths, and ages are already stored in the per step
        list arrays; this method only needs to wire the per Panel scalars and last step
        leg derivatives.

        :return: None
        """
        step = self._current_step
        currentStackFr = self._listStackFrbrvp_GP1_CgP1[step]
        currentStackFl = self._listStackFlbrvp_GP1_CgP1[step]
        currentStackBl = self._listStackBlbrvp_GP1_CgP1[step]
        currentStackBr = self._listStackBrbrvp_GP1_CgP1[step]

        # Changed for the arrays rewrite: the per Panel data (unit normals, areas,
        # collocation points, edge flags, streamline seed points, bound core radii, and
        # wake ages) used to be written here by walking every Panel. The object path
        # still does that, in _collapse_panel_attributes, unchanged. The array path
        # writes the same data from the time step's geometry.
        if self._use_arrays:
            self._collapse_step_geometry_attributes()
        else:
            self._collapse_panel_attributes()

        # Changed for speed: the bound ring vortex corners, leg center points, and leg
        # vectors used to be written one Panel at a time inside the loop above, as about
        # a dozen small (3,) array operations per Panel, which cost far more in Python
        # and NumPy overhead than in arithmetic. They depend only on the four corner
        # stacks, which already hold every Panel's corners in the same global order, so
        # they are now written for all Panels at once. Elementwise NumPy arithmetic on
        # the stacks rounds each element exactly as the per Panel arithmetic did, and
        # each formula keeps its original operand order, so the results are
        # bit-identical. The right leg goes from the back right corner to the front
        # right corner, the front leg from front right to front left, the left leg from
        # front left to back left, and the back leg from back left to back right.
        self.stackFrbrvp_GP1_CgP1[:] = currentStackFr
        self.stackFlbrvp_GP1_CgP1[:] = currentStackFl
        self.stackBlbrvp_GP1_CgP1[:] = currentStackBl
        self.stackBrbrvp_GP1_CgP1[:] = currentStackBr

        # Leg center points: the midpoint of each leg's two corners.
        self.stackCblvpr_GP1_CgP1[:] = 0.5 * (currentStackBr + currentStackFr)
        self.stackCblvpf_GP1_CgP1[:] = 0.5 * (currentStackFr + currentStackFl)
        self.stackCblvpl_GP1_CgP1[:] = 0.5 * (currentStackFl + currentStackBl)
        self.stackCblvpb_GP1_CgP1[:] = 0.5 * (currentStackBl + currentStackBr)

        # Leg vectors: from each leg's start corner to its end corner.
        self.stackRbrv_GP1[:] = currentStackFr - currentStackBr
        self.stackFbrv_GP1[:] = currentStackFl - currentStackFr
        self.stackLbrv_GP1[:] = currentStackBl - currentStackFl
        self.stackBbrv_GP1[:] = currentStackBr - currentStackBl

        if self._current_step > 0:
            last_step = self._current_step - 1
            lastStackFr = self._listStackFrbrvp_GP1_CgP1[last_step]
            lastStackFl = self._listStackFlbrvp_GP1_CgP1[last_step]
            lastStackBl = self._listStackBlbrvp_GP1_CgP1[last_step]
            lastStackBr = self._listStackBrbrvp_GP1_CgP1[last_step]

            # Bound corner stacks for the last step.
            self._lastStackFrbrvp_GP1_CgP1[:] = lastStackFr
            self._lastStackFlbrvp_GP1_CgP1[:] = lastStackFl
            self._lastStackBlbrvp_GP1_CgP1[:] = lastStackBl
            self._lastStackBrbrvp_GP1_CgP1[:] = lastStackBr

            # Last step bound leg center points, derived inline from corners. Right leg:
            # back right -> front right. Front leg: front right -> front left. Left leg:
            # front left -> back left. Back leg: back left -> back right.
            self._lastStackCblvpr_GP1_CgP1[:] = 0.5 * (lastStackBr + lastStackFr)
            self._lastStackCblvpf_GP1_CgP1[:] = 0.5 * (lastStackFr + lastStackFl)
            self._lastStackCblvpl_GP1_CgP1[:] = 0.5 * (lastStackFl + lastStackBl)
            self._lastStackCblvpb_GP1_CgP1[:] = 0.5 * (lastStackBl + lastStackBr)

            # Changed for the arrays rewrite: the array path reads the last time step's
            # collocation points from its geometry rather than from its Panels.
            if self._use_arrays:
                assert self._step_geometries is not None
                self._stackLastCpp_GP1_CgP1[:] = self._step_geometries[
                    last_step
                ].stackCpp_GP1_CgP1
            else:
                self._collapse_last_collocation_points(last_step)

    def _collapse_panel_attributes(self) -> None:
        """Writes the current time step's per Panel data into the solver's arrays by
        walking its Panels, on the object path.

        It exists because the collapse used to walk the Panels inline. That walk was
        moved here, unchanged, so the collapse can run either it or
        _collapse_step_geometry_attributes, depending on the path.

        This is _collapse_geometry's per Panel loop, moved here unchanged for the arrays
        rewrite: the Panels' unit normals, areas, collocation points, edge flags, and
        streamline seed points, the bound core radii, and the wake ring vortices' ages.

        :return: None
        """
        step = self._current_step
        currentStackFr = self._listStackFrbrvp_GP1_CgP1[step]
        currentStackFl = self._listStackFlbrvp_GP1_CgP1[step]
        currentStackBl = self._listStackBlbrvp_GP1_CgP1[step]
        currentStackBr = self._listStackBrbrvp_GP1_CgP1[step]

        # Iterate through the current time step's Airplanes' Wings.
        global_panel_position = 0
        global_wake_ring_vortex_position = 0
        for airplane in self.current_airplanes:
            for wing in airplane.wings:
                # Based on results from Ramasamy and Leishman (2007), the wake's initial
                # core radius is 3.0% of this Wing's standard mean chord. The bound ring
                # vortices' initial core radii stay zero, so they take the kernels'
                # numerical floor, except for the trailing edge Panels' back legs, which
                # coincide with the wake row this step will shed and take the wake's
                # value. _populate_next_airplanes_wake_vortices gives that row the same
                # value when it writes the next step's wake.
                _standard_mean_chord = wing.standard_mean_chord
                assert _standard_mean_chord is not None
                wing_r_c0 = 0.03 * _standard_mean_chord

                _panels = wing.panels
                assert _panels is not None

                _num_spanwise_panels = wing.num_spanwise_panels
                assert _num_spanwise_panels is not None

                # Convert this Wing's 2D ndarray of Panels into a 1D ndarray.
                panels = np.ravel(_panels)

                # Iterate through the 1D ndarray of this Wing's Panels and write the per
                # Panel data (the Panel, its unit normal, area, collocation point, edge
                # flags, and streamline seed point). The corner derived bound leg arrays
                # are written for all Panels at once after this loop.
                panel: _panel.Panel
                for panel in panels:
                    _functions.update_ring_vortex_solvers_panel_attributes(
                        ring_vortex_solver=self,
                        global_panel_position=global_panel_position,
                        panel=panel,
                        Frrvp_GP1_CgP1=currentStackFr[global_panel_position],
                        Flrvp_GP1_CgP1=currentStackFl[global_panel_position],
                        Blrvp_GP1_CgP1=currentStackBl[global_panel_position],
                        Brrvp_GP1_CgP1=currentStackBr[global_panel_position],
                        write_corner_arrays=False,
                    )
                    if panel.is_trailing_edge:
                        self._current_bound_r_c0s[global_panel_position, 3] = wing_r_c0
                    global_panel_position += 1

                # Set the age of every wake ring vortex contributed by this Wing at this
                # step. The wake corner positions, strengths, and initial core radii are
                # stored in the per step list arrays aliased to self._current* in run()
                # and populated by _populate_next_airplanes_wake_vortices. Ages are
                # derived from row position because each retained wake row is one
                # delta_time older than the row before it.
                num_chordwise_wake_rows = step
                if self._max_wake_rows is not None:
                    num_chordwise_wake_rows = min(step, self._max_wake_rows)
                num_wing_wake_vortices = num_chordwise_wake_rows * _num_spanwise_panels
                if num_wing_wake_vortices > 0:
                    block_start = global_wake_ring_vortex_position
                    block_end = block_start + num_wing_wake_vortices

                    # Each chordwise wake row is one delta_time older than the row shed
                    # after it, so row index c (0-based, newest first) has age (c + 1) *
                    # delta_time. Repeat each row's age across that row's spanwise wake
                    # vortices to match the block layout used by
                    # _populate_next_airplanes_wake_vortices.
                    row_ages = (
                        np.arange(1, num_chordwise_wake_rows + 1, dtype=float)
                        * self.delta_time
                    )
                    self._current_wake_vortex_ages[block_start:block_end] = np.repeat(
                        row_ages, _num_spanwise_panels
                    )

                    global_wake_ring_vortex_position += num_wing_wake_vortices

    def _collapse_step_geometry_attributes(self) -> None:
        """Writes the current time step's per Panel data into the solver's arrays from
        its step geometry, on the array path.

        It replaces _collapse_panel_attributes.

        It exists because the array path has no Panels to walk, so it copies the same
        quantities from the time step's StepGeometry.

        It writes what _collapse_panel_attributes writes on the object path. The Panels
        are still gathered into the panels attribute, since the loads still read them
        (until step 4 of the arrays rewrite).

        :return: None
        """
        assert self._layout_plan is not None
        assert self._step_geometries is not None
        layout_plan = self._layout_plan
        geometry = self._step_geometries[self._current_step]

        # Changed for the arrays rewrite (step 7): the current time step's Panels used
        # to be gathered into self.panels here, for the loads to be written onto. The
        # array path no longer reads the time step's Airplanes, and sets self.panels to
        # the last time step's Panels when the run ends. The old code was:
        # octowrap: off
        # global_panel_position = 0
        # for airplane in self.current_airplanes:
        #     for wing in airplane.wings:
        #         _panels = wing.panels
        #         assert _panels is not None
        #         panels = np.ravel(_panels)
        #         self.panels[
        #             global_panel_position : global_panel_position + panels.size
        #         ] = panels
        #         global_panel_position += panels.size
        # octowrap: on

        self.stackUnitNormals_GP1[:] = geometry.stackUnitNormals_GP1
        self.panel_areas[:] = geometry.panel_areas
        self.stackCpp_GP1_CgP1[:] = geometry.stackCpp_GP1_CgP1
        self.panel_is_trailing_edge[:] = layout_plan.is_trailing_edge
        self.panel_is_leading_edge[:] = layout_plan.is_leading_edge
        self.panel_is_left_edge[:] = layout_plan.is_left_edge
        self.panel_is_right_edge[:] = layout_plan.is_right_edge
        self.stackSeedPoints_GP1_CgP1 = _step_geometry.seed_points(
            layout_plan, geometry
        )
        self._current_bound_r_c0s[:] = _step_geometry.bound_r_c0s(layout_plan, geometry)
        self._current_wake_vortex_ages[:] = _step_geometry.wake_vortex_ages(
            layout_plan, self._current_step, self._max_wake_rows, self.delta_time
        )

    def _collapse_last_collocation_points(self, last_step: int) -> None:
        """Writes the last time step's collocation points into the solver's array by
        walking its Panels, on the object path.

        It exists because the collapse used to read these points from the Panels inline.
        That read was moved here, unchanged, so the array path can read them from the
        last time step's StepGeometry instead.

        This is the end of _collapse_geometry, moved here unchanged for the arrays
        rewrite.

        :param last_step: The last time step.
        :return: None
        """
        # Last step Panel collocation points. Panel topology is invariant, but Panel
        # positions move when the geometry is unsteady, so these need to be re-read from
        # the previous step's Airplanes.
        global_panel_position = 0
        last_problem = self._get_steady_problem_at(last_step)
        for last_airplane in last_problem.airplanes:
            for last_wing in last_airplane.wings:
                _last_panels = last_wing.panels
                assert _last_panels is not None
                for last_panel in np.ravel(_last_panels):
                    self._stackLastCpp_GP1_CgP1[global_panel_position, :] = (
                        last_panel.Cpp_GP1_CgP1
                    )
                    global_panel_position += 1

    def _collapse_geometry_katz_data(self) -> None:
        """Populates the Katz-method-specific ndarrays.

        :return: None
        """
        # Changed for the arrays rewrite: the array path computes them from the time
        # step's geometry rather than from each Panel's legs.
        if self._use_arrays:
            assert self._step_geometries is not None
            katz_geometry = _step_geometry.katz_geometry(
                self._step_geometries[self._current_step]
            )
            self._panel_chord_lengths[:] = katz_geometry.panel_chord_lengths
            self._panel_span_lengths[:] = katz_geometry.panel_span_lengths
            self._stackChordwiseTangents_GP1[:] = (
                katz_geometry.stackChordwiseTangents_GP1
            )
            self._stackSpanwiseTangents_GP1[:] = katz_geometry.stackSpanwiseTangents_GP1
            return

        global_panel_position = 0

        for airplane in self.current_airplanes:
            for wing in airplane.wings:
                _panels = wing.panels
                assert _panels is not None

                panels = np.ravel(_panels)

                panel: _panel.Panel
                for panel in panels:
                    # Get the leg vectors, in the first Airplane's geometry axes.
                    _rightLeg_GP1 = panel.rightLeg_GP1
                    _frontLeg_GP1 = panel.frontLeg_GP1
                    _leftLeg_GP1 = panel.leftLeg_GP1
                    _backLeg_GP1 = panel.backLeg_GP1
                    assert _rightLeg_GP1 is not None
                    assert _frontLeg_GP1 is not None
                    assert _leftLeg_GP1 is not None
                    assert _backLeg_GP1 is not None

                    # Compute the chordwise tangent vector (the average of right and
                    # left leg vectors, normalized), in the first Airplane's geometry
                    # axes.
                    chordwise_GP1 = (_rightLeg_GP1 - _leftLeg_GP1) / 2
                    chordwise_length = float(np.linalg.norm(chordwise_GP1))
                    if chordwise_length > 0:
                        self._stackChordwiseTangents_GP1[global_panel_position, :] = (
                            chordwise_GP1 / chordwise_length
                        )
                    self._panel_chord_lengths[global_panel_position] = chordwise_length

                    # Compute the spanwise tangent vector (the average of front and back
                    # leg vectors, normalized), in the first Airplane's geometry axes.
                    spanwise_GP1 = (_frontLeg_GP1 - _backLeg_GP1) / 2
                    spanwise_length = float(np.linalg.norm(spanwise_GP1))
                    if spanwise_length > 0:
                        self._stackSpanwiseTangents_GP1[global_panel_position, :] = (
                            spanwise_GP1 / spanwise_length
                        )
                    self._panel_span_lengths[global_panel_position] = spanwise_length

                    global_panel_position += 1

    def _calculate_wing_wing_influences(self) -> None:
        """Finds the current time step's SteadyProblem's 2D ndarray of Wing Wing
        influence coefficients (observed from the Earth frame).

        When an image surface is defined on the OperatingPoint, the influence
        coefficients also include the contributions from image bound ring vortices
        reflected across that surface.

        :return: None
        """
        singularity_counts = np.zeros(3, dtype=np.int64)
        surfaceReflect_T_act_GP1_CgP1 = (
            self.current_operating_point.surfaceReflect_T_act_GP1_CgP1
        )

        # Changed for speed: within a free flight time step, the coupling trials
        # calculate these influences with the same collocation points, unit normals,
        # strengths, and nu, and with the same bound ring vortices except those whose
        # back corners follow the trial's freestream (the trailing edge rings, 58 of 324
        # on the FAAV example). Each column of the influences comes from one bound ring
        # vortex alone, so when the inputs match the last calculation's, only the
        # columns of the rings whose corners or core radii changed are recomputed, and
        # the rest are copied, which gives bit for bit the full calculation's result. It
        # is skipped with an image surface (whose reflection follows the trial's body
        # state), and when the last calculation counted any unexpected singularities, so
        # that the counts logged below are always the full calculation's.
        stackCorners_GP1_CgP1 = (
            self.stackBrbrvp_GP1_CgP1,
            self.stackFrbrvp_GP1_CgP1,
            self.stackFlbrvp_GP1_CgP1,
            self.stackBlbrvp_GP1_CgP1,
        )
        r_c0s = np.asarray(self._current_bound_r_c0s)
        key = (
            np.ascontiguousarray(self.stackCpp_GP1_CgP1).tobytes(),
            np.ascontiguousarray(self.stackUnitNormals_GP1).tobytes(),
            np.ascontiguousarray(self._current_bound_vortex_strengths).tobytes(),
            np.float64(self.current_operating_point.nu).tobytes(),
        )
        cache = self._wing_wing_influence_cache

        # changed_columns stays None unless the last calculation can be reused, in which
        # case it holds the indices of the bound ring vortices to recompute.
        changed_columns: np.ndarray | None = None

        # The last calculation can be reused only if all of these hold:
        # - There is no image surface. With one, the reflected collocation points depend
        #   on the trial's body state, so every column changes.
        # - There is a last calculation, and its collocation points, unit normals,
        #   strengths, and nu (the key) are bit for bit this calculation's. Those set
        #   every element of every column, so a column can only change through its own
        #   ring's corners or core radii, which are compared next.
        # - It counted no unexpected singularities, so the unchanged columns contribute
        #   none and the counts logged below are exactly the full calculation's.
        # - The rings' corner and core radius arrays have the same shapes, so they can
        #   be compared ring by ring.
        if (
            surfaceReflect_T_act_GP1_CgP1 is None
            and cache is not None
            and cache.key == key
            and not np.any(cache.singularity_counts)
            and cache.r_c0s.shape == r_c0s.shape
            and all(
                old.shape == new.shape
                for old, new in zip(cache.corners, stackCorners_GP1_CgP1)
            )
        ):
            # Find each ring whose core radii or any corner differ from the last
            # calculation's in any bit. Viewing the floats as unsigned integers makes
            # the comparison exact: unlike !=, it tells -0.0 from 0.0, and a nan only
            # matches the same nan. A ring's core radii are one row of r_c0s (one per
            # leg), and its corners one row of each of the four corner stacks.
            changed = np.any(
                (cache.r_c0s.view(np.uint64) != r_c0s.view(np.uint64)).reshape(
                    self.num_panels, -1
                ),
                axis=1,
            )
            for old, new in zip(cache.corners, stackCorners_GP1_CgP1):
                changed |= np.any(
                    old.view(np.uint64) != np.asarray(new).view(np.uint64), axis=1
                )
            changed_columns = np.flatnonzero(changed)

        if changed_columns is not None:
            # Start from a writable copy of the last calculation's influences (the
            # cached array is read only, and the final coupling trial record may hold
            # it), then overwrite only the changed rings' columns.
            assert cache is not None
            influences = np.array(cache.influences)
            if changed_columns.size and self._mixed_precision_kernels:
                # Changed for speed: a run using the GPU kernels finds the changed
                # columns on the GPU, in float64, bit for bit as the CPU branch below
                # does (see _gpu_kernels.wing_wing_influence_columns).
                influences[:, changed_columns] = (
                    _gpu_kernels.wing_wing_influence_columns(
                        self.stackCpp_GP1_CgP1,
                        self.stackUnitNormals_GP1,
                        self.stackBrbrvp_GP1_CgP1,
                        self.stackFrbrvp_GP1_CgP1,
                        self.stackFlbrvp_GP1_CgP1,
                        self.stackBlbrvp_GP1_CgP1,
                        self._current_bound_vortex_strengths,
                        r_c0s,
                        singularity_counts,
                        nu=self.current_operating_point.nu,
                        columns=changed_columns,
                    )
                )
            elif changed_columns.size:
                # Find the normalized velocities induced at every collocation point by
                # only the changed rings, then take their dot products with the unit
                # normals, exactly as the full calculation does for every ring. The
                # kernel computes each ring's column from that ring alone, so these
                # columns are bit for bit the full calculation's (checked on every such
                # calculation of a FAAV run, experimental/m4/check_column_subset.py).
                gridChangedNormVIndCpp_GP1_E = (
                    _aerodynamics_functions.expanded_velocities_from_ring_vortices(
                        stackP_GP1_CgP1=self.stackCpp_GP1_CgP1,
                        stackBrrvp_GP1_CgP1=self.stackBrbrvp_GP1_CgP1[changed_columns],
                        stackFrrvp_GP1_CgP1=self.stackFrbrvp_GP1_CgP1[changed_columns],
                        stackFlrvp_GP1_CgP1=self.stackFlbrvp_GP1_CgP1[changed_columns],
                        stackBlrvp_GP1_CgP1=self.stackBlbrvp_GP1_CgP1[changed_columns],
                        strengths=self._current_bound_vortex_strengths[changed_columns],
                        r_c0s=r_c0s[changed_columns],
                        singularity_counts=singularity_counts,
                        ages=None,
                        nu=self.current_operating_point.nu,
                    )
                )
                influences[:, changed_columns] = np.einsum(
                    "...k,...k->...",
                    gridChangedNormVIndCpp_GP1_E,
                    np.expand_dims(self.stackUnitNormals_GP1, axis=1),
                )
        else:
            # The last calculation can't be reused (the first calculation of a run or of
            # a time step, an image surface, or any changed point, normal, strength, or
            # nu), so calculate every column, as before.
            influences = self._full_wing_wing_influences(
                singularity_counts, surfaceReflect_T_act_GP1_CgP1
            )

        # Log any unexpected singularities, as before. Whichever branch ran, these are
        # the counts the full calculation would have made.
        unexpected_singularity_counts = np.copy(singularity_counts)

        _functions.log_unexpected_singularity_counts(
            _logger,
            logging.ERROR,
            "_calculate_wing_wing_influences",
            unexpected_singularity_counts,
        )

        # Make the influences read only before storing them: the cache below keeps the
        # same array, so any later write to it would silently corrupt the next
        # calculation's unchanged columns. Nothing writes to it today (the solve and the
        # final coupling trial record only read it), so this only guards against a
        # future change.
        influences.flags.writeable = False
        self._currentGridWingWingInfluences__E = influences

        # Keep this calculation for the next one. Copies of the corners and core radii
        # are kept (the solver's own arrays may change in place), along with the key and
        # the counts. With an image surface nothing is kept, since the next calculation
        # can't reuse it.
        self._wing_wing_influence_cache = None
        if surfaceReflect_T_act_GP1_CgP1 is None:
            self._wing_wing_influence_cache = _WingWingInfluenceCache(
                key=key,
                corners=tuple(
                    np.array(corners, dtype=float) for corners in stackCorners_GP1_CgP1
                ),
                r_c0s=np.array(r_c0s, dtype=float),
                influences=influences,
                singularity_counts=np.copy(singularity_counts),
            )

    def _full_wing_wing_influences(
        self,
        singularity_counts: np.ndarray,
        surfaceReflect_T_act_GP1_CgP1: np.ndarray | None,
    ) -> np.ndarray:
        """Calculates every Wing Wing influence coefficient (observed from the Earth
        frame) at the current time step, adding to the singularity counts.

        It is the calculation _calculate_wing_wing_influences always made, moved here
        unchanged. It exists so that _calculate_wing_wing_influences can make it only
        when it can't reuse the last calculation's unchanged columns.

        :param singularity_counts: A (3,) ndarray of ints that the kernel adds its
            singularity counts to.
        :param surfaceReflect_T_act_GP1_CgP1: The current OperatingPoint's
            surfaceReflect_T_act_GP1_CgP1, or None without an image surface.
        :return: A (N,N) ndarray of floats of the Wing Wing influence coefficients.
        """
        # Changed for speed: a run using the GPU kernels finds every column on the GPU,
        # in float64, bit for bit as the calculation below does (see
        # _gpu_kernels.wing_wing_influence_columns), except with an image surface, whose
        # reflected contribution the GPU kernel doesn't include, so that case keeps the
        # calculation below.
        if self._mixed_precision_kernels and surfaceReflect_T_act_GP1_CgP1 is None:
            gpuWingWingInfluences__E: np.ndarray = (
                _gpu_kernels.wing_wing_influence_columns(
                    self.stackCpp_GP1_CgP1,
                    self.stackUnitNormals_GP1,
                    self.stackBrbrvp_GP1_CgP1,
                    self.stackFrbrvp_GP1_CgP1,
                    self.stackFlbrvp_GP1_CgP1,
                    self.stackBlbrvp_GP1_CgP1,
                    self._current_bound_vortex_strengths,
                    self._current_bound_r_c0s,
                    singularity_counts,
                    nu=self.current_operating_point.nu,
                )
            )
            return gpuWingWingInfluences__E

        # Find the 2D ndarray of normalized velocities (in the first Airplane's geometry
        # axes, observed from the Earth frame) induced at each Panel's collocation point
        # by each bound ring vortex. The answer is normalized because the solver's list
        # of bound ring vortex strengths was initialized to all be 1.0. This will be
        # updated once the correct strengths are calculated.
        gridNormVIndCpp_GP1_E = (
            _aerodynamics_functions.expanded_velocities_from_ring_vortices(
                stackP_GP1_CgP1=self.stackCpp_GP1_CgP1,
                stackBrrvp_GP1_CgP1=self.stackBrbrvp_GP1_CgP1,
                stackFrrvp_GP1_CgP1=self.stackFrbrvp_GP1_CgP1,
                stackFlrvp_GP1_CgP1=self.stackFlbrvp_GP1_CgP1,
                stackBlrvp_GP1_CgP1=self.stackBlbrvp_GP1_CgP1,
                strengths=self._current_bound_vortex_strengths,
                r_c0s=self._current_bound_r_c0s,
                singularity_counts=singularity_counts,
                ages=None,
                nu=self.current_operating_point.nu,
            )
        )

        # Add the image contribution if an image surface is defined.
        if surfaceReflect_T_act_GP1_CgP1 is not None:
            stackReflectedCpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                surfaceReflect_T_act_GP1_CgP1,
                self.stackCpp_GP1_CgP1,
                is_position=True,
            )
            gridImageVIndCpp_GP1__E = (
                _aerodynamics_functions.expanded_velocities_from_ring_vortices(
                    stackP_GP1_CgP1=stackReflectedCpp_GP1_CgP1,
                    stackBrrvp_GP1_CgP1=self.stackBrbrvp_GP1_CgP1,
                    stackFrrvp_GP1_CgP1=self.stackFrbrvp_GP1_CgP1,
                    stackFlrvp_GP1_CgP1=self.stackFlbrvp_GP1_CgP1,
                    stackBlrvp_GP1_CgP1=self.stackBlbrvp_GP1_CgP1,
                    strengths=self._current_bound_vortex_strengths,
                    r_c0s=self._current_bound_r_c0s,
                    singularity_counts=singularity_counts,
                    ages=None,
                    nu=self.current_operating_point.nu,
                )
            )
            gridNormVIndCpp_GP1_E += _transformations.apply_T_to_vectors(
                surfaceReflect_T_act_GP1_CgP1,
                gridImageVIndCpp_GP1__E,
                is_position=False,
            )

        # The unexpected singularity counts are logged by
        # _calculate_wing_wing_influences after this returns.

        # Take the batch dot product of the normalized induced velocities (in the first
        # Airplane's geometry axes, observed from the Earth frame) with each Panel's
        # unit normal direction (in the first Airplane's geometry axes). This is now the
        # 2D ndarray of Wing Wing influence coefficients (observed from the Earth
        # frame).
        gridWingWingInfluences__E: np.ndarray = np.einsum(
            "...k,...k->...",
            gridNormVIndCpp_GP1_E,
            np.expand_dims(self.stackUnitNormals_GP1, axis=1),
        )
        return gridWingWingInfluences__E

    def _currentOmegasRad_GP1__E(self) -> np.ndarray:
        """Finds the current time step's body angular velocity (in the first Airplane's
        geometry axes, observed from the Earth frame).

        The base solver does not model body rotation and returns a zero vector, which
        makes _apply_body_rate a no-op. The free-flight solver overrides this to return
        the current OperatingPoint's body rate, converted from the body axes (in degrees
        per second) to the first Airplane's geometry axes (in radians per second).

        :return: A (3,) ndarray of floats representing the body angular velocity (in the
            first Airplane's geometry axes, observed from the Earth frame). Its units
            are in radians per second.
        """
        zeroOmegasRad_GP1__E = np.zeros(3, dtype=float)
        zeroOmegasRad_GP1__E.flags.writeable = False
        return zeroOmegasRad_GP1__E

    def _convectionOmegasRad_GP1__E(self) -> np.ndarray:
        """Finds the body angular velocity (in the first Airplane's geometry axes,
        observed from the Earth frame) used to convect the wake to the next time step.

        The wake convects over the interval that ends at the next time step, so its
        apparent velocity from body rotation is evaluated with the next time step's body
        rate (the interval's end frame) rather than the current step's. The base solver
        does not model body rotation and returns a zero vector, which makes
        _apply_body_rate a no-op. The free-flight solver overrides this to return the
        next OperatingPoint's body rate, converted from the body axes (in degrees per
        second) to the first Airplane's geometry axes (in radians per second).

        :return: A (3,) ndarray of floats representing the body angular velocity (in the
            first Airplane's geometry axes, observed from the Earth frame). Its units
            are in radians per second.
        """
        zeroOmegasRad_GP1__E = np.zeros(3, dtype=float)
        zeroOmegasRad_GP1__E.flags.writeable = False
        return zeroOmegasRad_GP1__E

    def _apply_body_rate(
        self,
        stackPoints_GP1_CgP1: np.ndarray,
        stackBaseV_GP1__E: np.ndarray,
        omegasRad_GP1__E: np.ndarray | None = None,
    ) -> np.ndarray:
        """Adds the apparent velocity from body rotation (omega cross r) to a stack of
        velocities.

        The apparent velocity at a point due to body rotation is opposite the motion of
        that point, so it is the negative of the cross product of the body angular
        velocity and the point's position vector (relative to the first Airplane's CG).
        When the body angular velocity is a zero vector (as it always is for solvers
        that do not model body rotation), the base velocities are returned unchanged, so
        those solvers incur no per-point cost.

        :param stackPoints_GP1_CgP1: A (M, 3) ndarray of floats representing the points
            (in the first Airplane's geometry axes, relative to the first Airplane's CG)
            at which to evaluate the body-rotation velocity. Its units are in meters.
        :param stackBaseV_GP1__E: A (M, 3) ndarray of floats representing the velocities
            (in the first Airplane's geometry axes, observed from the Earth frame) to
            which the body-rotation velocity is added. Its units are in meters per
            second.
        :param omegasRad_GP1__E: A (3,) ndarray of floats (or None) representing the
            body angular velocity (in the first Airplane's geometry axes, observed from
            the Earth frame) to use, in radians per second. If None, the current time
            step's body rate (_currentOmegasRad_GP1__E) is used. Wake convection passes
            the next time step's rate instead. The default is None.
        :return: A (M, 3) ndarray of floats representing the base velocities plus the
            apparent velocity from body rotation (in the first Airplane's geometry axes,
            observed from the Earth frame). Its units are in meters per second.
        """
        if omegasRad_GP1__E is None:
            omegasRad_GP1__E = self._currentOmegasRad_GP1__E()
        if not np.any(omegasRad_GP1__E):
            return stackBaseV_GP1__E
        return stackBaseV_GP1__E - np.cross(omegasRad_GP1__E, stackPoints_GP1_CgP1)

    def _calculate_freestream_wing_influences(self) -> None:
        """Finds the 1D ndarray of freestream Wing influence coefficients (observed from
        the Earth frame) at the current time step.

        This method also includes the influence coefficients due to motion defined in
        Movement and, for solvers that model body rotation, due to the body angular rate
        (omega cross r), at every collocation point (observed from the Earth frame).

        :return: None
        """
        # Find the normal components of the freestream only Wing influence coefficients
        # (observed from the Earth frame) at each Panel's collocation point by taking a
        # batch dot product.
        currentStackFreestreamOnlyWingInfluences__E = np.einsum(
            "ij,j->i",
            self.stackUnitNormals_GP1,
            self._currentVInf_GP1__E,
        )

        # Get the current apparent velocities at each Panel's collocation point due to
        # any motion defined in Movement and, for solvers that model body rotation, due
        # to the body angular rate (omega cross r), in the first Airplane's geometry
        # axes, observed from the Earth frame.
        currentStackApparentV_GP1_E = self._apply_body_rate(
            self.stackCpp_GP1_CgP1,
            self._calculate_current_movement_velocities(
                self.stackCpp_GP1_CgP1, self._stackLastCpp_GP1_CgP1
            ),
        )

        # Get the current apparent-motion influence coefficients at each Panel's
        # collocation point (observed from the Earth frame) by taking a batch dot
        # product.
        currentStackApparentInfluences__E = np.einsum(
            "ij,ij->i",
            self.stackUnitNormals_GP1,
            currentStackApparentV_GP1_E,
        )

        # Calculate the total current freestream Wing influence coefficients by summing
        # the freestream-only influence coefficients and the apparent-motion influence
        # coefficients (all observed from the Earth frame).
        self._currentStackFreestreamWingInfluences__E = (
            currentStackFreestreamOnlyWingInfluences__E
            + currentStackApparentInfluences__E
        )

    def _collapsed_velocities_from_ring_vortices(
        self,
        stackP_GP1_CgP1: np.ndarray,
        stackBrrvp_GP1_CgP1: np.ndarray,
        stackFrrvp_GP1_CgP1: np.ndarray,
        stackFlrvp_GP1_CgP1: np.ndarray,
        stackBlrvp_GP1_CgP1: np.ndarray,
        strengths: np.ndarray,
        r_c0s: np.ndarray,
        singularity_counts: np.ndarray,
        ages: np.ndarray | None = None,
        nu: float = 0.0,
    ) -> np.ndarray:
        """Finds the cumulative induced velocity of a group of ring vortices at a group
        of points, with this run's kernel.

        It replaces the solver's direct calls to
        _aerodynamics_functions.collapsed_velocities_from_ring_vortices (the wake on
        Wing influences, the solution velocity, and through it the loads' velocities and
        the free wake's convection), which now all call this method. It exists so that
        one switch, set at the start of each run, chooses between the CPU's float64
        kernel and the GPU's mixed precision kernel for every one of those calls. With
        the CPU kernel, which every run uses unless a free flight problem's
        Approximations asks for kernel_precision="mixed", the results are bit for bit
        those of the direct calls.

        The parameters and the return value are those of
        _aerodynamics_functions.collapsed_velocities_from_ring_vortices.

        :param stackP_GP1_CgP1: A (N,3) ndarray of floats representing the positions of
            N points (in the first Airplane's geometry axes, relative to the first
            Airplane's CG). The units are in meters.
        :param stackBrrvp_GP1_CgP1: A (M,3) ndarray of floats representing the positions
            of M ring vortices' back right vertices (in the first Airplane's geometry
            axes, relative to the first Airplane's CG). The units are in meters.
        :param stackFrrvp_GP1_CgP1: The same for their front right vertices.
        :param stackFlrvp_GP1_CgP1: The same for their front left vertices.
        :param stackBlrvp_GP1_CgP1: The same for their back left vertices.
        :param strengths: A (M,) ndarray of floats representing the strengths of the M
            ring vortices. The units are in meters squared per second.
        :param r_c0s: A (M,4) ndarray of floats representing the initial core radii of
            the M ring vortices' legs. The units are in meters.
        :param singularity_counts: A (3,) ndarray of int64 representing the cumulative
            counts of singularity events. Counts are incremented in place.
        :param ages: None for bound ring vortices, or a (M,) ndarray of floats
            representing the wake ring vortices' ages. The units are in seconds. The
            default is None.
        :param nu: The kinematic viscosity of the fluid. The units are in meters squared
            per second. The default is 0.0.
        :return: A (N,3) ndarray of floats for the cumulative induced velocity at each
            of the N points (in the first Airplane's geometry axes, observed from the
            Earth frame). The units are in meters per second.
        """
        kernel = (
            _gpu_kernels.collapsed_velocities_from_ring_vortices_mixed
            if self._mixed_precision_kernels
            else _aerodynamics_functions.collapsed_velocities_from_ring_vortices
        )
        return kernel(
            stackP_GP1_CgP1=stackP_GP1_CgP1,
            stackBrrvp_GP1_CgP1=stackBrrvp_GP1_CgP1,
            stackFrrvp_GP1_CgP1=stackFrrvp_GP1_CgP1,
            stackFlrvp_GP1_CgP1=stackFlrvp_GP1_CgP1,
            stackBlrvp_GP1_CgP1=stackBlrvp_GP1_CgP1,
            strengths=strengths,
            r_c0s=r_c0s,
            singularity_counts=singularity_counts,
            ages=ages,
            nu=nu,
        )

    def _calculate_wake_wing_influences(self) -> None:
        """Finds the 1D ndarray of the wake Wing influence coefficients (observed from
        the Earth frame) at the current time step.

        When an image surface is defined on the OperatingPoint, the influence
        coefficients also include the contributions from image wake ring vortices
        reflected across that surface.

        If the current time step is the first time step, no wake has been shed, so this
        method will return zero for all the wake Wing influence coefficients (observed
        from the Earth frame).

        :return: None
        """
        if self._current_step > 0:
            # Get the velocities (in the first Airplane's geometry axes, observed from
            # the Earth frame) induced by the wake ring vortices at each Panel's
            # collocation point.
            singularity_counts = np.zeros(3, dtype=np.int64)
            currentStackWakeV_GP1_E = self._collapsed_velocities_from_ring_vortices(
                stackP_GP1_CgP1=self.stackCpp_GP1_CgP1,
                stackBrrvp_GP1_CgP1=self._currentStackBrwrvp_GP1_CgP1,
                stackFrrvp_GP1_CgP1=self._currentStackFrwrvp_GP1_CgP1,
                stackFlrvp_GP1_CgP1=self._currentStackFlwrvp_GP1_CgP1,
                stackBlrvp_GP1_CgP1=self._currentStackBlwrvp_GP1_CgP1,
                strengths=self._current_wake_vortex_strengths,
                r_c0s=self._current_wake_r_c0s,
                singularity_counts=singularity_counts,
                ages=self._current_wake_vortex_ages,
                nu=self.current_operating_point.nu,
            )

            # Add the image contribution if an image surface is defined.
            surfaceReflect_T_act_GP1_CgP1 = (
                self.current_operating_point.surfaceReflect_T_act_GP1_CgP1
            )
            if surfaceReflect_T_act_GP1_CgP1 is not None:
                stackReflectedCpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                    surfaceReflect_T_act_GP1_CgP1,
                    self.stackCpp_GP1_CgP1,
                    is_position=True,
                )
                currentStackImageWakeV_GP1_E = (
                    self._collapsed_velocities_from_ring_vortices(
                        stackP_GP1_CgP1=stackReflectedCpp_GP1_CgP1,
                        stackBrrvp_GP1_CgP1=self._currentStackBrwrvp_GP1_CgP1,
                        stackFrrvp_GP1_CgP1=self._currentStackFrwrvp_GP1_CgP1,
                        stackFlrvp_GP1_CgP1=self._currentStackFlwrvp_GP1_CgP1,
                        stackBlrvp_GP1_CgP1=self._currentStackBlwrvp_GP1_CgP1,
                        strengths=self._current_wake_vortex_strengths,
                        r_c0s=self._current_wake_r_c0s,
                        singularity_counts=singularity_counts,
                        ages=self._current_wake_vortex_ages,
                        nu=self.current_operating_point.nu,
                    )
                )
                currentStackWakeV_GP1_E += _transformations.apply_T_to_vectors(
                    surfaceReflect_T_act_GP1_CgP1,
                    currentStackImageWakeV_GP1_E,
                    is_position=False,
                )

            unexpected_singularity_counts = np.copy(singularity_counts)

            _functions.log_unexpected_singularity_counts(
                _logger,
                logging.INFO,
                "_calculate_wake_wing_influences",
                unexpected_singularity_counts,
            )

            # Get the current wake Wing influence coefficients (observed from the Earth
            # frame) by taking a batch dot product with each Panel's normal vector (in
            # the first Airplane's geometry axes).
            self._currentStackWakeWingInfluences__E = np.einsum(
                "ij,ij->i", currentStackWakeV_GP1_E, self.stackUnitNormals_GP1
            )

        else:
            # If this is the first time step, set all the current wake Wing influence
            # coefficients to 0.0 (observed from the Earth frame) because no wake ring
            # vortices have been shed.
            self._currentStackWakeWingInfluences__E = np.zeros(
                self.num_panels, dtype=float
            )

    def _calculate_vortex_strengths(self) -> None:
        """Solves for the strength of each Panel's bound ring vortex.

        :return: None
        """
        matrix = self._currentGridWingWingInfluences__E
        right_hand_side = (
            -self._currentStackWakeWingInfluences__E
            - self._currentStackFreestreamWingInfluences__E
        )
        if not self._reuses_lu_within_step:
            self._current_bound_vortex_strengths = np.linalg.solve(
                matrix, right_hand_side
            )
            return

        # Changed for speed: a free flight time step is solved several times, once per
        # coupling trial (and once more officially, unless the final trial is reused),
        # with matrices that differ only in the trailing edge bound ring vortices'
        # columns. So the first solve at a time step factors its matrix and keeps the
        # factorization, and the later ones refine from it (_refine_with_lu: a median of
        # 5 passes on the FAAV example, each a matrix times a vector and two triangular
        # solves), which is much cheaper than factoring again, more so at finer meshes
        # (the factoring grows as N^3, a pass as N^2). A refinement that doesn't
        # converge falls back to factoring afresh, so a solve is never less accurate
        # than a fresh one. The results differ from np.linalg.solve's at round off
        # (scipy's factorization rounds differently even for a fresh solve, about 1e-15
        # relative, and a refined solve is within about 3e-15), which free flight's
        # chaos can grow, as any change of one unit in the last place would. A system
        # the factorization can't solve cleanly (a solution that isn't finite, which an
        # exactly zero pivot or a nan in the matrix gives) goes to np.linalg.solve
        # itself, so it raises, or returns, exactly what it always did, and no
        # factorization is kept. The old code always called np.linalg.solve, as the
        # solvers above still do.

        # solution stays None unless a refinement from a kept factorization converges.
        solution = None

        # Try the kept factorization first, but only if it was made at this same time
        # step. A factorization from another time step belongs to a matrix whose
        # geometry and wake have moved on, so it is never used, even if it might
        # converge. _refine_with_lu returns None if the refinement doesn't converge
        # within _LU_REFINEMENT_MAX_PASSES or its solution isn't finite.
        if self._lu_factors is not None and self._lu_factors[0] == self._current_step:
            solution = _refine_with_lu(self._lu_factors[1], matrix, right_hand_side)

        if solution is None:
            # There is no usable factorization (this is the time step's first solve, or
            # the refinement didn't converge), so factor this matrix afresh and solve
            # with it. This is what np.linalg.solve does too (an LU factorization with
            # partial pivoting, then two triangular solves), with SciPy's rounding,
            # which differs from NumPy's by about 1e-15 relative.
            lu_and_pivots = _lu_factor_quietly(matrix)
            solution = scipy.linalg.lu_solve(
                lu_and_pivots, right_hand_side, check_finite=False
            )

            # A solution that isn't finite means the system is degenerate: an exactly
            # zero pivot (a singular matrix) divides by zero, and a nan or inf in the
            # matrix or the right hand side spreads into the solution. np.linalg.solve
            # handles such systems inconsistently (it raises for some and returns nans
            # for others, depending on LAPACK's internals), so rather than imitate it,
            # hand the system to np.linalg.solve itself, which then raises, or returns,
            # exactly what it always did. Keep no factorization from a degenerate
            # system, so a later solve at this time step factors afresh too.
            if not np.all(np.isfinite(solution)):
                self._lu_factors = None
                self._current_bound_vortex_strengths = np.linalg.solve(
                    matrix, right_hand_side
                )
                self._check_solve(None)
                return

            # Estimate the fresh factorization's condition number, for the run checks. A
            # refinement from a kept factorization converges only for a matrix close to
            # that one, so estimating each fresh factorization covers every solve.
            condition_number: float | None = None
            if self._run_check_monitor is not None:
                condition_number = _condition_number_estimate(lu_and_pivots, matrix)

            # Keep this factorization, labeled with its time step, for the time step's
            # later solves to refine from. It replaces any kept from an earlier time
            # step, or from a refinement at this time step that didn't converge.
            self._lu_factors = (self._current_step, lu_and_pivots)
        else:
            condition_number = None

        self._current_bound_vortex_strengths = solution
        self._check_solve(condition_number)

    def _check_solve(self, condition_number: float | None) -> None:
        """Applies the run checks to the solve just made, a coupling trial's or a time
        step's accepted one: keeps its time step's largest condition number, and stops
        the run if its condition number is past the stop threshold or its strengths
        aren't finite (see run_checks.RunChecks).

        It exists so a free flight run stops at the solve where its bound system breaks
        down, before the coupling carries the meaningless loads into the dynamics.

        :param condition_number: The solve's estimated condition number, or None if it
            was refined from an earlier factorization (or isn't estimated).
        :return: None
        """
        monitor = self._run_check_monitor
        if monitor is None:
            return
        step = self._current_step
        finite = bool(np.all(np.isfinite(self._current_bound_vortex_strengths)))
        if condition_number is not None:
            self._step_condition_numbers[step] = max(
                condition_number, self._step_condition_numbers.get(step, 0.0)
            )
        # The strength growth is checked on each time step's accepted solve only (see
        # run_checks.RunChecks), in the run loop.
        monitor.check_solve(step, condition_number, None, finite, self._flight_state)

    def _flight_state(self) -> str:
        """Returns a description of the flight state being solved, for the run checks'
        messages.

        :return: The description.
        """
        point = self._operating_point_at(self._current_step)
        return run_checks.flight_state_text(
            point.vCg__E,
            point.alpha,
            point.beta,
            point.angles_E_to_BP1_izyx,
            point.omegas_BP1__E,
        )

    def calculate_solution_velocity(
        self,
        stackP_GP1_CgP1: np.ndarray | Sequence[Sequence[float | int]],
        bound_singularity_counts: np.ndarray | None = None,
        wake_singularity_counts: np.ndarray | None = None,
    ) -> np.ndarray:
        """Finds the fluid velocity (in the first Airplane's geometry axes, observed
        from the Earth frame) at one or more points (in the first Airplane's geometry
        axes, relative to the first Airplane's CG) due to the freestream velocity and
        the induced velocity from every ring vortex.

        When an image surface is defined on the OperatingPoint, the returned velocity
        also includes the induced velocity from image bound and wake ring vortices
        reflected across that surface.

        This method assumes that the correct strengths for the ring vortices have
        already been calculated and set.

        This method also does not include the velocity due to the Movement's motion at
        any of the points provided, as it has no way of knowing if any of the points lie
        on panels.

        :param stackP_GP1_CgP1: An array-like object of numbers (int or float) with
            shape (N,3) representing the positions of the evaluation points (in the
            first Airplane's geometry axes, relative to the first Airplane's CG). Can be
            a tuple, list, or ndarray. Values are converted to floats internally. The
            units are in meters.
        :param bound_singularity_counts: An optional (3,) ndarray of int64 for
            accumulating singularity event counts from bound ring vortices. If None,
            counts are discarded.
        :param wake_singularity_counts: An optional (3,) ndarray of int64 for
            accumulating singularity event counts from wake ring vortices. If None,
            counts are discarded.
        :return: A (N,3) ndarray of floats representing the velocity (in the first
            Airplane's geometry axes, observed from the Earth frame) at each evaluation
            point due to the summed effects of the freestream velocity and the induced
            velocity from every ring vortex. The units are in meters per second.
        """
        return cast(
            np.ndarray,
            self._calculate_induced_velocity(
                stackP_GP1_CgP1,
                bound_singularity_counts,
                wake_singularity_counts,
            )
            + self._currentVInf_GP1__E,
        )

    def _calculate_induced_velocity(
        self,
        stackP_GP1_CgP1: np.ndarray | Sequence[Sequence[float | int]],
        bound_singularity_counts: np.ndarray | None = None,
        wake_singularity_counts: np.ndarray | None = None,
    ) -> np.ndarray:
        """Finds the induced velocity (in the first Airplane's geometry axes, observed
        from the Earth frame) at one or more points (in the first Airplane's geometry
        axes, relative to the first Airplane's CG) due to every ring vortex, excluding
        the freestream velocity.

        When an image surface is defined on the OperatingPoint, the returned velocity
        also includes the induced velocity from image bound and wake ring vortices
        reflected across that surface.

        This is the induced part of calculate_solution_velocity, which adds the current
        time step's freestream velocity to this result. Wake convection calls this
        method directly so that it can add the next time step's freestream instead.

        This method assumes that the correct strengths for the ring vortices have
        already been calculated and set.

        This method also does not include the velocity due to the Movement's motion at
        any of the points provided, as it has no way of knowing if any of the points lie
        on panels.

        :param stackP_GP1_CgP1: An array-like object of numbers (int or float) with
            shape (N,3) representing the positions of the evaluation points (in the
            first Airplane's geometry axes, relative to the first Airplane's CG). Can be
            a tuple, list, or ndarray. Values are converted to floats internally. The
            units are in meters.
        :param bound_singularity_counts: An optional (3,) ndarray of int64 for
            accumulating singularity event counts from bound ring vortices. If None,
            counts are discarded.
        :param wake_singularity_counts: An optional (3,) ndarray of int64 for
            accumulating singularity event counts from wake ring vortices. If None,
            counts are discarded.
        :return: A (N,3) ndarray of floats representing the induced velocity (in the
            first Airplane's geometry axes, observed from the Earth frame) at each
            evaluation point due to every ring vortex (and its image, when an image
            surface is defined). The units are in meters per second.
        """
        stackP_GP1_CgP1 = (
            _parameter_validation.arrayLike_of_threeD_number_vectorLikes_return_float(
                stackP_GP1_CgP1, "stackP_GP1_CgP1"
            )
        )

        if bound_singularity_counts is None:
            bound_singularity_counts = np.zeros(3, dtype=np.int64)
        if wake_singularity_counts is None:
            wake_singularity_counts = np.zeros(3, dtype=np.int64)

        stackBoundRingVInd_GP1_E = self._collapsed_velocities_from_ring_vortices(
            stackP_GP1_CgP1=stackP_GP1_CgP1,
            stackBrrvp_GP1_CgP1=self.stackBrbrvp_GP1_CgP1,
            stackFrrvp_GP1_CgP1=self.stackFrbrvp_GP1_CgP1,
            stackFlrvp_GP1_CgP1=self.stackFlbrvp_GP1_CgP1,
            stackBlrvp_GP1_CgP1=self.stackBlbrvp_GP1_CgP1,
            strengths=self._current_bound_vortex_strengths,
            r_c0s=self._current_bound_r_c0s,
            singularity_counts=bound_singularity_counts,
            ages=None,
            nu=self.current_operating_point.nu,
        )
        stackWakeRingVInd_GP1_E = self._collapsed_velocities_from_ring_vortices(
            stackP_GP1_CgP1=stackP_GP1_CgP1,
            stackBrrvp_GP1_CgP1=self._currentStackBrwrvp_GP1_CgP1,
            stackFrrvp_GP1_CgP1=self._currentStackFrwrvp_GP1_CgP1,
            stackFlrvp_GP1_CgP1=self._currentStackFlwrvp_GP1_CgP1,
            stackBlrvp_GP1_CgP1=self._currentStackBlwrvp_GP1_CgP1,
            strengths=self._current_wake_vortex_strengths,
            r_c0s=self._current_wake_r_c0s,
            singularity_counts=wake_singularity_counts,
            ages=self._current_wake_vortex_ages,
            nu=self.current_operating_point.nu,
        )

        # Add the image contributions if an image surface is defined.
        surfaceReflect_T_act_GP1_CgP1 = (
            self.current_operating_point.surfaceReflect_T_act_GP1_CgP1
        )
        if surfaceReflect_T_act_GP1_CgP1 is not None:
            stackReflectedP_GP1_CgP1 = _transformations.apply_T_to_vectors(
                surfaceReflect_T_act_GP1_CgP1,
                stackP_GP1_CgP1,
                is_position=True,
            )
            stackImageBoundRingVInd_GP1_E = (
                self._collapsed_velocities_from_ring_vortices(
                    stackP_GP1_CgP1=stackReflectedP_GP1_CgP1,
                    stackBrrvp_GP1_CgP1=self.stackBrbrvp_GP1_CgP1,
                    stackFrrvp_GP1_CgP1=self.stackFrbrvp_GP1_CgP1,
                    stackFlrvp_GP1_CgP1=self.stackFlbrvp_GP1_CgP1,
                    stackBlrvp_GP1_CgP1=self.stackBlbrvp_GP1_CgP1,
                    strengths=self._current_bound_vortex_strengths,
                    r_c0s=self._current_bound_r_c0s,
                    singularity_counts=bound_singularity_counts,
                    ages=None,
                    nu=self.current_operating_point.nu,
                )
            )
            stackBoundRingVInd_GP1_E += _transformations.apply_T_to_vectors(
                surfaceReflect_T_act_GP1_CgP1,
                stackImageBoundRingVInd_GP1_E,
                is_position=False,
            )
            stackImageWakeRingVInd_GP1_E = (
                self._collapsed_velocities_from_ring_vortices(
                    stackP_GP1_CgP1=stackReflectedP_GP1_CgP1,
                    stackBrrvp_GP1_CgP1=self._currentStackBrwrvp_GP1_CgP1,
                    stackFrrvp_GP1_CgP1=self._currentStackFrwrvp_GP1_CgP1,
                    stackFlrvp_GP1_CgP1=self._currentStackFlwrvp_GP1_CgP1,
                    stackBlrvp_GP1_CgP1=self._currentStackBlwrvp_GP1_CgP1,
                    strengths=self._current_wake_vortex_strengths,
                    r_c0s=self._current_wake_r_c0s,
                    singularity_counts=wake_singularity_counts,
                    ages=self._current_wake_vortex_ages,
                    nu=self.current_operating_point.nu,
                )
            )
            stackWakeRingVInd_GP1_E += _transformations.apply_T_to_vectors(
                surfaceReflect_T_act_GP1_CgP1,
                stackImageWakeRingVInd_GP1_E,
                is_position=False,
            )

        return cast(
            np.ndarray,
            stackBoundRingVInd_GP1_E + stackWakeRingVInd_GP1_E,
        )

    def _calculate_loads(self) -> None:
        """Dispatches to the appropriate load calculation method.

        :return: None
        """
        if self._force_method == "joukowski":
            self._calculate_loads_joukowski()
        else:
            self._calculate_loads_katz()

    def _calculate_loads_joukowski(self) -> None:
        """Calculates forces using the Kutta Joukowski theorem.

        Calculates the forces (in the first Airplane's geometry axes) and moments (in
        the first Airplane's geometry axes, relative to the first Airplane's CG) on
        every Panel at the current time step using the Kutta Joukowski theorem applied
        to each RingVortex leg.

        This method assumes that the correct strengths for the ring vortices have
        already been calculated and set.

        This method used to accidentally double-count the load on each Panel due to the
        left and right line vortex legs. Additionally, it didn't include contributions
        to the load on each Panel from their back line vortex legs. Thankfully, these
        issues only introduced small errors in most typical simulations. They have both
        now been fixed by (1) using a 1/2 factor for each "effective" vortex strength
        shared between two Panels, and (2) including the effects each Panel's back line
        vortex with its own effective strength.

        After finding the loads on every Panel, this method passes them to
        _process_panel_loads_hook, whose base implementation hands them to
        process_solver_loads, which finds and sets each Airplane's total loads and their
        coefficients, including the total moments in the Airplane's geometry axes and in
        wind axes, both relative to the Airplane's CG.

        :return: None
        """
        # Changed for the arrays rewrite: the effective line vortex strengths used to be
        # found here by walking every Panel for its edge flags. The object path still
        # does that, in _effective_line_vortex_strengths_from_panels, unchanged. The
        # array path finds them from the LayoutPlan's neighbors and edge flags.
        if self._use_arrays:
            assert self._layout_plan is not None
            (
                effective_right_line_vortex_strengths,
                effective_front_line_vortex_strengths,
                effective_left_line_vortex_strengths,
                effective_back_line_vortex_strengths,
            ) = _loads_arrays.effective_line_vortex_strengths(
                self._layout_plan,
                self._current_bound_vortex_strengths,
                self._last_bound_vortex_strengths,
                self._current_step,
            )
        else:
            (
                effective_right_line_vortex_strengths,
                effective_front_line_vortex_strengths,
                effective_left_line_vortex_strengths,
                effective_back_line_vortex_strengths,
            ) = self._effective_line_vortex_strengths_from_panels()

        # Calculate the velocity (in the first Airplane's geometry axes, observed from
        # the Earth frame) at the center of every Panels' ring vortex's right line
        # vortex, front line vortex, left line vortex, and back line vortex. For solvers
        # that model body rotation, this also includes the body angular rate (omega
        # cross r) at each leg center.
        bound_singularity_counts = np.zeros(3, dtype=np.int64)
        wake_singularity_counts = np.zeros(3, dtype=np.int64)

        # Changed for speed: the four leg center stacks used to be passed to
        # calculate_solution_velocity in four separate calls (the commented out block
        # below), each evaluating every bound and wake ring vortex at its points.
        # Neighboring ring vortices share legs (a Panel's right leg is the left leg of
        # the Panel to its right, and its back leg is the front leg of the Panel behind
        # it), so about 40% of these points appear twice, with exactly the same
        # coordinates. The Biot-Savart kernel computes each point's velocity on its own,
        # summing the vortices in a fixed order that doesn't depend on the other points,
        # so a repeated point always gets exactly the same velocity. The four stacks are
        # therefore evaluated together, once per distinct point, and each result is
        # copied back to every leg that uses that point. The results are bit-identical
        # to the four separate calls. The front, left, and back legs followed the same
        # pattern as the right leg below, with their own stacks.
        # octowrap: off
        # stackVelocityRightLineVortexCenters_GP1__E = self._apply_body_rate(
        #     self.stackCblvpr_GP1_CgP1,
        #     self.calculate_solution_velocity(
        #         stackP_GP1_CgP1=self.stackCblvpr_GP1_CgP1,
        #         bound_singularity_counts=bound_singularity_counts,
        #         wake_singularity_counts=wake_singularity_counts,
        #     )
        #     + self._calculate_current_movement_velocities(
        #         self.stackCblvpr_GP1_CgP1, self._lastStackCblvpr_GP1_CgP1
        #     ),
        # )
        # octowrap: on

        # Stack the four legs' center points in the order right, front, left, back, so
        # each leg's points are one contiguous block of num_panels rows.
        num_panels = self.num_panels
        stackAllLegCenters_GP1_CgP1 = np.concatenate(
            (
                self.stackCblvpr_GP1_CgP1,
                self.stackCblvpf_GP1_CgP1,
                self.stackCblvpl_GP1_CgP1,
                self.stackCblvpb_GP1_CgP1,
            )
        )

        # Find the distinct points. Each point's three coordinates are viewed as one
        # block of raw bytes, so only points whose coordinates are equal bit for bit
        # (including the sign of any zero) are merged. unique_indices picks one copy of
        # each distinct point, and inverse_indices maps every leg center back to it.
        legCenterKeys = (
            np.ascontiguousarray(stackAllLegCenters_GP1_CgP1)
            .view(np.dtype((np.void, 3 * stackAllLegCenters_GP1_CgP1.itemsize)))
            .ravel()
        )
        _, unique_indices, inverse_indices = np.unique(
            legCenterKeys, return_index=True, return_inverse=True
        )

        # Evaluate the induced velocity plus the freestream once at each distinct point,
        # then copy it back to every leg center. The singularity counts now count a
        # shared point once instead of twice. They only feed the log messages below, and
        # leg centers are midpoints rather than vortex vertices, so they are normally
        # zero.
        stackUniqueLegCenterVelocities_GP1__E = self.calculate_solution_velocity(
            stackP_GP1_CgP1=stackAllLegCenters_GP1_CgP1[unique_indices],
            bound_singularity_counts=bound_singularity_counts,
            wake_singularity_counts=wake_singularity_counts,
        )
        stackAllLegCenterVelocities_GP1__E = stackUniqueLegCenterVelocities_GP1__E[
            inverse_indices.ravel()
        ]

        # Add each leg's movement velocity and body rate exactly as before, so every
        # addition keeps its original operands and order.
        stackVelocityRightLineVortexCenters_GP1__E = self._apply_body_rate(
            self.stackCblvpr_GP1_CgP1,
            stackAllLegCenterVelocities_GP1__E[0:num_panels]
            + self._calculate_current_movement_velocities(
                self.stackCblvpr_GP1_CgP1, self._lastStackCblvpr_GP1_CgP1
            ),
        )
        stackVelocityFrontLineVortexCenters_GP1__E = self._apply_body_rate(
            self.stackCblvpf_GP1_CgP1,
            stackAllLegCenterVelocities_GP1__E[num_panels : 2 * num_panels]
            + self._calculate_current_movement_velocities(
                self.stackCblvpf_GP1_CgP1, self._lastStackCblvpf_GP1_CgP1
            ),
        )
        stackVelocityLeftLineVortexCenters_GP1__E = self._apply_body_rate(
            self.stackCblvpl_GP1_CgP1,
            stackAllLegCenterVelocities_GP1__E[2 * num_panels : 3 * num_panels]
            + self._calculate_current_movement_velocities(
                self.stackCblvpl_GP1_CgP1, self._lastStackCblvpl_GP1_CgP1
            ),
        )
        stackVelocityBackLineVortexCenters_GP1__E = self._apply_body_rate(
            self.stackCblvpb_GP1_CgP1,
            stackAllLegCenterVelocities_GP1__E[3 * num_panels : 4 * num_panels]
            + self._calculate_current_movement_velocities(
                self.stackCblvpb_GP1_CgP1, self._lastStackCblvpb_GP1_CgP1
            ),
        )

        _functions.log_unexpected_singularity_counts(
            _logger,
            logging.ERROR,
            "_calculate_loads (bound)",
            bound_singularity_counts,
        )
        _functions.log_unexpected_singularity_counts(
            _logger,
            logging.INFO,
            "_calculate_loads (wake)",
            wake_singularity_counts,
        )

        # Using the effective line vortex strengths and the Kutta-Joukowski theorem,
        # find the forces (in the first Airplane's geometry axes) on the Panels' ring
        # vortex's right line vortex, front line vortex, left line vortex, and back line
        # vortex using the effective vortex strengths.
        rightLegForces_GP1 = (
            self.current_operating_point.rho
            * np.expand_dims(effective_right_line_vortex_strengths, axis=1)
            * _functions.numba_1d_explicit_cross(
                stackVelocityRightLineVortexCenters_GP1__E, self.stackRbrv_GP1
            )
        )
        frontLegForces_GP1 = (
            self.current_operating_point.rho
            * np.expand_dims(effective_front_line_vortex_strengths, axis=1)
            * _functions.numba_1d_explicit_cross(
                stackVelocityFrontLineVortexCenters_GP1__E, self.stackFbrv_GP1
            )
        )
        leftLegForces_GP1 = (
            self.current_operating_point.rho
            * np.expand_dims(effective_left_line_vortex_strengths, axis=1)
            * _functions.numba_1d_explicit_cross(
                stackVelocityLeftLineVortexCenters_GP1__E, self.stackLbrv_GP1
            )
        )
        backLegForces_GP1 = (
            self.current_operating_point.rho
            * np.expand_dims(effective_back_line_vortex_strengths, axis=1)
            * np.cross(
                stackVelocityBackLineVortexCenters_GP1__E,
                self.stackBbrv_GP1,
                axis=-1,
            )
        )

        # The unsteady force calculation below includes a negative sign to account for a
        # sign convention mismatch between Ptera Software and the reference literature.
        # Ptera Software defines ring vortices with counter-clockwise (CCW) vertex
        # ordering, while the references use clockwise (CW) ordering. Both define panel
        # normals as pointing upward. This convention difference only affects the
        # unsteady force term because it depends on both vortex strength and the normal
        # vector. When converting from CCW to CW, the strength changes sign but the
        # normal vector does not, requiring a sign correction. In contrast, steady
        # Kutta-Joukowski forces depend on the strength and the line vortex vectors.
        # Both have flipped signs, causing the negatives to cancel. See issue #27:
        # https://github.com/camUrban/PteraSoftware/issues/27

        # Calculate the unsteady component of the force on each Panel (in geometry
        # axes), which is derived from the unsteady Bernoulli equation.
        unsteady_forces_GP1 = -(
            self.current_operating_point.rho
            * np.expand_dims(
                (
                    self._current_bound_vortex_strengths
                    - self._last_bound_vortex_strengths
                ),
                axis=1,
            )
            * np.expand_dims(self.panel_areas, axis=1)
            * self.stackUnitNormals_GP1
            / self.delta_time
        )

        forces_GP1 = (
            rightLegForces_GP1
            + frontLegForces_GP1
            + leftLegForces_GP1
            + backLegForces_GP1
            + unsteady_forces_GP1
        )

        # Find the moments (in the first Airplane's geometry axes, relative to the first
        # Airplane's CG) on the Panels' ring vortex's right line vortex, front line
        # vortex, left line vortex, and back line vortex.
        rightLegMoments_GP1_CgP1 = _functions.numba_1d_explicit_cross(
            self.stackCblvpr_GP1_CgP1, rightLegForces_GP1
        )
        frontLegMoments_GP1_CgP1 = _functions.numba_1d_explicit_cross(
            self.stackCblvpf_GP1_CgP1, frontLegForces_GP1
        )
        leftLegMoments_GP1_CgP1 = _functions.numba_1d_explicit_cross(
            self.stackCblvpl_GP1_CgP1, leftLegForces_GP1
        )
        backLegMoments_GP1_CgP1 = _functions.numba_1d_explicit_cross(
            self.stackCblvpb_GP1_CgP1, backLegForces_GP1
        )

        # The unsteady moment is calculated at the collocation point because the
        # unsteady force acts on the bound ring vortex, whose center is at the
        # collocation point, not at the Panel's centroid.

        # Find the moments (in the first Airplane's geometry axes, relative to the first
        # Airplane's CG) due to the unsteady component of the force on each Panel.
        unsteady_moments_GP1_CgP1 = _functions.numba_1d_explicit_cross(
            self.stackCpp_GP1_CgP1, unsteady_forces_GP1
        )

        moments_GP1_CgP1 = (
            rightLegMoments_GP1_CgP1
            + frontLegMoments_GP1_CgP1
            + leftLegMoments_GP1_CgP1
            + backLegMoments_GP1_CgP1
            + unsteady_moments_GP1_CgP1
        )

        self._process_panel_loads_hook(forces_GP1, moments_GP1_CgP1)

    def _effective_line_vortex_strengths_from_panels(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Finds the effective strengths of every Panel's ring vortex's right, front,
        left, and back line vortices by walking the Panels, on the object path.

        It exists because the Kutta-Joukowski loads used to find these strengths inline.
        That Panel walk was moved here, unchanged, so the array path can call
        _loads_arrays.effective_line_vortex_strengths instead, and the tests can compare
        the two.

        This is _calculate_loads_joukowski's Panel loop, moved here unchanged for the
        arrays rewrite.

        :return: Four (num_panels,) ndarrays of floats representing the right, front,
            left, and back line vortices' effective strengths. The units are in meters
            squared per second.
        """
        # Initialize a variable to hold the global Panel position as we iterate through
        # them.
        global_panel_position = 0

        # Initialize three 1D ndarrays to hold the effective strength of the Panels'
        # ring vortices' line vortices.
        effective_right_line_vortex_strengths = np.zeros(self.num_panels, dtype=float)
        effective_front_line_vortex_strengths = np.zeros(self.num_panels, dtype=float)
        effective_left_line_vortex_strengths = np.zeros(self.num_panels, dtype=float)
        effective_back_line_vortex_strengths = np.zeros(self.num_panels, dtype=float)

        # Iterate through the Airplanes' Wings. Within a Wing, Panels are laid out in
        # row major (chordwise outer, spanwise inner) order, so neighboring Panel
        # strengths can be found at fixed offsets from the current global Panel
        # position: +1 right, -1 left, +num_spanwise_panels back, -num_spanwise_panels
        # front.
        for airplane in self.current_airplanes:
            for wing in airplane.wings:
                _panels = wing.panels
                assert _panels is not None

                num_spanwise = wing.num_spanwise_panels
                assert num_spanwise is not None

                # Convert this Wing's 2D ndarray of Panels into a 1D ndarray.
                panels = np.ravel(_panels)

                # Iterate through this Wing's 1D ndarray of Panels.
                panel: _panel.Panel
                for panel in panels:
                    this_strength = self._current_bound_vortex_strengths[
                        global_panel_position
                    ]

                    if panel.is_right_edge:
                        effective_right_line_vortex_strengths[global_panel_position] = (
                            this_strength
                        )
                    else:
                        # Set the effective right line vortex strength to 1 / 2 the
                        # difference between this Panel's bound ring vortex strength and
                        # that of the Panel to the right.
                        effective_right_line_vortex_strengths[global_panel_position] = (
                            this_strength
                            - self._current_bound_vortex_strengths[
                                global_panel_position + 1
                            ]
                        ) / 2

                    if panel.is_leading_edge:
                        effective_front_line_vortex_strengths[global_panel_position] = (
                            this_strength
                        )
                    else:
                        # Set the effective front line vortex strength to 1 / 2 the
                        # difference between this Panel's bound ring vortex strength and
                        # that of the Panel in front of it.
                        effective_front_line_vortex_strengths[global_panel_position] = (
                            this_strength
                            - self._current_bound_vortex_strengths[
                                global_panel_position - num_spanwise
                            ]
                        ) / 2

                    if panel.is_left_edge:
                        effective_left_line_vortex_strengths[global_panel_position] = (
                            this_strength
                        )
                    else:
                        # Set the effective left line vortex strength to 1 / 2 the
                        # difference between this Panel's bound ring vortex strength and
                        # that of the Panel to the left.
                        effective_left_line_vortex_strengths[global_panel_position] = (
                            this_strength
                            - self._current_bound_vortex_strengths[
                                global_panel_position - 1
                            ]
                        ) / 2

                    if panel.is_trailing_edge:
                        if self._current_step == 0:
                            # No wake ring vortex exists yet to cancel out this Panel's
                            # back line vortex contribution, so the effective back
                            # strength is the full ring vortex strength.
                            effective_back_line_vortex_strengths[
                                global_panel_position
                            ] = this_strength
                        else:
                            # The Panel's back line vortex is partially canceled by the
                            # front line vortex of the wake ring vortex immediately to
                            # its rear. That wake ring vortex carries the strength this
                            # Panel's bound ring vortex had last time step, so the
                            # effective back strength is the difference between this
                            # step and the last.
                            effective_back_line_vortex_strengths[
                                global_panel_position
                            ] = (
                                this_strength
                                - self._last_bound_vortex_strengths[
                                    global_panel_position
                                ]
                            )
                    else:
                        # Set the effective back line vortex strength to 1 / 2 the
                        # difference between this Panel's bound ring vortex strength and
                        # that of the Panel to the back.
                        effective_back_line_vortex_strengths[global_panel_position] = (
                            this_strength
                            - self._current_bound_vortex_strengths[
                                global_panel_position + num_spanwise
                            ]
                        ) / 2

                    global_panel_position += 1

        return (
            effective_right_line_vortex_strengths,
            effective_front_line_vortex_strengths,
            effective_left_line_vortex_strengths,
            effective_back_line_vortex_strengths,
        )

    def _process_panel_loads_hook(
        self,
        forces_GP1: np.ndarray,
        moments_GP1_CgP1: np.ndarray,
    ) -> None:
        """A hook method for processing the per Panel loads a load calculation method
        has found.

        The base implementation passes the loads to process_solver_loads, which finds
        and sets each Airplane's total loads and their coefficients. A child class can
        override this method to derive additional load products from the per Panel
        totals before calling the base implementation. Every load calculation method
        ends by calling this hook, so an override applies regardless of the force
        method.

        :param forces_GP1: A (N,3) ndarray of floats representing the forces (in the
            first Airplane's geometry axes) on every Panel at the current time step. The
            units are in Newtons.
        :param moments_GP1_CgP1: A (N,3) ndarray of floats representing the moments (in
            the first Airplane's geometry axes, relative to the first Airplane's CG) on
            every Panel at the current time step. The units are in Newton-meters.
        :return: None
        """
        # Changed for the arrays rewrite: the array path finds every load as arrays and
        # keeps them. The run loop keeps each time step's official loads, which are
        # written onto the Panels and Airplanes when the run ends (step 7 of the arrays
        # rewrite), so no objects are read or written here. Each Airplane's CG is read
        # from the time step's geometry (a formation's Airplanes can move), and the
        # reference dimensions, which are fixed for the run, from the first time step's
        # Airplanes.
        if self._use_arrays:
            assert self._layout_plan is not None
            assert self._first_airplanes is not None
            assert self._step_geometries is not None
            # Changed for M2 of the arrays rewrite: the CGs used to be read from the
            # first time step's Airplanes ([airplane.Cg_GP1_CgP1 for airplane in
            # self._first_airplanes]), which is only right for the first Airplane.
            self._current_step_loads = _loads_arrays.step_loads(
                self._layout_plan,
                forces_GP1,
                moments_GP1_CgP1,
                self.current_operating_point.T_pas_GP1_CgP1_to_W_CgP1,
                self.current_operating_point.qInf__E,
                list(
                    self._step_geometries[self._current_step].stackAirplaneCg_GP1_CgP1
                ),
                [
                    (airplane.s_ref, airplane.c_ref, airplane.b_ref)
                    for airplane in self._first_airplanes
                ],
            )
            return

        _functions.process_solver_loads(self, forces_GP1, moments_GP1_CgP1)

    def _calculate_wake_grid_induced_velocities(
        self,
        bound_singularity_counts: np.ndarray,
        wake_singularity_counts: np.ndarray,
    ) -> list[list[np.ndarray]]:
        """Calculates the induced velocity at each Wing's aged wake ring vortex point
        grid.

        This is the induced (Biot-Savart) part of the wake transport velocity that ages
        the existing wake over the interval ending at the next time step. It reads only
        the current time step's bound geometry, bound strengths, and wake, so it is
        independent of the next time step's body state. The base solver calls it inline
        once per step; a strongly coupled free-flight sub-iteration instead precomputes
        it once per step and reuses it across trials, adding the next step's freestream
        and body rate (the iterate-dependent frame part) per trial in
        _populate_next_airplanes_wake_vortex_points.

        Only the aged grid present past the first time step is handled here. The first
        step's single shed row is built directly in
        _populate_next_airplanes_wake_vortex_points, and a prescribed wake convects with
        the freestream alone and never calls this method.

        :param bound_singularity_counts: A (3,) ndarray of int64 for accumulating
            singularity event counts from bound ring vortices.
        :param wake_singularity_counts: A (3,) ndarray of int64 for accumulating
            singularity event counts from wake ring vortices.
        :return: A list, indexed [airplane_id][wing_id], of (N, 3) ndarrays of floats.
            Each holds the induced velocity (the tag stackVIndGridWrvp_GP1__E: in the
            first Airplane's geometry axes, observed from the Earth frame) at that
            Wing's aged wake ring vortex point grid, with N the number of points in the
            grid. Its units are in meters per second.
        """
        stackVIndGridWrvp_GP1__E: list[list[np.ndarray]] = []

        # Changed for the arrays rewrite: the array path reads the current wake grids
        # from the solver's store rather than from the Wings, in the same order, and
        # groups the results by Airplane in the same way.
        if self._use_arrays:
            assert self._wake_grids is not None
            assert self._first_airplanes is not None
            currentGridsWrvp_GP1_CgP1 = self._wake_grids[self._current_step]
            wing_id = 0
            for this_airplane in self._first_airplanes:
                thisAirplaneStackVIndGridWrvp_GP1__E: list[np.ndarray] = []
                for _ in this_airplane.wings:
                    thisAirplaneStackVIndGridWrvp_GP1__E.append(
                        self._calculate_induced_velocity(
                            currentGridsWrvp_GP1_CgP1[wing_id].reshape(-1, 3),
                            bound_singularity_counts=bound_singularity_counts,
                            wake_singularity_counts=wake_singularity_counts,
                        )
                    )
                    wing_id += 1
                stackVIndGridWrvp_GP1__E.append(thisAirplaneStackVIndGridWrvp_GP1__E)
            return stackVIndGridWrvp_GP1__E

        # Iterate through the current time step's Airplanes and Wings, matching the
        # [airplane_id][wing_id] indexing used by
        # _populate_next_airplanes_wake_vortex_points.
        for this_airplane in self.current_airplanes:
            airplaneStackVIndGridWrvp_GP1__E: list[np.ndarray] = []

            for this_wing in this_airplane.wings:
                _thisGridWrvp_GP1_CgP1 = this_wing.gridWrvp_GP1_CgP1
                assert _thisGridWrvp_GP1_CgP1 is not None

                # Evaluate the induced velocity at the aged grid's points. These are the
                # current step's wake ring vortex points, which the next step's grid is
                # a copy of, so this matches the points the assembly advects.
                stackGridWrvp_GP1_CgP1 = _thisGridWrvp_GP1_CgP1.reshape(-1, 3)
                airplaneStackVIndGridWrvp_GP1__E.append(
                    self._calculate_induced_velocity(
                        stackGridWrvp_GP1_CgP1,
                        bound_singularity_counts=bound_singularity_counts,
                        wake_singularity_counts=wake_singularity_counts,
                    )
                )

            stackVIndGridWrvp_GP1__E.append(airplaneStackVIndGridWrvp_GP1__E)

        return stackVIndGridWrvp_GP1__E

    def _calculate_loads_katz(self) -> None:
        """Calculates forces using Katz pressure integration with induced drag
        correction.

        Implements Lambert (2015) Eq. 2.13 to 2.16, which extend Katz and Plotkin's
        method to handle complex kinematics by defining lift and drag relative to local
        Panel velocities. This corrects the overestimated induced drag from the original
        pressure projection method by properly accounting for leading edge suction.

        **Citation:**

        Equations adapted from: "Modeling of aerodynamic forces in flapping flight with
        the Unsteady Vortex Lattice Method"

        Author: Thomas Lambert

        :return: None
        """
        rho = self.current_operating_point.rho

        # Calculate the average bound vorticity densities.
        chordwise_vorticity_densities = self._calculate_chordwise_vorticity_densities()
        spanwise_vorticity_densities = self._calculate_spanwise_vorticity_densities()

        # Calculate the apparent velocity due to prescribed motion at each Panel's
        # collocation point.
        stackMovementVelocityCpp_GP1__E = self._calculate_current_movement_velocities(
            self.stackCpp_GP1_CgP1, self._stackLastCpp_GP1_CgP1
        )

        # Calculate the velocity at the Panel collocation points, which feeds the
        # quasi-steady terms of delta_p below. It includes the bound ring vortices'
        # induced velocities, intentionally deviating from Katz and Plotkin Eq. 13.150
        # and Lambert Eq. 2.13, which use only the kinematic and wake velocities. The
        # circulation gradient factors in delta_p represent the tangential velocity jump
        # across the surface, so the velocity dotted with them should be the mean flow
        # past the surface, and on nonplanar geometry the bound vorticity contributes to
        # that mean. For a planar wing, the bound legs induce no tangential velocity at
        # the collocation points, and the two forms agree exactly.
        bound_singularity_counts = np.zeros(3, dtype=np.int64)
        wake_singularity_counts = np.zeros(3, dtype=np.int64)
        stackVelocityCpp_GP1__E = (
            self.calculate_solution_velocity(
                stackP_GP1_CgP1=self.stackCpp_GP1_CgP1,
                bound_singularity_counts=bound_singularity_counts,
                wake_singularity_counts=wake_singularity_counts,
            )
            + stackMovementVelocityCpp_GP1__E
        )

        # Calculate the chordwise velocity component.
        chordwiseVelocityComponents__E = np.einsum(
            "ij,ij->i", stackVelocityCpp_GP1__E, self._stackChordwiseTangents_GP1
        )

        # Calculate the spanwise velocity component.
        spanwiseVelocityComponents__E = np.einsum(
            "ij,ij->i", stackVelocityCpp_GP1__E, self._stackSpanwiseTangents_GP1
        )

        # Calculate the time derivatives of the vortex strengths.
        d_gamma_dt = (
            self._current_bound_vortex_strengths - self._last_bound_vortex_strengths
        ) / self.delta_time

        # Compute the chordwise and spanwise pressure terms.
        chord_term = chordwiseVelocityComponents__E * chordwise_vorticity_densities
        span_term = spanwiseVelocityComponents__E * spanwise_vorticity_densities

        # Calculate the pressure difference across each Panel using Katz and Plotkin Eq.
        # 13.150. The unsteady term is subtracted instead of added to account for a sign
        # convention mismatch between Ptera Software and the reference literature. Ptera
        # Software defines ring vortices with counter-clockwise (CCW) vertex ordering,
        # while Katz and Plotkin use clockwise (CW) ordering. This affects the unsteady
        # term because pressure acts in the direction of the Panel normal, and the time
        # derivative of vorticity has the opposite sign under CCW vs. CW conventions.
        # See the similar correction in _calculate_loads_joukowski() and issue #27:
        # https://github.com/camUrban/PteraSoftware/issues/27
        delta_p = rho * (chord_term + span_term - d_gamma_dt)

        # === Induced Drag Correction (Lambert 2015, Eq. 2.13 to 2.16) ===

        # Build the decomposition's flow directions from the kinematic velocity (the
        # freestream plus any apparent velocity due to prescribed motion, excluding
        # induced velocities), matching Lambert's U_hat^m.
        stackKinematicVelocityCpp_GP1__E = (
            self._currentVInf_GP1__E + stackMovementVelocityCpp_GP1__E
        )
        (
            stackFlowUnitVectors_GP1,
            stackLiftDirections_GP1,
            stackSinLocalAlphas,
        ) = self._calculate_local_flow_directions(stackKinematicVelocityCpp_GP1__E)

        # cos(alpha) = |P_U_hat * n_hat| (magnitude of lift direction vector).
        stackCosLocalAlphas = np.linalg.norm(stackLiftDirections_GP1, axis=1)
        # Prevent division by zero.
        stackCosLocalAlphas = np.maximum(stackCosLocalAlphas, 1e-10)

        # Normalize the lift directions to unit vectors. This intentionally diverges
        # from the literal text of Lambert Eq. 2.15 and 2.16, which uses the
        # non-normalized projection P_U_hat * n_hat (whose magnitude is cos(alpha)) as
        # the lift direction. Combining that with the cos(alpha) already in Eq. 2.14's
        # lift magnitude would scale the lift by cos^2(alpha), and undoing the induced
        # drag correction would then fail to recover the pressure force delta_p * S *
        # n_hat from Katz and Plotkin Eq. 13.151.
        stackLiftDirections_GP1 = stackLiftDirections_GP1 / np.maximum(
            np.linalg.norm(stackLiftDirections_GP1, axis=1, keepdims=True), 1e-10
        )

        # Lift calculation (Lambert Eq. 2.14): delta_L = delta_p * S * cos(alpha)
        stackLiftMagnitudes = delta_p * self.panel_areas * stackCosLocalAlphas

        # Induced drag calculation (Lambert Eq. 2.15). First term: rho * (U_bc + U_w)
        # dot (P_U_hat * n_hat) * delta_Gamma * b where delta_Gamma = Gamma_{i, j} -
        # Gamma_{i-1, j}.

        # Get velocities induced by bound chordwise vortex segments and wake.
        stackChordwiseInducedVelocity_GP1__E = (
            self._calculate_chordwise_induced_velocity(bound_singularity_counts)
        )
        stackWakeInducedVelocity_GP1__E = self._calculate_wake_induced_velocity(
            wake_singularity_counts
        )

        # This is the total induced velocity at collocation points.
        stackTotalInducedVelocity_GP1__E = (
            stackChordwiseInducedVelocity_GP1__E + stackWakeInducedVelocity_GP1__E
        )

        # Unlike the Joukowski method's leg center evaluations, all of the Katz method's
        # velocity evaluations are at the collocation points, which lie on no bound
        # filament, so no structural singularity counts are expected.
        unexpected_bound_singularity_counts = np.copy(bound_singularity_counts)
        unexpected_wake_singularity_counts = np.copy(wake_singularity_counts)
        _functions.log_unexpected_singularity_counts(
            _logger,
            logging.ERROR,
            "_calculate_loads (bound)",
            unexpected_bound_singularity_counts,
        )
        _functions.log_unexpected_singularity_counts(
            _logger,
            logging.INFO,
            "_calculate_loads (wake)",
            unexpected_wake_singularity_counts,
        )

        # Project the induced velocity onto the unit lift direction. Lambert Eq. 2.15
        # writes this projection with the non-normalized P_U_hat * n_hat. Using the unit
        # lift direction instead matches the downwash in Katz and Plotkin Eq. 13.152 and
        # is consistent with the normalization above.
        inducedVelocityLiftComponents__E = np.einsum(
            "ij,ij->i", stackTotalInducedVelocity_GP1__E, stackLiftDirections_GP1
        )

        # These are the chordwise circulation differences (Gamma_{i, j} - Gamma_{i-1,
        # j}).
        chordwise_circulation_diff = self._calculate_chordwise_vorticity_differences()

        # First term of induced drag (Lambert Eq. 2.15): rho * (U_bc + U_w) dot (P_U_hat
        # * n_hat) * delta_Gamma * b
        induced_drag_term1 = (
            rho
            * inducedVelocityLiftComponents__E
            * chordwise_circulation_diff
            * self._panel_span_lengths
        )

        # Second term of induced drag (Lambert Eq. 2.15): rho * (dGamma/dt) * S *
        # sin(alpha). This term is the drag direction projection of the same unsteady
        # pressure term that appears in delta_p above, so it carries the same sign flip
        # relative to the reference literature. The time derivative of vorticity has the
        # opposite sign under Ptera Software's counter-clockwise vertex ordering
        # compared to the clockwise ordering used by Katz and Plotkin and by Lambert.
        # See the comment above the delta_p calculation and issue #27:
        # https://github.com/camUrban/PteraSoftware/issues/27
        induced_drag_term2 = rho * -d_gamma_dt * self.panel_areas * stackSinLocalAlphas

        stackDragMagnitudes = induced_drag_term1 + induced_drag_term2

        # Net force calculation (Lambert Eq. 2.16):
        # F = D * U_hat + L * l_hat
        # where l_hat is the unit lift direction, so the lift force magnitude is delta_p
        # * S * cos(alpha) per Eq. 2.14. Lambert's text uses the non-normalized P_U_hat
        # * n_hat here. See the normalization comment above.
        forces_GP1 = (
            stackDragMagnitudes[:, np.newaxis] * stackFlowUnitVectors_GP1
            + stackLiftMagnitudes[:, np.newaxis] * stackLiftDirections_GP1
        )

        # Find the moment due to the force on each Panel, in the first Airplane's
        # geometry axes, relative to the first Airplane's CG, from forces applied at the
        # centers of the bound ring vortices' front legs. Katz and Plotkin's Program No.
        # 16 takes each Panel's moment arm from this point, which lies on the Panel's
        # quarter chord line. This placement matches the lumped-vortex position of the
        # Panel's lift, and the induced drag acts on the front leg's net circulation.
        moments_GP1_CgP1 = _functions.numba_1d_explicit_cross(
            self.stackCblvpf_GP1_CgP1, forces_GP1
        )

        self._process_panel_loads_hook(forces_GP1, moments_GP1_CgP1)

    def _calculate_chordwise_vorticity_densities(self) -> np.ndarray:
        """Calculates the average chordwise bound vorticity density for each Panel.

        Following Katz and Plotkin Eq. 13.150, each Panel's value is the net circulation
        jump across the Panel divided by the Panel's own chord length. The jump is the
        Panel's ring vortex strength minus the strength of the ring vortex ahead of it,
        and the circulation upstream of a leading edge Panel is zero.

        This is not a finite difference between Panel centers. The ring vortex model
        concentrates each Panel's net spanwise bound vorticity in the single segment
        that the Panel owns, and dividing that segment's circulation by the Panel's
        chord length spreads it back over the Panel as an average vorticity density.
        Dividing by a center-to-center distance instead would break the property that
        each Panel's chordwise pressure force is the Kutta-Joukowski force on the
        segment it owns, double counting the leading edge Panels' circulation.

        :return: A (num_panels,) ndarray of floats representing the average chordwise
            vorticity density for each Panel. The units are in meters per second.
        """
        # Changed for the arrays rewrite: the array path finds these from the
        # LayoutPlan's neighbors and edge flags rather than by walking the Panels.
        if self._use_arrays:
            assert self._layout_plan is not None
            return _loads_arrays.chordwise_vorticity_densities(
                self._layout_plan,
                self._current_bound_vortex_strengths,
                self._panel_chord_lengths,
            )

        chordwise_densities = np.zeros(self.num_panels, dtype=float)
        global_panel_position = 0

        for airplane in self.current_airplanes:
            for wing in airplane.wings:
                _panels = wing.panels
                assert _panels is not None

                num_chordwise, num_spanwise = _panels.shape
                wing_start_global = global_panel_position

                panels = np.ravel(_panels)

                panel: _panel.Panel
                for panel in panels:
                    _local_chordwise_position = panel.local_chordwise_position
                    _local_spanwise_position = panel.local_spanwise_position
                    assert _local_chordwise_position is not None
                    assert _local_spanwise_position is not None

                    this_gamma = self._current_bound_vortex_strengths[
                        global_panel_position
                    ]
                    this_chord = self._panel_chord_lengths[global_panel_position]

                    if panel.is_leading_edge:
                        # Leading edge: the circulation upstream of the Wing is zero.
                        circulation_jump = this_gamma
                    else:
                        front_global = (
                            wing_start_global
                            + (_local_chordwise_position - 1) * num_spanwise
                            + _local_spanwise_position
                        )
                        circulation_jump = (
                            this_gamma
                            - self._current_bound_vortex_strengths[front_global]
                        )

                    if this_chord > 0:
                        chordwise_densities[global_panel_position] = (
                            circulation_jump / this_chord
                        )

                    global_panel_position += 1

        return chordwise_densities

    def _calculate_spanwise_vorticity_densities(self) -> np.ndarray:
        """Calculates the average spanwise bound vorticity density for each Panel.

        The ring vortex model concentrates each Wing's chordwise oriented bound
        vorticity in the Panels' left and right legs. A leg shared by two neighboring
        Panels carries the net circulation remaining after the two overlapping ring
        vortex contributions cancel, and a leg on a Wing edge carries the edge Panel's
        full ring vortex strength because no neighboring ring vortex overlaps it.

        Each Panel is attributed half of each shared leg's net circulation, because a
        shared leg lies on the boundary between two Panels, and all of an edge leg's
        circulation, because an edge leg has no neighboring Panel to share it with.
        Dividing a Panel's attributed circulation by its own span length spreads that
        circulation back over the Panel as an average vorticity density. This
        attribution counts every leg's net circulation exactly once and treats each
        Wing's left and right edges identically.

        This is not a finite difference between Panel centers, and it differs from the
        backward difference in Katz and Plotkin Eq. 13.150, which attributes each shared
        leg's net circulation entirely to one of its neighbors and never counts the
        right edge legs, breaking left-right symmetry.

        :return: A (num_panels,) ndarray of floats representing the average spanwise
            vorticity density for each Panel. The units are in meters per second.
        """
        # Changed for the arrays rewrite: the array path finds these from the
        # LayoutPlan's neighbors and edge flags rather than by walking the Panels.
        if self._use_arrays:
            assert self._layout_plan is not None
            return _loads_arrays.spanwise_vorticity_densities(
                self._layout_plan,
                self._current_bound_vortex_strengths,
                self._panel_span_lengths,
            )

        spanwise_densities = np.zeros(self.num_panels, dtype=float)
        global_panel_position = 0

        for airplane in self.current_airplanes:
            for wing in airplane.wings:
                _panels = wing.panels
                assert _panels is not None

                num_chordwise, num_spanwise = _panels.shape
                wing_start_global = global_panel_position

                panels = np.ravel(_panels)

                panel: _panel.Panel
                for panel in panels:
                    _local_chordwise_position = panel.local_chordwise_position
                    _local_spanwise_position = panel.local_spanwise_position
                    assert _local_chordwise_position is not None
                    assert _local_spanwise_position is not None

                    this_gamma = self._current_bound_vortex_strengths[
                        global_panel_position
                    ]
                    this_span = self._panel_span_lengths[global_panel_position]

                    row_start_global = (
                        wing_start_global + _local_chordwise_position * num_spanwise
                    )

                    # The leg circulations are signed so that the density is positive
                    # when the ring vortex strengths increase from the left to the
                    # right, and the circulation off each Wing edge is zero.
                    if panel.is_left_edge:
                        left_leg_circulation = this_gamma
                        left_share = 1.0
                    else:
                        gamma_left = self._current_bound_vortex_strengths[
                            row_start_global + _local_spanwise_position - 1
                        ]
                        left_leg_circulation = this_gamma - gamma_left
                        left_share = 0.5

                    if panel.is_right_edge:
                        right_leg_circulation = -this_gamma
                        right_share = 1.0
                    else:
                        gamma_right = self._current_bound_vortex_strengths[
                            row_start_global + _local_spanwise_position + 1
                        ]
                        right_leg_circulation = gamma_right - this_gamma
                        right_share = 0.5

                    attributed_circulation = (
                        left_share * left_leg_circulation
                        + right_share * right_leg_circulation
                    )

                    if this_span > 0:
                        spanwise_densities[global_panel_position] = (
                            attributed_circulation / this_span
                        )

                    global_panel_position += 1

        return spanwise_densities

    def _calculate_chordwise_induced_velocity(
        self, singularity_counts: np.ndarray
    ) -> np.ndarray:
        """Computes velocity at collocation points from the bound trailing vorticity.

        Returns the velocity induced at each collocation point by the chordwise
        (streamwise) segments of all bound RingVortices, plus the back legs of the
        trailing edge bound RingVortices. This corresponds to U_bc in Lambert (2015) Eq.
        2.15 and w_ind in Katz and Plotkin Eq. 13.152.

        The trailing edge back legs are absent from the text of both references, but
        Katz and Plotkin's Program No. 16 includes them in its induced drag downwash:
        its WINGL subroutine adds them as the latest unsteady wake element. They are
        required because they cancel the spanwise legs of the first row of wake
        RingVortices per the Kutta condition. Without them, that wake row induces a
        large spurious upwash at the collocation points.

        When an image surface is defined on the OperatingPoint, the returned velocity
        also includes the induced velocity from the image counterparts of both sets of
        segments reflected across that surface.

        :param singularity_counts: A (3,) ndarray of int64 for accumulating singularity
            event counts from this method's Biot-Savart calls. Counts are incremented in
            place and accumulate across calls.
        :return: A (num_panels, 3) ndarray of floats for the induced velocity (in the
            first Airplane's geometry axes, observed from the Earth frame) at each
            collocation point. The units are in meters per second.
        """
        # Gather the endpoints, strengths, and initial core radii of the trailing edge
        # bound ring vortices' back legs, which run from their back left to their back
        # right vertices.
        te_mask = self.panel_is_trailing_edge
        stackTeBlbrvp_GP1_CgP1 = self.stackBlbrvp_GP1_CgP1[te_mask]
        stackTeBrbrvp_GP1_CgP1 = self.stackBrbrvp_GP1_CgP1[te_mask]
        te_strengths = self._current_bound_vortex_strengths[te_mask]
        te_r_c0s = self._current_bound_r_c0s[te_mask, 3]

        stackChordwiseVInd_GP1__E = _aerodynamics_functions.collapsed_velocities_from_ring_vortices_chordwise_segments(
            stackP_GP1_CgP1=self.stackCpp_GP1_CgP1,
            stackBrrvp_GP1_CgP1=self.stackBrbrvp_GP1_CgP1,
            stackFrrvp_GP1_CgP1=self.stackFrbrvp_GP1_CgP1,
            stackFlrvp_GP1_CgP1=self.stackFlbrvp_GP1_CgP1,
            stackBlrvp_GP1_CgP1=self.stackBlbrvp_GP1_CgP1,
            strengths=self._current_bound_vortex_strengths,
            r_c0s=self._current_bound_r_c0s,
            singularity_counts=singularity_counts,
            ages=None,
            nu=self.current_operating_point.nu,
        )
        stackChordwiseVInd_GP1__E += (
            _aerodynamics_functions.collapsed_velocities_from_line_vortices(
                stackP_GP1_CgP1=self.stackCpp_GP1_CgP1,
                stackSlvp_GP1_CgP1=stackTeBlbrvp_GP1_CgP1,
                stackElvp_GP1_CgP1=stackTeBrbrvp_GP1_CgP1,
                strengths=te_strengths,
                r_c0s=te_r_c0s,
                singularity_counts=singularity_counts,
                ages=None,
                nu=self.current_operating_point.nu,
            )
        )

        # Add the image contribution if an image surface is defined.
        surfaceReflect_T_act_GP1_CgP1 = (
            self.current_operating_point.surfaceReflect_T_act_GP1_CgP1
        )
        if surfaceReflect_T_act_GP1_CgP1 is not None:
            stackReflectedCpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                surfaceReflect_T_act_GP1_CgP1,
                self.stackCpp_GP1_CgP1,
                is_position=True,
            )
            stackImageChordwiseVInd_GP1__E = _aerodynamics_functions.collapsed_velocities_from_ring_vortices_chordwise_segments(
                stackP_GP1_CgP1=stackReflectedCpp_GP1_CgP1,
                stackBrrvp_GP1_CgP1=self.stackBrbrvp_GP1_CgP1,
                stackFrrvp_GP1_CgP1=self.stackFrbrvp_GP1_CgP1,
                stackFlrvp_GP1_CgP1=self.stackFlbrvp_GP1_CgP1,
                stackBlrvp_GP1_CgP1=self.stackBlbrvp_GP1_CgP1,
                strengths=self._current_bound_vortex_strengths,
                r_c0s=self._current_bound_r_c0s,
                singularity_counts=singularity_counts,
                ages=None,
                nu=self.current_operating_point.nu,
            )
            stackImageChordwiseVInd_GP1__E += (
                _aerodynamics_functions.collapsed_velocities_from_line_vortices(
                    stackP_GP1_CgP1=stackReflectedCpp_GP1_CgP1,
                    stackSlvp_GP1_CgP1=stackTeBlbrvp_GP1_CgP1,
                    stackElvp_GP1_CgP1=stackTeBrbrvp_GP1_CgP1,
                    strengths=te_strengths,
                    r_c0s=te_r_c0s,
                    singularity_counts=singularity_counts,
                    ages=None,
                    nu=self.current_operating_point.nu,
                )
            )
            stackChordwiseVInd_GP1__E += _transformations.apply_T_to_vectors(
                surfaceReflect_T_act_GP1_CgP1,
                stackImageChordwiseVInd_GP1__E,
                is_position=False,
            )

        return stackChordwiseVInd_GP1__E

    def _calculate_wake_induced_velocity(
        self, singularity_counts: np.ndarray
    ) -> np.ndarray:
        """Computes velocity at collocation points from wake vortices.

        Returns the velocity induced at each collocation point by all wake RingVortices.
        This corresponds to U_w in Lambert (2015) Eq. 2.15, and w_w in Katz and Plotkin
        Eq. 13.152.

        When an image surface is defined on the OperatingPoint, the returned velocity
        also includes the induced velocity from image wake RingVortices reflected across
        that surface.

        :param singularity_counts: A (3,) ndarray of int64 for accumulating singularity
            event counts from this method's Biot-Savart calls. Counts are incremented in
            place and accumulate across calls.
        :return: A (num_panels, 3) ndarray of floats for the wake induced velocity (in
            the first Airplane's geometry axes, observed from the Earth frame) at each
            collocation point. The units are meters per second.
        """
        if self._current_step < 1:
            return np.zeros((self.num_panels, 3), dtype=float)

        stackWakeVInd_GP1__E = self._collapsed_velocities_from_ring_vortices(
            stackP_GP1_CgP1=self.stackCpp_GP1_CgP1,
            stackBrrvp_GP1_CgP1=self._currentStackBrwrvp_GP1_CgP1,
            stackFrrvp_GP1_CgP1=self._currentStackFrwrvp_GP1_CgP1,
            stackFlrvp_GP1_CgP1=self._currentStackFlwrvp_GP1_CgP1,
            stackBlrvp_GP1_CgP1=self._currentStackBlwrvp_GP1_CgP1,
            strengths=self._current_wake_vortex_strengths,
            r_c0s=self._current_wake_r_c0s,
            singularity_counts=singularity_counts,
            ages=self._current_wake_vortex_ages,
            nu=self.current_operating_point.nu,
        )

        # Add the image contribution if an image surface is defined.
        surfaceReflect_T_act_GP1_CgP1 = (
            self.current_operating_point.surfaceReflect_T_act_GP1_CgP1
        )
        if surfaceReflect_T_act_GP1_CgP1 is not None:
            stackReflectedCpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                surfaceReflect_T_act_GP1_CgP1,
                self.stackCpp_GP1_CgP1,
                is_position=True,
            )
            stackImageWakeVInd_GP1__E = self._collapsed_velocities_from_ring_vortices(
                stackP_GP1_CgP1=stackReflectedCpp_GP1_CgP1,
                stackBrrvp_GP1_CgP1=self._currentStackBrwrvp_GP1_CgP1,
                stackFrrvp_GP1_CgP1=self._currentStackFrwrvp_GP1_CgP1,
                stackFlrvp_GP1_CgP1=self._currentStackFlwrvp_GP1_CgP1,
                stackBlrvp_GP1_CgP1=self._currentStackBlwrvp_GP1_CgP1,
                strengths=self._current_wake_vortex_strengths,
                r_c0s=self._current_wake_r_c0s,
                singularity_counts=singularity_counts,
                ages=self._current_wake_vortex_ages,
                nu=self.current_operating_point.nu,
            )
            stackWakeVInd_GP1__E += _transformations.apply_T_to_vectors(
                surfaceReflect_T_act_GP1_CgP1,
                stackImageWakeVInd_GP1__E,
                is_position=False,
            )

        return stackWakeVInd_GP1__E

    def _calculate_local_flow_directions(
        self,
        stackLocalVelocity_GP1__E: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Computes local flow unit vectors and projection operators for each Panel.

        Using the notation from Lambert (2015), Section 2.4.2, this method calculates,
        for each Panel, U_hat (unit vector of local flow velocity, which is the drag
        direction), P_U_hat * n_hat (Panel normal projected perpendicular to flow, which
        is the lift direction), and sin(alpha) (the sine of the local angle of attack).

        :param stackLocalVelocity_GP1__E: A (num_panels, 3) ndarray of floats for the
            local velocity at each Panel's collocation point (in the first Airplane's
            geometry axes, observed from the Earth frame). The units are in meters per
            second.
        :return: A tuple of three ndarrays. The first is stackFlowUnitVectors_GP1, a
            (num_panels, 3) ndarray of floats for the unit flow direction at each Panel
            (in the first Airplane's geometry axes). The second is
            stackLiftDirections_GP1, a (num_panels, 3) ndarray of floats for the lift
            direction vector at each Panel (in the first Airplane's geometry axes). The
            third is stackSinLocalAlphas, a (num_panels,) ndarray of floats for the
            sines of the local angles of attack at each Panel. The direction vectors are
            unitless.
        """
        # Compute unit flow vectors U_hat.
        flowMagnitudes__E = np.linalg.norm(
            stackLocalVelocity_GP1__E, axis=1, keepdims=True
        )
        # Prevent division by zero.
        flowMagnitudes__E = np.maximum(flowMagnitudes__E, 1e-10)
        stackFlowUnitVectors_GP1 = stackLocalVelocity_GP1__E / flowMagnitudes__E

        # Compute sin(alpha) = n_hat dot U_hat for each Panel.
        stackSinLocalAlphas = np.einsum(
            "ij,ij->i",
            self.stackUnitNormals_GP1,
            stackFlowUnitVectors_GP1,
        )

        # Compute lift direction: P_U_hat * n_hat = n_hat - (n_hat dot U_hat) * U_hat.
        # This is the Panel normal with its flow parallel component removed.
        stackLiftDirections_GP1 = (
            self.stackUnitNormals_GP1
            - stackSinLocalAlphas[:, np.newaxis] * stackFlowUnitVectors_GP1
        )

        return stackFlowUnitVectors_GP1, stackLiftDirections_GP1, stackSinLocalAlphas

    def _calculate_chordwise_vorticity_differences(self) -> np.ndarray:
        """Computes (Gamma_{i, j} - Gamma_{i-1, j}) for each Panel.

        For leading edge Panels, Gamma_{i-1, j} = 0 (no Panel upstream).

        :return: A (num_panels,) ndarray of floats for the vorticity differences. The
            units are in meters squared per second.
        """
        # Changed for the arrays rewrite: the array path finds these from the
        # LayoutPlan's neighbors and edge flags rather than by walking the Panels.
        if self._use_arrays:
            assert self._layout_plan is not None
            return _loads_arrays.chordwise_vorticity_differences(
                self._layout_plan, self._current_bound_vortex_strengths
            )

        differences = np.zeros(self.num_panels, dtype=float)
        global_panel_position = 0

        for airplane in self.current_airplanes:
            for wing in airplane.wings:
                _panels = wing.panels
                assert _panels is not None

                num_chordwise, num_spanwise = _panels.shape
                wing_start_global = global_panel_position

                panels = np.ravel(_panels)

                panel: _panel.Panel
                for panel in panels:
                    current_gamma = self._current_bound_vortex_strengths[
                        global_panel_position
                    ]

                    if panel.is_leading_edge:
                        # Leading edge: Gamma_front = 0.0.
                        differences[global_panel_position] = current_gamma
                    else:
                        # Get strength of Panel in front.
                        _local_chordwise_position = panel.local_chordwise_position
                        _local_spanwise_position = panel.local_spanwise_position
                        assert _local_chordwise_position is not None
                        assert _local_spanwise_position is not None

                        front_panel_position = (
                            wing_start_global
                            + (_local_chordwise_position - 1) * num_spanwise
                            + _local_spanwise_position
                        )
                        front_gamma = self._current_bound_vortex_strengths[
                            front_panel_position
                        ]
                        differences[global_panel_position] = current_gamma - front_gamma

                    global_panel_position += 1

        return differences

    def _populate_next_airplanes_wake(self) -> None:
        """Updates the next time step's Airplanes' wakes.

        :return: None
        """
        # Populate the locations of the next time step's Airplanes' wake ring vortex
        # points.
        self._populate_next_airplanes_wake_vortex_points()

        # Populate the locations of the next time step's Airplanes' wake ring vortices.
        self._populate_next_airplanes_wake_vortices()

    def _populate_next_airplanes_wake_vortex_points(
        self,
        stackVIndGridWrvp_GP1__E: list[list[np.ndarray]] | None = None,
    ) -> None:
        """Populates the locations of the next time step's Airplanes' wake ring vortex
        points.

        :param stackVIndGridWrvp_GP1__E: An optional list, indexed
            [airplane_id][wing_id], of (N, 3) ndarrays of floats holding the induced
            velocity (in the first Airplane's geometry axes, observed from the Earth
            frame) at each Wing's aged wake ring vortex point grid, in meters per
            second. This is the iterate-independent part of the wake transport velocity;
            a strongly coupled free-flight sub-iteration precomputes it once per step
            (via _calculate_wake_grid_induced_velocities) and passes it in to reuse it
            across trials. When None, it is computed here. It is unused on the first
            time step, whose wake is a single freshly shed row rather than an aged grid,
            and for a prescribed wake, which convects with the freestream alone. The
            default is None.
        :return: None
        """
        # Check that this isn't the last time step.
        if self._current_step < self.num_steps - 1:
            bound_singularity_counts = np.zeros(3, dtype=np.int64)
            wake_singularity_counts = np.zeros(3, dtype=np.int64)

            # Get the next time step's Airplanes. Changed for the arrays rewrite (step
            # 7): the array path doesn't read them, since it keeps the grids itself and
            # reads the Airplanes' structure from the first time step's.
            next_airplanes: tuple[geometry.airplane.Airplane, ...] = ()
            if not self._use_arrays:
                next_problem: problems.SteadyProblem = self._get_steady_problem_at(
                    self._current_step + 1
                )
                next_airplanes = next_problem.airplanes

            # The wake convects over the interval ending at the next time step, so it is
            # transported with the next time step's freestream and body rate (the
            # interval's end frame) rather than the current step's. For a static
            # OperatingPoint these equal the current step's values, leaving the result
            # bit-for-bit unchanged. They differ only when the OperatingPoint varies in
            # time, as it does every step in free flight. The OperatingPoint is fetched
            # through _operating_point_at so the strongly coupled free-flight solver can
            # supply the trial OperatingPoint for an as-yet-uncommitted next step.
            convectionVInf_GP1__E = self._operating_point_at(
                self._current_step + 1
            ).vInf_GP1__E
            convectionOmegasRad_GP1__E = self._convectionOmegasRad_GP1__E()

            # The induced (Biot-Savart) part of the aged wake grid's transport velocity
            # reads only the current step's bound geometry, strengths, and wake, so it
            # is independent of the next step's body state. When a caller has not
            # already computed it, compute it once here for all Wings. A strongly
            # coupled free-flight sub-iteration instead precomputes it once per step and
            # passes it in to reuse it unchanged across trials. It is only needed past
            # the first time step, where an aged grid exists, and only for a free wake,
            # since a prescribed wake convects with the freestream alone.
            if (
                stackVIndGridWrvp_GP1__E is None
                and self._current_step > 0
                and not self._prescribed_wake
            ):
                stackVIndGridWrvp_GP1__E = self._calculate_wake_grid_induced_velocities(
                    bound_singularity_counts, wake_singularity_counts
                )

            # Changed for the arrays rewrite: each Wing's next wake grid used to be
            # built here, on the next time step's Wings. The object path still does
            # that, in _populate_next_wake_grids_on_wings, unchanged. The array path
            # builds the same grids with _wake_arrays and keeps them on the solver.
            if self._use_arrays:
                assert self._first_airplanes is not None
                self._populate_next_wake_grids_as_arrays(
                    self._first_airplanes,
                    stackVIndGridWrvp_GP1__E,
                    convectionVInf_GP1__E,
                    convectionOmegasRad_GP1__E,
                    bound_singularity_counts,
                    wake_singularity_counts,
                )
            else:
                self._populate_next_wake_grids_on_wings(
                    next_airplanes,
                    stackVIndGridWrvp_GP1__E,
                    convectionVInf_GP1__E,
                    convectionOmegasRad_GP1__E,
                    bound_singularity_counts,
                    wake_singularity_counts,
                )

            unexpected_bound_singularity_counts = np.copy(bound_singularity_counts)
            unexpected_wake_singularity_counts = np.copy(wake_singularity_counts)

            _functions.log_unexpected_singularity_counts(
                _logger,
                logging.DEBUG,
                "_populate_next_airplanes_wake_vortex_points (bound)",
                unexpected_bound_singularity_counts,
            )
            _functions.log_unexpected_singularity_counts(
                _logger,
                logging.DEBUG,
                "_populate_next_airplanes_wake_vortex_points (wake)",
                unexpected_wake_singularity_counts,
            )

    def _populate_next_wake_grids_on_wings(
        self,
        next_airplanes: tuple[geometry.airplane.Airplane, ...],
        stackVIndGridWrvp_GP1__E: list[list[np.ndarray]] | None,
        convectionVInf_GP1__E: np.ndarray,
        convectionOmegasRad_GP1__E: np.ndarray,
        bound_singularity_counts: np.ndarray,
        wake_singularity_counts: np.ndarray,
    ) -> None:
        """Builds each Wing's next wake point grid on the next time step's Wings, on the
        object path.

        It exists because the wake grid update used to run inline. The object path's
        version was moved here, unchanged, so the array path can call
        _populate_next_wake_grids_as_arrays instead.

        This is _populate_next_airplanes_wake_vortex_points' per Wing loop, moved here
        unchanged for the arrays rewrite.

        :param next_airplanes: The next time step's Airplanes.
        :param stackVIndGridWrvp_GP1__E: A list, indexed [airplane_id][wing_id], of (N,
            3) ndarrays of floats holding the induced velocity (in the first Airplane's
            geometry axes, observed from the Earth frame) at each Wing's current wake
            point grid, or None at the first time step and for a prescribed wake. The
            units are in meters per second.
        :param convectionVInf_GP1__E: A (3,) ndarray of floats representing the next
            time step's freestream velocity (in the first Airplane's geometry axes,
            observed from the Earth frame), which convects the wake. The units are in
            meters per second.
        :param convectionOmegasRad_GP1__E: A (3,) ndarray of floats representing the
            next time step's body rate (in the first Airplane's geometry axes, observed
            from the Earth frame). The units are in radians per second.
        :param bound_singularity_counts: A (3,) ndarray of int64 for accumulating
            singularity event counts from bound ring vortices.
        :param wake_singularity_counts: A (3,) ndarray of int64 for accumulating
            singularity event counts from wake ring vortices.
        :return: None
        """
        # Iterate through this time step's Airplanes' successor objects.
        for airplane_id, next_airplane in enumerate(next_airplanes):

            # Iterate through the next Airplane's Wings.
            for wing_id, next_wing in enumerate(next_airplane.wings):

                # Get the Wings at this position from the current Airplane.
                this_airplane = self.current_airplanes[airplane_id]
                this_wing = this_airplane.wings[wing_id]

                # Check if this is the first time step.
                if self._current_step == 0:

                    # Get the current Wing's number of chordwise and spanwise panels.
                    num_spanwise_panels = this_wing.num_spanwise_panels
                    assert num_spanwise_panels is not None

                    num_chordwise_panels = this_wing.num_chordwise_panels

                    # Set the chordwise position to be at the trailing edge.
                    chordwise_panel_id = num_chordwise_panels - 1

                    # Initialize a ndarray to hold the points of the new row of wake
                    # ring vortices (in the first Airplane's geometry axes, relative to
                    # the first Airplane's CG).
                    newRowWrvp_GP1_CgP1 = np.zeros(
                        (1, num_spanwise_panels + 1, 3), dtype=float
                    )

                    next_step = self._current_step + 1
                    next_stackBl = self._listStackBlbrvp_GP1_CgP1[next_step]
                    next_stackBr = self._listStackBrbrvp_GP1_CgP1[next_step]
                    wing_panel_offset = self._per_wing_panel_offsets[airplane_id][
                        wing_id
                    ]
                    te_panel_base = (
                        wing_panel_offset + chordwise_panel_id * num_spanwise_panels
                    )

                    # Iterate through the spanwise Panel positions.
                    for spanwise_panel_id in range(num_spanwise_panels):
                        te_global_idx = te_panel_base + spanwise_panel_id

                        # The position of the new front left wake ring vortex's point is
                        # the next time step's Panel's bound ring vortex's back left
                        # point.
                        newRowWrvp_GP1_CgP1[0, spanwise_panel_id] = next_stackBl[
                            te_global_idx
                        ]

                        # If the Panel is at the right edge of the Wing, add its back
                        # right bound ring vortex point to the row of new wake ring
                        # vortex points.
                        if spanwise_panel_id == (num_spanwise_panels - 1):
                            newRowWrvp_GP1_CgP1[0, spanwise_panel_id + 1] = (
                                next_stackBr[te_global_idx]
                            )

                    # Set the next time step's Wing's grid of wake ring vortex points to
                    # a copy of the row of new wake ring vortex points. This is correct
                    # because it is currently the first time step.
                    next_wing.gridWrvp_GP1_CgP1 = np.copy(newRowWrvp_GP1_CgP1)

                    # If the wake is prescribed, the velocity at every point is the
                    # freestream velocity (in the first Airplane's geometry axes,
                    # observed from the Earth frame). Otherwise, batch one
                    # solution-velocity call across all of the row's points.
                    if self._prescribed_wake:
                        vRowWrvp_GP1__E = convectionVInf_GP1__E
                    else:
                        stackRowWrvp_GP1_CgP1 = next_wing.gridWrvp_GP1_CgP1.reshape(
                            -1, 3
                        )
                        # Take the induced velocity at the current step and add the next
                        # step's freestream (the interval's end frame), rather than the
                        # current step's freestream that calculate_solution_velocity
                        # would add.
                        stackVRowWrvp_GP1__E = (
                            self._calculate_induced_velocity(
                                stackRowWrvp_GP1_CgP1,
                                bound_singularity_counts=bound_singularity_counts,
                                wake_singularity_counts=wake_singularity_counts,
                            )
                            + convectionVInf_GP1__E
                        )
                        vRowWrvp_GP1__E = stackVRowWrvp_GP1__E.reshape(
                            next_wing.gridWrvp_GP1_CgP1.shape
                        )

                    # The wake points are stored in the first Airplane's geometry axes,
                    # which rotate with the body. Apply the apparent velocity from body
                    # rotation (omega cross r), just as is done at the collocation
                    # points and bound line vortex leg centers, so the wake convects
                    # with the fluid velocity relative to the rotating body frame.
                    # Without this term, a nonzero body rate would carry the wake along
                    # with the body instead of leaving it fixed in the Earth frame. When
                    # the solver does not model body rotation, this is a no-op.
                    vRowWrvp_GP1__E = self._apply_body_rate(
                        next_wing.gridWrvp_GP1_CgP1,
                        vRowWrvp_GP1__E,
                        convectionOmegasRad_GP1__E,
                    )

                    # Build the second new row by advecting the first row.
                    secondNewRowWrvp_GP1_CgP1 = (
                        next_wing.gridWrvp_GP1_CgP1 + vRowWrvp_GP1__E * self.delta_time
                    )

                    # Update the next time step's Wing's grid of wake ring vortex points
                    # by vertically stacking the new second row below it.
                    next_wing.gridWrvp_GP1_CgP1 = np.vstack(
                        (
                            next_wing.gridWrvp_GP1_CgP1,
                            secondNewRowWrvp_GP1_CgP1,
                        )
                    )

                # If this isn't the first time step, then do this.
                else:
                    _thisGridWrvp_GP1_CgP1 = this_wing.gridWrvp_GP1_CgP1
                    assert _thisGridWrvp_GP1_CgP1 is not None

                    # Set the next time step's Wing's grid of wake ring vortex points to
                    # a copy of this time step's Wing's grid of wake ring vortex points.
                    next_wing.gridWrvp_GP1_CgP1 = np.copy(_thisGridWrvp_GP1_CgP1)

                    # If the wake is prescribed, the velocity at every point is the
                    # freestream velocity (in the first Airplane's geometry axes,
                    # observed from the Earth frame). Otherwise, add the next step's
                    # freestream (the interval's end frame, rather than the current
                    # step's freestream that calculate_solution_velocity would add) to
                    # the induced velocity at the aged grid, computed up front for this
                    # call or supplied by a strongly coupled sub-iteration that reuses
                    # it across trials.
                    #
                    # The transport velocity has three terms, and only the first can be
                    # reused:
                    #   1. The induced velocity, stackVIndGridWrvp_GP1__E. It depends
                    #      only on this time step's wake points, bound and wake
                    #      geometry, and strengths, all of which are already solved and
                    #      fixed. It does not depend on the next time step's
                    #      OperatingPoint, so a strongly coupled free flight step can
                    #      compute it once and reuse it for every trial and for the
                    #      official wake build after the solve accepts.
                    #   2. The freestream, convectionVInf_GP1__E, added below.
                    #   3. The apparent velocity from body rotation, which
                    #      _apply_body_rate adds below from convectionOmegasRad_GP1__E.
                    # Terms 2 and 3 come from the next time step's OperatingPoint (a
                    # trial's during a sub-iteration, the accepted one in the official
                    # wake build), and are recomputed at the top of every call, so a
                    # reused induced velocity never carries a stale body state.
                    if self._prescribed_wake:
                        vGridWrvp_GP1__E = convectionVInf_GP1__E
                    else:
                        assert stackVIndGridWrvp_GP1__E is not None
                        stackVGridWrvp_GP1__E = (
                            stackVIndGridWrvp_GP1__E[airplane_id][wing_id]
                            + convectionVInf_GP1__E
                        )
                        vGridWrvp_GP1__E = stackVGridWrvp_GP1__E.reshape(
                            next_wing.gridWrvp_GP1_CgP1.shape
                        )

                    # The wake points are stored in the first Airplane's geometry axes,
                    # which rotate with the body. Apply the apparent velocity from body
                    # rotation (omega cross r), just as is done at the collocation
                    # points and bound line vortex leg centers, so the wake convects
                    # with the fluid velocity relative to the rotating body frame.
                    # Without this term, a nonzero body rate would carry the wake along
                    # with the body instead of leaving it fixed in the Earth frame. When
                    # the solver does not model body rotation, this is a no-op.
                    vGridWrvp_GP1__E = self._apply_body_rate(
                        next_wing.gridWrvp_GP1_CgP1,
                        vGridWrvp_GP1__E,
                        convectionOmegasRad_GP1__E,
                    )

                    # Advect the entire aged grid in one vector add.
                    next_wing.gridWrvp_GP1_CgP1 = (
                        next_wing.gridWrvp_GP1_CgP1 + vGridWrvp_GP1__E * self.delta_time
                    )

                    # Find the chordwise position of the Wing's trailing edge.
                    chordwise_panel_id = this_wing.num_chordwise_panels - 1

                    _num_spanwise_panels = this_wing.num_spanwise_panels
                    assert _num_spanwise_panels is not None

                    # Initialize a new ndarray to hold the new row of wake ring vortex
                    # vertices.
                    newRowWrvp_GP1_CgP1 = np.zeros(
                        (1, _num_spanwise_panels + 1, 3), dtype=float
                    )

                    next_step = self._current_step + 1
                    next_stackBl = self._listStackBlbrvp_GP1_CgP1[next_step]
                    next_stackBr = self._listStackBrbrvp_GP1_CgP1[next_step]
                    wing_panel_offset = self._per_wing_panel_offsets[airplane_id][
                        wing_id
                    ]
                    te_panel_base = (
                        wing_panel_offset + chordwise_panel_id * _num_spanwise_panels
                    )

                    # Iterate spanwise through the trailing edge Panels.
                    for spanwise_panel_id in range(_num_spanwise_panels):
                        te_global_idx = te_panel_base + spanwise_panel_id

                        # Add the Panel's back left bound ring vortex point to the grid
                        # of new wake ring vortex points.
                        newRowWrvp_GP1_CgP1[0, spanwise_panel_id] = next_stackBl[
                            te_global_idx
                        ]

                        # If the Panel is at the right edge of the Wing, add its back
                        # right bound ring vortex point to the grid of new wake ring
                        # vortex vertices.
                        if spanwise_panel_id == (_num_spanwise_panels - 1):
                            newRowWrvp_GP1_CgP1[0, spanwise_panel_id + 1] = (
                                next_stackBr[te_global_idx]
                            )

                    # Stack the new row of wake ring vortex points above the Wing's grid
                    # of wake ring vortex points.
                    next_wing.gridWrvp_GP1_CgP1 = np.vstack(
                        (
                            newRowWrvp_GP1_CgP1,
                            next_wing.gridWrvp_GP1_CgP1,
                        )
                    )

                    # If wake truncation is enabled, discard the oldest (most
                    # downstream) rows of wake points. The point grid has one more row
                    # than the vortex grid because points form vertices and vortices
                    # form cells.
                    if (
                        self._max_wake_rows is not None
                        and next_wing.gridWrvp_GP1_CgP1.shape[0]
                        > self._max_wake_rows + 1
                    ):
                        next_wing.gridWrvp_GP1_CgP1 = next_wing.gridWrvp_GP1_CgP1[
                            : self._max_wake_rows + 1
                        ]

    def _populate_next_wake_grids_as_arrays(
        self,
        airplanes: tuple[geometry.airplane.Airplane, ...],
        stackVIndGridWrvp_GP1__E: list[list[np.ndarray]] | None,
        convectionVInf_GP1__E: np.ndarray,
        convectionOmegasRad_GP1__E: np.ndarray,
        bound_singularity_counts: np.ndarray,
        wake_singularity_counts: np.ndarray,
    ) -> None:
        """Builds each Wing's next wake point grid on the array path and keeps it on the
        solver, as _populate_next_wake_grids_on_wings builds them on the object path.

        It replaces _populate_next_wake_grids_on_wings.

        It exists because the array path keeps each Wing's wake point grid on the
        solver, as an array, instead of on the next time step's Wing.

        The grids aren't set on the next time step's Wings: the run writes each time
        step's grids onto its Wings when it ends.

        :param airplanes: The first time step's Airplanes, whose Wings give the grids'
            order by Airplane. Only their structure is read.
        :param stackVIndGridWrvp_GP1__E: A list, indexed [airplane_id][wing_id], of (N,
            3) ndarrays of floats holding the induced velocity (in the first Airplane's
            geometry axes, observed from the Earth frame) at each Wing's current wake
            point grid, or None at the first time step and for a prescribed wake. The
            units are in meters per second.
        :param convectionVInf_GP1__E: A (3,) ndarray of floats representing the next
            time step's freestream velocity (in the first Airplane's geometry axes,
            observed from the Earth frame), which convects the wake. The units are in
            meters per second.
        :param convectionOmegasRad_GP1__E: A (3,) ndarray of floats representing the
            next time step's body rate (in the first Airplane's geometry axes, observed
            from the Earth frame). The units are in radians per second.
        :param bound_singularity_counts: A (3,) ndarray of int64 for accumulating
            singularity event counts from bound ring vortices.
        :param wake_singularity_counts: A (3,) ndarray of int64 for accumulating
            singularity event counts from wake ring vortices.
        :return: None
        """
        assert self._layout_plan is not None
        assert self._wake_grids is not None
        next_step = self._current_step + 1
        newRowsWrvp_GP1_CgP1 = _wake_arrays.new_wake_rows(
            self._layout_plan,
            self._listStackBlbrvp_GP1_CgP1[next_step],
            self._listStackBrbrvp_GP1_CgP1[next_step],
        )
        currentGridsWrvp_GP1_CgP1 = self._wake_grids.get(self._current_step)

        nextGridsWrvp_GP1_CgP1: list[np.ndarray] = []
        wing_id = 0
        for airplane_id, airplane in enumerate(airplanes):
            for airplane_wing_id in range(len(airplane.wings)):
                newRowWrvp_GP1_CgP1 = newRowsWrvp_GP1_CgP1[wing_id]
                if self._current_step == 0:
                    # The new row convects with the freestream, plus its induced
                    # velocity for a free wake, and the body rate, as on the object
                    # path.
                    if self._prescribed_wake:
                        vRowWrvp_GP1__E = convectionVInf_GP1__E
                    else:
                        vRowWrvp_GP1__E = (
                            self._calculate_induced_velocity(
                                newRowWrvp_GP1_CgP1.reshape(-1, 3),
                                bound_singularity_counts=bound_singularity_counts,
                                wake_singularity_counts=wake_singularity_counts,
                            )
                            + convectionVInf_GP1__E
                        ).reshape(newRowWrvp_GP1_CgP1.shape)
                    vRowWrvp_GP1__E = self._apply_body_rate(
                        newRowWrvp_GP1_CgP1,
                        vRowWrvp_GP1__E,
                        convectionOmegasRad_GP1__E,
                    )
                    nextGridWrvp_GP1_CgP1 = _wake_arrays.first_wake_grid(
                        newRowWrvp_GP1_CgP1, vRowWrvp_GP1__E, self.delta_time
                    )
                else:
                    assert currentGridsWrvp_GP1_CgP1 is not None
                    gridWrvp_GP1_CgP1 = currentGridsWrvp_GP1_CgP1[wing_id]
                    if self._prescribed_wake:
                        vGridWrvp_GP1__E = convectionVInf_GP1__E
                    else:
                        assert stackVIndGridWrvp_GP1__E is not None
                        vGridWrvp_GP1__E = (
                            stackVIndGridWrvp_GP1__E[airplane_id][airplane_wing_id]
                            + convectionVInf_GP1__E
                        ).reshape(gridWrvp_GP1_CgP1.shape)
                    vGridWrvp_GP1__E = self._apply_body_rate(
                        gridWrvp_GP1_CgP1,
                        vGridWrvp_GP1__E,
                        convectionOmegasRad_GP1__E,
                    )
                    nextGridWrvp_GP1_CgP1 = _wake_arrays.next_wake_grid(
                        gridWrvp_GP1_CgP1,
                        vGridWrvp_GP1__E,
                        newRowWrvp_GP1_CgP1,
                        self.delta_time,
                        self._max_wake_rows,
                    )
                nextGridsWrvp_GP1_CgP1.append(nextGridWrvp_GP1_CgP1)
                # Changed for the arrays rewrite (step 7): the grid used to also be set
                # on the next time step's Wing here (next_wing.gridWrvp_GP1_CgP1 =
                # nextGridWrvp_GP1_CgP1). The run now writes it when it ends.
                wing_id += 1

        self._wake_grids[next_step] = nextGridsWrvp_GP1_CgP1
        for old_step in [key for key in self._wake_grids if key < self._current_step]:
            del self._wake_grids[old_step]

    def _populate_next_airplanes_wake_vortices(self) -> None:
        """Populates the next time step's wake corner stacks, strengths, and initial
        core radii.

        Each Wing's wake POINT grid (Wing.gridWrvp_GP1_CgP1) was already advected by
        _populate_next_airplanes_wake_vortex_points. This method derives the next step's
        per wake-cell corner positions, strengths, and initial core radii and writes
        them directly into the per step list arrays. Strengths come from this step's
        solved bound ring vortex strengths (for the new front row) and from this step's
        wake (for inherited rows). Initial core radii come from this step's Wings (for
        the new front row, which they shed) and from this step's wake (for inherited
        rows), so each wake ring vortex keeps the value it was shed with even if its
        Wing's chord later changes. The oldest row of this step's wake is dropped when
        truncation is in effect.

        :return: None
        """
        if self._current_step >= self.num_steps - 1:
            return

        this_step = self._current_step
        next_step = self._current_step + 1

        # Changed for the arrays rewrite: the array path builds the next time step's
        # wake ring vortices from its kept wake grids, with _wake_arrays, rather than
        # walking the next time step's Wings row by row.
        if self._use_arrays:
            assert self._layout_plan is not None
            assert self._wake_grids is not None
            assert self._step_geometries is not None
            wake_ring_vortices = _wake_arrays.wake_ring_vortices(
                self._layout_plan,
                self._wake_grids[next_step],
                this_step,
                self._max_wake_rows,
                self._current_bound_vortex_strengths,
                self._list_wake_vortex_strengths[this_step],
                self._list_wake_r_c0s[this_step],
                self._step_geometries[this_step].wing_standard_mean_chords,
            )
            self.listStackFlwrvp_GP1_CgP1[next_step][
                :
            ] = wake_ring_vortices.stackFlwrvp_GP1_CgP1
            self.listStackFrwrvp_GP1_CgP1[next_step][
                :
            ] = wake_ring_vortices.stackFrwrvp_GP1_CgP1
            self.listStackBlwrvp_GP1_CgP1[next_step][
                :
            ] = wake_ring_vortices.stackBlwrvp_GP1_CgP1
            self.listStackBrwrvp_GP1_CgP1[next_step][
                :
            ] = wake_ring_vortices.stackBrwrvp_GP1_CgP1
            self._list_wake_vortex_strengths[next_step][
                :
            ] = wake_ring_vortices.strengths
            self._list_wake_r_c0s[next_step][:] = wake_ring_vortices.r_c0s
            return

        next_num_chordwise_rows = next_step
        if self._max_wake_rows is not None:
            next_num_chordwise_rows = min(next_step, self._max_wake_rows)

        this_num_chordwise_rows = this_step
        if self._max_wake_rows is not None:
            this_num_chordwise_rows = min(this_step, self._max_wake_rows)

        # Output buffers for the next step.
        next_strengths = self._list_wake_vortex_strengths[next_step]
        next_r_c0s = self._list_wake_r_c0s[next_step]
        next_stackFr = self.listStackFrwrvp_GP1_CgP1[next_step]
        next_stackFl = self.listStackFlwrvp_GP1_CgP1[next_step]
        next_stackBl = self.listStackBlwrvp_GP1_CgP1[next_step]
        next_stackBr = self.listStackBrwrvp_GP1_CgP1[next_step]

        # This step's wake snapshots, used as the source of inherited rows. When
        # this_num_chordwise_rows is 0 (i.e. step 0 -> 1), they are zero length and
        # never indexed.
        this_strengths = self._list_wake_vortex_strengths[this_step]
        this_r_c0s = self._list_wake_r_c0s[this_step]

        next_problem = self._get_steady_problem_at(next_step)
        for airplane_id, next_airplane in enumerate(next_problem.airplanes):
            for wing_id, next_wing in enumerate(next_airplane.wings):
                # The new front row is shed by this step's Wing, so it takes 3.0% of
                # this Wing's standard mean chord as its initial core radius, matching
                # the trailing edge back legs in _collapse_geometry.
                this_wing = self.current_airplanes[airplane_id].wings[wing_id]
                _standard_mean_chord = this_wing.standard_mean_chord
                assert _standard_mean_chord is not None
                this_wing_r_c0 = 0.03 * _standard_mean_chord

                wing_num_spanwise = self._per_wing_num_spanwise_panels[airplane_id][
                    wing_id
                ]
                cumulative_prior_spanwise = self._per_wing_spanwise_cumsum[airplane_id][
                    wing_id
                ]

                # These are the per Wing flat block bases inside this step's and the
                # next step's global wake stacks.
                next_wing_wake_base = (
                    next_num_chordwise_rows * cumulative_prior_spanwise
                )
                this_wing_wake_base = (
                    this_num_chordwise_rows * cumulative_prior_spanwise
                )

                # Trailing edge bound Panel global positions for this Wing.
                te_chordwise = (
                    self._per_wing_num_chordwise_panels[airplane_id][wing_id] - 1
                )
                te_panel_base = (
                    self._per_wing_panel_offsets[airplane_id][wing_id]
                    + te_chordwise * wing_num_spanwise
                )

                nextGridWrvp_GP1_CgP1 = next_wing.gridWrvp_GP1_CgP1
                assert nextGridWrvp_GP1_CgP1 is not None
                assert nextGridWrvp_GP1_CgP1.shape[0] == next_num_chordwise_rows + 1
                assert nextGridWrvp_GP1_CgP1.shape[1] == wing_num_spanwise + 1

                # Front row (c == 0): newly shed.
                front_start = next_wing_wake_base
                front_end = front_start + wing_num_spanwise
                next_stackFl[front_start:front_end] = nextGridWrvp_GP1_CgP1[
                    0, :wing_num_spanwise
                ]
                next_stackFr[front_start:front_end] = nextGridWrvp_GP1_CgP1[
                    0, 1 : wing_num_spanwise + 1
                ]
                next_stackBl[front_start:front_end] = nextGridWrvp_GP1_CgP1[
                    1, :wing_num_spanwise
                ]
                next_stackBr[front_start:front_end] = nextGridWrvp_GP1_CgP1[
                    1, 1 : wing_num_spanwise + 1
                ]
                next_strengths[front_start:front_end] = (
                    self._current_bound_vortex_strengths[
                        te_panel_base : te_panel_base + wing_num_spanwise
                    ]
                )
                next_r_c0s[front_start:front_end] = this_wing_r_c0

                # The inherited rows (c >= 1) are aged versions of this step's rows 0 ..
                # inherited_rows - 1. When wake truncation drops the oldest row, the
                # highest-c row of this step is excluded.
                for c in range(1, next_num_chordwise_rows):
                    old_c = c - 1
                    new_start = next_wing_wake_base + c * wing_num_spanwise
                    new_end = new_start + wing_num_spanwise
                    old_start = this_wing_wake_base + old_c * wing_num_spanwise
                    old_end = old_start + wing_num_spanwise

                    next_stackFl[new_start:new_end] = nextGridWrvp_GP1_CgP1[
                        c, :wing_num_spanwise
                    ]
                    next_stackFr[new_start:new_end] = nextGridWrvp_GP1_CgP1[
                        c, 1 : wing_num_spanwise + 1
                    ]
                    next_stackBl[new_start:new_end] = nextGridWrvp_GP1_CgP1[
                        c + 1, :wing_num_spanwise
                    ]
                    next_stackBr[new_start:new_end] = nextGridWrvp_GP1_CgP1[
                        c + 1, 1 : wing_num_spanwise + 1
                    ]
                    next_strengths[new_start:new_end] = this_strengths[
                        old_start:old_end
                    ]
                    next_r_c0s[new_start:new_end] = this_r_c0s[old_start:old_end]

    def _calculate_current_movement_velocities(
        self,
        stackP_GP1_CgP1: np.ndarray,
        lastStackP_GP1_CgP1: np.ndarray,
    ) -> np.ndarray:
        """Finds the apparent velocities (in the first Airplane's geometry axes,
        observed from the Earth frame) at a stack of points due to any motion defined in
        Movement at the current time step.

        At each point, any apparent velocity due to Movement is opposite the motion due
        to Movement.

        :param stackP_GP1_CgP1: A (M, 3) ndarray of floats representing the positions
            (in the first Airplane's geometry axes, relative to the first Airplane's CG)
            of the points at the current time step. Its units are in meters.
        :param lastStackP_GP1_CgP1: A (M, 3) ndarray of floats representing the
            positions (in the first Airplane's geometry axes, relative to the first
            Airplane's CG) of the same points at the previous time step. Its units are
            in meters.
        :return: A (M, 3) ndarray of floats representing the apparent velocity (in the
            first Airplane's geometry axes, observed from the Earth frame) at each point
            due to any motion defined in Movement. If the current time step is the first
            time step, these velocities will all be all zeros. Its units are in meters
            per second.
        """
        # Check if this is the first time step. If so, return all zeros.
        if self._current_step < 1:
            return np.zeros(stackP_GP1_CgP1.shape, dtype=float)

        return cast(
            np.ndarray,
            -(stackP_GP1_CgP1 - lastStackP_GP1_CgP1) / self.delta_time,
        )

    def _finalize_loads(self) -> None:
        """For cases with static geometry, finds the final loads and load coefficients
        for each of the SteadyProblem's Airplanes. For cases with variable geometry,
        finds the final cycle-averaged and cycle-root-mean-squared loads and load
        coefficients for each of the SteadyProblem's Airplanes.

        :return: None
        """
        # Get this solver's time step characteristics. Note that the first time step
        # (time step 0), occurs at 0 seconds.
        num_steps_to_average = self.num_steps - self._first_averaging_step

        # Determine if this SteadyProblem's geometry is static or variable.
        static = self.unsteady_problem.movement.static

        # Each row names one load quantity: the Airplane attribute that holds its value
        # at each time step, followed by the UnsteadyProblem lists that receive its
        # final, final mean, and final RMS values.
        load_names = (
            ("forces_W", "finalForces_W", "finalMeanForces_W", "finalRmsForces_W"),
            (
                "forceCoefficients_W",
                "finalForceCoefficients_W",
                "finalMeanForceCoefficients_W",
                "finalRmsForceCoefficients_W",
            ),
            (
                "moments_W_CgP1",
                "finalMoments_W_CgP1",
                "finalMeanMoments_W_CgP1",
                "finalRmsMoments_W_CgP1",
            ),
            (
                "momentCoefficients_W_CgP1",
                "finalMomentCoefficients_W_CgP1",
                "finalMeanMomentCoefficients_W_CgP1",
                "finalRmsMomentCoefficients_W_CgP1",
            ),
            ("forces_G", "finalForces_G", "finalMeanForces_G", "finalRmsForces_G"),
            (
                "forceCoefficients_G",
                "finalForceCoefficients_G",
                "finalMeanForceCoefficients_G",
                "finalRmsForceCoefficients_G",
            ),
            (
                "moments_G_Cg",
                "finalMoments_G_Cg",
                "finalMeanMoments_G_Cg",
                "finalRmsMoments_G_Cg",
            ),
            (
                "momentCoefficients_G_Cg",
                "finalMomentCoefficients_G_Cg",
                "finalMeanMomentCoefficients_G_Cg",
                "finalRmsMomentCoefficients_G_Cg",
            ),
            (
                "moments_W_Cg",
                "finalMoments_W_Cg",
                "finalMeanMoments_W_Cg",
                "finalRmsMoments_W_Cg",
            ),
            (
                "momentCoefficients_W_Cg",
                "finalMomentCoefficients_W_Cg",
                "finalMeanMomentCoefficients_W_Cg",
                "finalRmsMomentCoefficients_W_Cg",
            ),
        )

        # Initialize a ndarray for each load quantity to hold each Airplane's values at
        # each of the time steps that calculated the loads.
        load_histories = {
            name: np.zeros((self.num_airplanes, 3, num_steps_to_average), dtype=float)
            for name, _, _, _ in load_names
        }

        # Iterate through the time steps with loads and add each Airplane's loads to
        # their respective ndarrays.
        for results_step, step in enumerate(
            range(self._first_averaging_step, self.num_steps)
        ):
            # Changed for the arrays rewrite (step 7): the array path reads each time
            # step's loads from the ones it kept, rather than from the time step's
            # Airplanes, with the names apply_step_loads_to_objects writes them under.
            if self._use_arrays:
                assert self._step_loads_history is not None
                step_loads = self._step_loads_history[step]
                assert step_loads is not None
                for name, _, _, _ in load_names:
                    load_histories[name][:, :, results_step] = getattr(
                        step_loads, _STEP_LOADS_AIRPLANE_FIELDS[name]
                    )
                continue
            this_steady_problem: problems.SteadyProblem = self._get_steady_problem_at(
                step
            )
            for airplane_id, airplane in enumerate(this_steady_problem.airplanes):
                for name, _, _, _ in load_names:
                    load_histories[name][airplane_id, :, results_step] = getattr(
                        airplane, name
                    )

        # For each Airplane, calculate and then save the final or cycle-averaged and RMS
        # loads and load coefficients. For variable geometry cases, use the trapezoidal
        # rule to compute the time-averaged mean and RMS over the final cycle. The
        # number of intervals for the trapezoidal rule is one less than the number of
        # samples.
        num_intervals = num_steps_to_average - 1
        for airplane_id in range(self.num_airplanes):
            for name, final_name, mean_name, rms_name in load_names:
                history = load_histories[name][airplane_id]
                if static:
                    getattr(self.unsteady_problem, final_name).append(history[:, -1])
                else:
                    getattr(self.unsteady_problem, mean_name).append(
                        np.trapezoid(history, axis=-1) / num_intervals
                    )
                    getattr(self.unsteady_problem, rms_name).append(
                        np.sqrt(
                            np.trapezoid(np.square(history), axis=-1) / num_intervals
                        )
                    )

    def _wing_meshes_at(
        self, step: int
    ) -> tuple[list[_mesh_arrays.WingMesh], list[np.ndarray]]:
        """Returns the array path's meshes of every Wing at a given time step, and each
        Wing's Airplane's Cg_GP1_CgP1, both in global Wing order.

        It exists so the array path's geometry build gets its meshes from one place,
        which each solver fills from wherever its geometry comes from: the plain solver
        from the movement, and the coupled solvers from their recorded step parameters.

        The plain solver's geometry is prescribed, so it meshes each Wing from the
        movement's WingStepParameters with mesh_wing_arrays, after validating them as
        building the objects would. The coupled solvers override this.

        :param step: The time step.
        :return: The WingMeshes, and for each Wing, a (3,) ndarray of floats
            representing its Airplane's CG's position (in the first Airplane's geometry
            axes, relative to the first Airplane's CG). Its units are in meters.
        """
        unsteady_problem = cast(problems.UnsteadyProblem, self.unsteady_problem)
        # noinspection PyProtectedMember
        return self._wing_meshes_from_parameters(
            [
                airplane_movement._generate_airplane_parameters_at_time_step(
                    step, self.delta_time
                )
                for airplane_movement in unsteady_problem.movement.airplane_movements
            ]
        )

    def _wing_meshes_from_parameters(
        self,
        airplanes_parameters: list[_step_parameters.AirplaneStepParameters],
    ) -> tuple[list[_mesh_arrays.WingMesh], list[np.ndarray]]:
        """Meshes every Wing from its Airplanes' AirplaneStepParameters, after
        validating them as building the objects would.

        It exists so the plain and coupled solvers validate and mesh step parameters the
        same way, wherever the parameters come from.

        :param airplanes_parameters: Each Airplane's AirplaneStepParameters, in order.
        :return: The WingMeshes, and for each Wing, a (3,) ndarray of floats
            representing its Airplane's CG's position (in the first Airplane's geometry
            axes, relative to the first Airplane's CG), both in global Wing order. Its
            units are in meters.
        """
        assert self._mesh_plans is not None
        assert self._wing_mesh_cache is not None
        wing_meshes: list[_mesh_arrays.WingMesh] = []
        wingsCg_GP1_CgP1: list[np.ndarray] = []
        for airplane_parameters in airplanes_parameters:
            _step_parameters.validate_airplane_step_parameters(airplane_parameters)
            for wing_parameters in airplane_parameters.wings:
                wing_index = len(wing_meshes)
                # Changed for speed: a Wing whose step parameters are bit for bit the
                # same as at its last meshing reuses that WingMesh, which is read only
                # and is exactly what meshing them again would give. Within a free
                # flight time step, the coupling trials mesh every Wing again with the
                # same parameters (its deformation and flap angle advance once per time
                # step, before the trials, and its mesh is in the first Airplane's
                # geometry axes, so the trial's body state doesn't change it), which was
                # about 85% of the meshings on the FAAV example. The parameters were
                # validated just above, as before. Only mesh_wing_arrays' own checks are
                # skipped, which values that already passed them can't fail. With
                # strongly coupled wings, whose angles change within the trials, every
                # meshing would be new and this saves nothing. The old code was:
                # octowrap: off
                # wing_meshes.append(
                #     _mesh_arrays.mesh_wing_arrays(
                #         self._mesh_plans[len(wing_meshes)], wing_parameters
                #     )
                # )
                # octowrap: on
                key = _step_parameters.wing_step_parameters_key(wing_parameters)
                cached = self._wing_mesh_cache[wing_index]
                if cached is not None and cached[0] == key:
                    wing_mesh = cached[1]
                else:
                    wing_mesh = _mesh_arrays.mesh_wing_arrays(
                        self._mesh_plans[wing_index], wing_parameters
                    )
                    self._wing_mesh_cache[wing_index] = (key, wing_mesh)
                wing_meshes.append(wing_mesh)
                wingsCg_GP1_CgP1.append(airplane_parameters.Cg_GP1_CgP1)
        return wing_meshes, wingsCg_GP1_CgP1

    def _build_step_geometry_at(self, step: int) -> None:
        """Builds the array path's geometry at a given time step, stores it, and writes
        its bound ring vortex corners into the per step lists, as
        _initialize_panel_vortices_at does on the object path.

        It replaces the object path of _initialize_panel_vortices_at.

        It exists because the object path's _initialize_panel_vortices_at builds a
        RingVortex object on every Panel. The array path builds the time step's geometry
        instead, and writes only the corners the rest of the run reads.

        Building a time step's geometry discards any older than the time step before the
        previous one.

        :param step: The time step.
        :return: None
        """
        assert self._layout_plan is not None
        assert self._step_geometries is not None
        wing_meshes, wingsCg_GP1_CgP1 = self._wing_meshes_at(step)

        # The OperatingPoint is fetched through _operating_point_at, as on the object
        # path, so the strongly coupled free flight solvers can supply a trial
        # OperatingPoint.
        last_geometry = None
        if step > 0:
            last_geometry = self._step_geometries[step - 1]
        vInf_GP1__E = self._operating_point_at(step).vInf_GP1__E

        # Changed for speed: a free flight time step's coupling trials each build the
        # next time step's geometry, from the same WingMeshes (the mesh cache returns
        # the same objects for unchanged Wings), the same CGs, and the same previous
        # geometry, so only the trailing edge back corners, which follow the trial's
        # freestream velocity, differ. When this build's inputs are the last full
        # build's, rebuild_step_geometry_for_freestream reuses it and finds only those
        # corners, with build_step_geometry's own formulas, so the result is bit for bit
        # the same. The old code always called build_step_geometry.
        wingsCg_bytes = b"".join(
            np.ascontiguousarray(Cg_GP1_CgP1, dtype=float).tobytes()
            for Cg_GP1_CgP1 in wingsCg_GP1_CgP1
        )
        last_build = self._last_step_geometry_build
        if (
            last_build is not None
            and last_build[0] == step
            and len(last_build[1]) == len(wing_meshes)
            and all(
                cached is wing_mesh
                for cached, wing_mesh in zip(last_build[1], wing_meshes)
            )
            and last_build[2] == wingsCg_bytes
            and last_build[3] is last_geometry
        ):
            geometry = _step_geometry.rebuild_step_geometry_for_freestream(
                self._layout_plan,
                last_build[4],
                vInf_GP1__E,
                self.delta_time,
                last_geometry,
            )
        else:
            geometry = _step_geometry.build_step_geometry(
                self._layout_plan,
                wing_meshes,
                wingsCg_GP1_CgP1,
                vInf_GP1__E,
                self.delta_time,
                last_geometry,
            )
            self._last_step_geometry_build = (
                step,
                tuple(wing_meshes),
                wingsCg_bytes,
                last_geometry,
                geometry,
            )
        self._step_geometries[step] = geometry
        for old_step in [key for key in self._step_geometries if key < step - 2]:
            del self._step_geometries[old_step]

        self._listStackFrbrvp_GP1_CgP1[step][:] = geometry.stackFrbrvp_GP1_CgP1
        self._listStackFlbrvp_GP1_CgP1[step][:] = geometry.stackFlbrvp_GP1_CgP1
        self._listStackBlbrvp_GP1_CgP1[step][:] = geometry.stackBlbrvp_GP1_CgP1
        self._listStackBrbrvp_GP1_CgP1[step][:] = geometry.stackBrbrvp_GP1_CgP1

    def _get_steady_problem_at(self, step: int) -> problems.SteadyProblem:
        """Gets the SteadyProblem at a given time step.

        Dynamic dispatch is used with _CoreUnsteadyProblems to provide different ways of
        accessing SteadyProblems based on the solver type without added code
        duplication. However, other methods must behave the same way regardless of
        solver type.

        :param step: The time step of the desired SteadyProblem.
        :return: The SteadyProblem at the given time step.
        """
        return self.steady_problems[step]

    def _operating_point_at(self, step: int) -> operating_point.OperatingPoint:
        """Gets the OperatingPoint to use for a given time step's geometry and wake.

        By default this is the OperatingPoint of the SteadyProblem at that step. It is a
        separate dynamic dispatch point so coupled subclasses can supply an
        OperatingPoint other than the one bound to a committed SteadyProblem. The
        strongly coupled free-flight solver overrides it during a sub-iteration to
        supply the trial OperatingPoint for the next step, whose canonical SteadyProblem
        has not yet been committed.

        :param step: The time step of the desired OperatingPoint.
        :return: The OperatingPoint to use at the given time step.
        """
        return self._get_steady_problem_at(step).operating_point

    def _initialize_panel_vortices_at(self, step: int) -> None:
        """Calculates the bound ring vortex corner positions at a given time step and
        stores them in the per step list arrays.

        :param step: The time step at which to initialize the Panels' bound ring vortex
            corner positions.
        :return: None
        """
        # Changed for the arrays rewrite: the array path builds the time step's
        # geometry, including its ring vortex corners, as arrays.
        if self._use_arrays:
            self._build_step_geometry_at(step)
            return

        steady_problem = self._get_steady_problem_at(step)

        # Find the freestream velocity (in the first Airplane's geometry axes, observed
        # from the Earth frame) at this time step. The OperatingPoint is fetched through
        # _operating_point_at so the strongly coupled free-flight solver can supply the
        # trial OperatingPoint for an as-yet-uncommitted next step.
        this_operating_point = self._operating_point_at(step)
        vInf_GP1__E = this_operating_point.vInf_GP1__E

        stackFr = self._listStackFrbrvp_GP1_CgP1[step]
        stackFl = self._listStackFlbrvp_GP1_CgP1[step]
        stackBl = self._listStackBlbrvp_GP1_CgP1[step]
        stackBr = self._listStackBrbrvp_GP1_CgP1[step]

        # Iterate through this SteadyProblem's Airplanes' Wings.
        global_panel_position = 0
        for airplane_id, airplane in enumerate(steady_problem.airplanes):
            for wing_id, wing in enumerate(airplane.wings):
                _num_spanwise_panels = wing.num_spanwise_panels
                assert _num_spanwise_panels is not None

                _panels = wing.panels
                assert _panels is not None

                # Iterate through the Wing's chordwise and spanwise positions.
                for chordwise_position in range(wing.num_chordwise_panels):
                    for spanwise_position in range(_num_spanwise_panels):
                        # Pull the Panel out of the Wing's 2D ndarray of Panels.
                        panel: _panel.Panel = _panels[
                            chordwise_position, spanwise_position
                        ]

                        _Flbvp_GP1_CgP1 = panel.Flbvp_GP1_CgP1
                        assert _Flbvp_GP1_CgP1 is not None

                        _Frbvp_GP1_CgP1 = panel.Frbvp_GP1_CgP1
                        assert _Frbvp_GP1_CgP1 is not None

                        # Front bound ring vortex corner points coincide with the
                        # Panel's front bound vortex points.
                        Flrvp_GP1_CgP1 = _Flbvp_GP1_CgP1
                        Frrvp_GP1_CgP1 = _Frbvp_GP1_CgP1

                        # Define the location of the back left and back right bound ring
                        # vortex points based on whether the Panel is along the trailing
                        # edge.
                        if not panel.is_trailing_edge:
                            next_chordwise_panel: _panel.Panel = _panels[
                                chordwise_position + 1, spanwise_position
                            ]

                            _nextFlbvp_GP1_CgP1 = next_chordwise_panel.Flbvp_GP1_CgP1
                            assert _nextFlbvp_GP1_CgP1 is not None

                            _nextFrbvp_GP1_CgP1 = next_chordwise_panel.Frbvp_GP1_CgP1
                            assert _nextFrbvp_GP1_CgP1 is not None

                            Blrvp_GP1_CgP1 = _nextFlbvp_GP1_CgP1
                            Brrvp_GP1_CgP1 = _nextFrbvp_GP1_CgP1
                        else:
                            # As these vertices are directly behind the trailing edge,
                            # they are spaced back from their Panel's vertex by one
                            # quarter of the distance traveled by the trailing edge
                            # during a time step. This is to more accurately predict
                            # drag. More information can be found on pages 37-39 of
                            # "Modeling of aerodynamic forces in flapping flight with
                            # the Unsteady Vortex Lattice Method" by Thomas Lambert.
                            if step == 0:
                                _Blpp_GP1_CgP1 = panel.Blpp_GP1_CgP1
                                assert _Blpp_GP1_CgP1 is not None

                                _Brpp_GP1_CgP1 = panel.Brpp_GP1_CgP1
                                assert _Brpp_GP1_CgP1 is not None

                                Blrvp_GP1_CgP1 = (
                                    _Blpp_GP1_CgP1
                                    + vInf_GP1__E * self.delta_time * 0.25
                                )
                                Brrvp_GP1_CgP1 = (
                                    _Brpp_GP1_CgP1
                                    + vInf_GP1__E * self.delta_time * 0.25
                                )
                            else:
                                last_steady_problem = self._get_steady_problem_at(
                                    step - 1
                                )
                                last_airplane = last_steady_problem.airplanes[
                                    airplane_id
                                ]
                                last_wing = last_airplane.wings[wing_id]

                                _last_panels = last_wing.panels
                                assert _last_panels is not None

                                last_panel: _panel.Panel = _last_panels[
                                    chordwise_position, spanwise_position
                                ]

                                _thisBlpp_GP1_CgP1 = panel.Blpp_GP1_CgP1
                                assert _thisBlpp_GP1_CgP1 is not None

                                _lastBlpp_GP1_CgP1 = last_panel.Blpp_GP1_CgP1
                                assert _lastBlpp_GP1_CgP1 is not None

                                # Subtract (thisBlpp_GP1_CgP1 - lastBlpp_GP1_CgP1) /
                                # self.delta_time from vInf_GP1__E to get the apparent
                                # fluid velocity due to motion (observed from the Earth
                                # frame, in the first Airplane's geometry axes). This is
                                # the vector pointing opposite the velocity from motion.
                                Blrvp_GP1_CgP1 = (
                                    _thisBlpp_GP1_CgP1
                                    + (
                                        vInf_GP1__E
                                        - (_thisBlpp_GP1_CgP1 - _lastBlpp_GP1_CgP1)
                                        / self.delta_time
                                    )
                                    * self.delta_time
                                    * 0.25
                                )

                                _thisBrpp_GP1_CgP1 = panel.Brpp_GP1_CgP1
                                assert _thisBrpp_GP1_CgP1 is not None

                                _lastBrpp_GP1_CgP1 = last_panel.Brpp_GP1_CgP1
                                assert _lastBrpp_GP1_CgP1 is not None

                                Brrvp_GP1_CgP1 = (
                                    _thisBrpp_GP1_CgP1
                                    + (
                                        vInf_GP1__E
                                        - (_thisBrpp_GP1_CgP1 - _lastBrpp_GP1_CgP1)
                                        / self.delta_time
                                    )
                                    * self.delta_time
                                    * 0.25
                                )

                        stackFr[global_panel_position, :] = Frrvp_GP1_CgP1
                        stackFl[global_panel_position, :] = Flrvp_GP1_CgP1
                        stackBl[global_panel_position, :] = Blrvp_GP1_CgP1
                        stackBr[global_panel_position, :] = Brrvp_GP1_CgP1

                        global_panel_position += 1
