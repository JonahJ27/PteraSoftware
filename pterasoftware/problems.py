"""Contains the SteadyProblem, UnsteadyProblem, AeroelasticUnsteadyProblem, and
FreeFlightUnsteadyProblem classes."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from . import (
    _core,
    _fixed_point_relaxation,
    _loads_arrays,
    _logging,
    _mujoco_model,
    _panel,
    _parameter_validation,
    _private_access,
    _springs_arrays,
    _step_parameters,
    _transformations,
    _wake_arrays,
)
from . import approximations as approximations_mod
from . import geometry, movements
from . import operating_point as operating_point_mod
from . import run_checks as run_checks_mod
from .movements import aeroelastic_movement as aeroelastic_movement_mod
from .movements import aeroelastic_wing_movement as aeroelastic_wing_movement_mod
from .movements import free_flight_movement

if TYPE_CHECKING:
    from ._coupled_unsteady_ring_vortex_lattice_method import (
        CoupledUnsteadyRingVortexLatticeMethodSolver,
    )
    from .aeroelastic_unsteady_ring_vortex_lattice_method import (
        AeroelasticUnsteadyRingVortexLatticeMethodSolver,
    )
    from .free_flight_aeroelastic_unsteady_ring_vortex_lattice_method import (
        FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver,
    )
    from .free_flight_unsteady_ring_vortex_lattice_method import (
        FreeFlightUnsteadyRingVortexLatticeMethodSolver,
    )

_logger = _logging.get_logger("problems")

# These are the permitted top-level keys for FreeFlightUnsteadyProblem's extra_xml
# injection-point dict. Each maps to an XML fragment that MuJoCoModel injects into the
# generated model XML at the matching location.
_EXTRA_XML_INJECTION_POINTS = frozenset(
    {"default", "asset", "visual", "worldbody", "body"}
)

# These are the permitted values for FreeFlightUnsteadyProblem's integrator parameter.
# Each names a MuJoCo numerical integrator that MuJoCoModel sets in the generated model
# XML's option element.
_MUJOCO_INTEGRATORS = frozenset({"Euler", "RK4", "implicit", "implicitfast"})

# These are the strongly coupled free-flight sub-iteration tunables. The relative and
# absolute tolerances form the mixed convergence test on the nondimensionalized state
# residual. The divergence tolerance guards the Aitken relaxation factor against a
# collapsing denominator. The initial relaxation factor under-relaxes the first update
# before the Aitken formula takes over.
_SUBITERATION_RELATIVE_TOLERANCE = 1e-6
_SUBITERATION_ABSOLUTE_TOLERANCE = 1e-10
_SUBITERATION_DIVERGENCE_TOLERANCE = 1e-20
_SUBITERATION_INITIAL_RELAXATION_FACTOR = 0.5

# These are the bounds of the relaxation factor that a free flight problem whose
# Approximations has adaptive_relaxation carries from one free flight time step to the
# next. When a time step's last Aitken factor is within them, the next time step's first
# sub-iteration update uses it instead of _SUBITERATION_INITIAL_RELAXATION_FACTOR. When
# it is outside them, the next time step starts again at
# _SUBITERATION_INITIAL_RELAXATION_FACTOR, because a factor above 1.0 would over-relax
# the first update (the stability concern of docs/STRONG_COUPLING.md, Section 9), and a
# factor below 0.1 (or negative) means the previous time step behaved unusually, so it
# says little about the next one. On the FAAV the last Aitken factor stayed between 0.85
# and 1.01, so it is carried on almost every time step.
_ADAPTIVE_RELAXATION_MIN_FACTOR = 0.1
_ADAPTIVE_RELAXATION_MAX_FACTOR = 1.0

# These are tolerances for the torsional spring-damper ODE integration in
# _spring_numerical_ode. They are a few orders of magnitude stricter than scipy's
# defaults because the integration is re-seeded from the previous state at every outer
# time step, so its local errors compound across a simulation, and because a loose
# absolute tolerance would swamp small torsional responses. The absolute tolerance
# bounds both state components, the torsional angle (radians) and its time derivative
# (rad/s). Loosen these only for local debugging (for example, a nearly massless wing
# makes the ODE stiff and the strict tolerances expensive).
_SPRING_ODE_RELATIVE_TOLERANCE = 1e-6
_SPRING_ODE_ABSOLUTE_TOLERANCE_RAD = 1e-9

# This is the number of evenly spaced samples of the forcing that _spring_analytical_ode
# takes within a time step. It treats the forcing as linear between them, so its error
# on a smooth forcing shrinks with the square of this count. A FlapDrive's flap angular
# acceleration is sampled at the same points and is linear between them, so the
# analytical solve is exact for it. flap_driven_aeroelastic_unsteady_problem.py defines
# its _FLAP_ACCELERATION_SAMPLES as this constant, so changing this one changes both.
_SPRING_FORCING_SAMPLES = 100


def _validate_approximations(
    approximations: object,
) -> approximations_mod.Approximations:
    """Validates a free flight problem's approximations parameter.

    :param approximations: The value to validate. It must be an Approximations or None.
    :return: The Approximations, or a default (exact) Approximations if it was None.
    """
    # None means "no approximations". Replace it with a default Approximations, whose
    # every option is the exact behavior (adaptive_relaxation is False and
    # coupling_relative_tolerance is _SUBITERATION_RELATIVE_TOLERANCE), so the problem's
    # _approximations slot always holds an Approximations. The coupling loops can then
    # read its options directly, without checking for None, and still behave exactly as
    # they did before this parameter existed.
    if approximations is None:
        return approximations_mod.Approximations()

    # Anything else must already be an Approximations. A bool or a number here is most
    # likely a user passing one option directly (for example approximations=True), so
    # refuse it instead of guessing which option was meant.
    if not isinstance(approximations, approximations_mod.Approximations):
        raise TypeError("approximations must be an Approximations or None.")

    # An Approximations validates its own options when it is built, and it is immutable,
    # so it can be stored as is, without a copy.
    return approximations


def _attitude_increment(
    R_pas_E_to_BP1: np.ndarray, R_reference_pas_E_to_BP1: np.ndarray
) -> np.ndarray:
    """Returns an attitude's turn from a reference attitude as a rotation vector, in
    radians: the rotation vector of R_pas_E_to_BP1 @ R_reference_pas_E_to_BP1.T.

    It exists so the free flight sub-iteration's attitude block works at any
    orientation. It replaces the block's intrinsic zyx Euler angles, which are singular
    at a pitch of +/- 90 degrees and jump between branches past it, so a relaxation
    blending two trials on either side of the pole gave a meaningless attitude. Within
    one time step the turn from the step's snapshot is small, far from the rotation
    vector's own singularity at a half turn.

    :param R_pas_E_to_BP1: A (3,3) ndarray of floats representing the attitude, the
        passive rotation matrix from Earth axes to the first Airplane's body axes.
    :param R_reference_pas_E_to_BP1: A (3,3) ndarray of floats representing the
        reference attitude, in the same form.
    :return: A (3,) ndarray of floats representing the rotation vector, in radians.
    """
    return np.asarray(
        Rotation.from_matrix(R_pas_E_to_BP1 @ R_reference_pas_E_to_BP1.T).as_rotvec(),
        dtype=float,
    )


def _attitude_from_increment(
    attitudeIncrement: np.ndarray, R_reference_pas_E_to_BP1: np.ndarray
) -> np.ndarray:
    """Returns the attitude a rotation vector turns a reference attitude to, the inverse
    of _attitude_increment.

    It exists for the same reason as _attitude_increment, whose rotation vectors it
    turns back into attitudes.

    :param attitudeIncrement: A (3,) ndarray of floats representing the rotation vector,
        in radians.
    :param R_reference_pas_E_to_BP1: A (3,3) ndarray of floats representing the
        reference attitude, the passive rotation matrix from Earth axes to the first
        Airplane's body axes.
    :return: A (3,3) ndarray of floats representing the attitude, in the same form.
    """
    return np.asarray(
        Rotation.from_rotvec(attitudeIncrement).as_matrix() @ R_reference_pas_E_to_BP1,
        dtype=float,
    )


def _validate_run_checks(run_checks: object) -> run_checks_mod.RunChecks:
    """Validates a free flight problem's run_checks parameter.

    :param run_checks: The value to validate. It must be a RunChecks or None.
    :return: The RunChecks, a default one (the measured thresholds) if run_checks was
        None.
    """
    if run_checks is None:
        return run_checks_mod.RunChecks()
    if not isinstance(run_checks, run_checks_mod.RunChecks):
        raise TypeError("run_checks must be a RunChecks or None.")
    return run_checks


def _advance_or_stop(
    advance: Callable[[], _mujoco_model.MuJoCoState],
    solver: object,
    step: int,
    iteration: int,
    trial_operating_point: operating_point_mod.OperatingPoint,
) -> _mujoco_model.MuJoCoState:
    """Advances a free flight coupling's body, and stops the run with a
    CouplingDivergedError if the dynamics fail or give a state that isn't finite.

    It exists so a coupling that diverges (a breakdown's loads driving a trial's body
    somewhere the dynamics can't follow) stops the run with a message naming where,
    rather than with an error from deep in the dynamics, such as a motor model's
    rejection of a NaN velocity (see run_checks.CouplingDivergedError).

    :param advance: Advances the body and returns its state.
    :param solver: The run's solver, for the time step's condition number.
    :param step: The current time step (the coupling solves the next one).
    :param iteration: The sub-iteration (0 for the seed step).
    :param trial_operating_point: The OperatingPoint whose loads the body is advanced
        under, for the message.
    :return: The body's state.
    """
    cause: BaseException | None = None
    try:
        state = advance()
    except run_checks_mod.RunStoppedError:
        raise
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        cause = error
    else:
        finite = all(
            bool(np.all(np.isfinite(state[key])))
            for key in (
                "position_E_Eo",
                "R_pas_E_to_BP1",
                "velocity_E__E",
                "omegas_BP1__E",
            )
        )
        if finite:
            return state
    condition_numbers = getattr(solver, "_step_condition_numbers", {})
    condition_number = condition_numbers.get(step + 1)
    point = trial_operating_point
    message = (
        f"The free flight coupling of time step {step + 1} diverged at sub-iteration "
        f"{iteration}: the body's dynamics "
        + (
            f"failed ({type(cause).__name__}: {cause})"
            if cause is not None
            else "gave a state that isn't finite"
        )
        + ", so the run stopped there. The trial's flight state: "
        + run_checks_mod.flight_state_text(
            point.vCg__E,
            point.alpha,
            point.beta,
            point.angles_E_to_BP1_izyx,
            point.omegas_BP1__E,
        )
        + (
            ". The time step's largest bound system condition number so far: "
            f"{condition_number:.3g}"
            if condition_number is not None
            else ""
        )
        + ". A breakdown of the UVLM's solve (see RunChecks) is the usual cause."
    )
    raise run_checks_mod.CouplingDivergedError(message) from cause


def _first_relaxation_factor(
    approximations: approximations_mod.Approximations,
    carried_relaxation_factor: float | None,
) -> float:
    """Returns the relaxation factor for a free flight time step's first sub-iteration
    update.

    Without adaptive_relaxation, or before any factor has been carried, this is
    _SUBITERATION_INITIAL_RELAXATION_FACTOR, so the default behavior is unchanged. With
    adaptive_relaxation, it is the factor carried from the previous free flight time
    step (see _relaxation_factor_to_carry).

    :param approximations: The problem's Approximations.
    :param carried_relaxation_factor: The factor carried from the previous free flight
        time step, or None if there is none.
    :return: The relaxation factor for the first update.
    """
    # The first update of a free flight time step can't use the Aitken formula, which
    # needs the residuals of two earlier sub-iterations, so it needs a factor from
    # somewhere else.
    #
    # With adaptive_relaxation, use the factor carried from the previous free flight
    # time step: the last Aitken factor that time step computed, which is the damping
    # the iteration measured on this vehicle one time step ago. carried is None on the
    # first free flight time step (nothing has been carried yet) and after a time step
    # whose last Aitken factor was out of bounds (see _relaxation_factor_to_carry), and
    # then the conservative initial factor is used instead.
    if approximations.adaptive_relaxation and carried_relaxation_factor is not None:
        return carried_relaxation_factor

    # Otherwise, use the fixed initial factor, 0.5 (docs/STRONG_COUPLING.md, Section 9).
    # Without adaptive_relaxation this is the only path, so the default behavior is the
    # same as before this function existed.
    return _SUBITERATION_INITIAL_RELAXATION_FACTOR


def _relaxation_factor_to_carry(
    approximations: approximations_mod.Approximations,
    last_aitken_factor: float | None,
    carried_relaxation_factor: float | None,
) -> float | None:
    """Returns the relaxation factor to carry from a free flight time step to the next
    one's first sub-iteration update.

    The last Aitken factor of a time step is carried if it is within
    [_ADAPTIVE_RELAXATION_MIN_FACTOR, _ADAPTIVE_RELAXATION_MAX_FACTOR]. If it is outside
    them, nothing is carried, so the next time step starts again at
    _SUBITERATION_INITIAL_RELAXATION_FACTOR. If the time step converged on its first
    trial, it computed no Aitken factor, so the factor it was carrying is kept.

    :param approximations: The problem's Approximations. Without adaptive_relaxation,
        nothing is ever carried.
    :param last_aitken_factor: The last Aitken factor the time step computed, including
        one computed on the iteration that converged (before it would have been
        applied), or None if it computed none.
    :param carried_relaxation_factor: The factor the time step started with, if it was a
        carried one, or None.
    :return: The factor to carry, or None to start the next time step at
        _SUBITERATION_INITIAL_RELAXATION_FACTOR.
    """
    # Without adaptive_relaxation, nothing is ever carried. Returning None keeps the
    # problem's _carried_relaxation_factor at None, so _first_relaxation_factor always
    # returns the fixed initial factor.
    if not approximations.adaptive_relaxation:
        return None

    # A time step that converged on its first trial (iteration 0) never computed an
    # Aitken factor, because the Aitken formula is only used from the second trial on.
    # It learned nothing new about the vehicle, so keep whatever it was carrying (a
    # factor from an earlier time step, or None).
    if last_aitken_factor is None:
        return carried_relaxation_factor

    # Carry the last Aitken factor if it is within [0.1, 1.0]. This includes the factor
    # computed on the iteration that converged, which was never applied: it is still the
    # best estimate of the damping this vehicle needs. On the FAAV it stays between
    # about 0.85 and 1.01, so it is carried on almost every time step.
    if (
        _ADAPTIVE_RELAXATION_MIN_FACTOR
        <= last_aitken_factor
        <= _ADAPTIVE_RELAXATION_MAX_FACTOR
    ):
        return last_aitken_factor

    # Out of bounds: above 1.0 the next time step's first update would over-relax (the
    # stability concern of docs/STRONG_COUPLING.md, Section 9), and below 0.1 (or
    # negative) the time step behaved unusually, so its factor says little about the
    # next one. Carry nothing, so the next time step starts again at the conservative
    # _SUBITERATION_INITIAL_RELAXATION_FACTOR, as the first free flight time step does.
    return None


def _spring_piece_map(
    spring_constant_rad: float,
    damping_constant_rad: float,
    torsional_inertia: float,
    piece_duration: float,
) -> np.ndarray:
    """Returns the exact map of the torsional spring-damper ODE across one piece of
    time over which the forcing changes linearly.

    Within the piece, the forcing is M(s) = M_start + dM * s / h, where s is the time
    since the piece started, h is the piece's duration, and dM = M_end - M_start is the
    piece's change in forcing. Augmenting the state (theta, d(theta)/dt) with two
    states that carry the forcing, M(s) and dM, gives z = (theta, d(theta)/dt, M, dM),
    which obeys z' = A @ z with

        [   0       1      0     0   ]   d(theta)/dt = d(theta)/dt
        [ -k / I  -c / I  1 / I  0   ]   d^2(theta)/dt^2 = (M - k * theta - c *
        [   0       0      0   1 / h ]                      d(theta)/dt) / I
        [   0       0      0     0   ]   dM/dt = dM / h, so M ramps by dM over h
                                          d(dM)/dt = 0, so dM stays constant

    where k, c, and I are the spring constant, the damping constant, and the torsional
    inertia. The system is linear with constant coefficients, so the exponential of A *
    h maps z at the start of the piece to z at its end exactly. Only its top two rows
    are returned, because the bottom two only carry the forcing along.

    The matrix exponential's rounding error grows with the size of A * h's entries, so
    it grows roughly in proportion to c / I for a light, strongly overdamped strip.
    Across a time step of 99 pieces, the relative error in theta is about 1e-14 for I
    = 1e-3 kg*m^2, 9e-12 for I = 1e-5 kg*m^2, 6e-10 for I = 1e-7 kg*m^2, and 8e-8 for I
    = 1e-9 kg*m^2 (with k = c = 1000.0 and a 0.005 s time step). That is far below the
    numerical solver's 1e-6 tolerance for real wings (the lightest strips of the FAAV's
    small wing are about 3e-9 kg*m^2), but it reaches about 1e-6 for strips near 1e-10
    kg*m^2. For strips that light, the closed form two-rate solution of the overdamped
    ODE would keep the error at rounding level.

    :param spring_constant_rad: The spring constant k (N*m/rad).
    :param damping_constant_rad: The damping constant c (N*m*s/rad).
    :param torsional_inertia: The strip's torsional inertia I (kg*m^2).
    :param piece_duration: The piece's duration h (s).
    :return: A (2, 4) ndarray of floats. Its rows give theta (radians) and
        d(theta)/dt (rad/s) at the end of the piece as linear combinations of theta,
        d(theta)/dt, M_start (N*m), and dM (N*m) at the start of the piece.
    """
    augmented_matrix = np.zeros((4, 4), dtype=float)
    augmented_matrix[0, 1] = 1.0
    augmented_matrix[1, 0] = -spring_constant_rad / torsional_inertia
    augmented_matrix[1, 1] = -damping_constant_rad / torsional_inertia
    augmented_matrix[1, 2] = 1.0 / torsional_inertia
    augmented_matrix[2, 3] = 1.0 / piece_duration
    return expm(augmented_matrix * piece_duration)[:2]


def _spring_sample_times(
    start_time: float, end_time: float
) -> tuple[np.ndarray, float]:
    """Returns the times at which the analytical spring solve samples its forcing within
    a time step, and the duration of each piece between them.

    Shared by AeroelasticUnsteadyProblem._spring_analytical_ode (one strip) and
    _solve_strips_analytically (all of a Wing's strips), so both sample at the same
    times.

    :param start_time: The start of the time step (s).
    :param end_time: The end of the time step (s).
    :return: A tuple of a (_SPRING_FORCING_SAMPLES,) ndarray of floats of evenly spaced
        sample times (s), from start_time to end_time, and the duration of each piece
        between consecutive samples (s).
    """
    sample_times = np.linspace(start_time, end_time, _SPRING_FORCING_SAMPLES)
    piece_duration = float(sample_times[1] - sample_times[0])
    return sample_times, piece_duration


def _advance_spring_strips(
    piece_maps: np.ndarray, moments: np.ndarray, states: np.ndarray
) -> np.ndarray:
    """Advances one or more strips' torsional spring-damper states exactly across a time
    step, piece by piece.

    Shared by AeroelasticUnsteadyProblem._spring_analytical_ode (one strip) and
    _solve_strips_analytically (all of a Wing's strips), so the stepping math lives in
    one place.

    Each piece takes a strip's (theta, d(theta)/dt, M_start, dM) at the start of the
    piece, where M_start is the piece's starting moment and dM is its change in moment
    across the piece, to (theta, d(theta)/dt) at the end of the piece, through the
    strip's piece map (see _spring_piece_map). All strips advance together with one
    np.einsum call per piece. It gives the same bits as each strip's own piece_map @
    vector product, while a hand written sum of the four products does not (it adds in a
    different order), so the einsum form must be kept.

    The solve keeps the analytical solver's two simplifications. The forcing is treated
    as linear between samples, which is exact for a FlapDrive's acceleration but an
    approximation for a smooth forcing such as a prescribed sinusoidal flap (see
    _spring_analytical_ode). And the piece maps' matrix exponentials lose accuracy for
    very light strips, reaching about 1e-6 relative error in theta near 1e-10 kg*m^2,
    where a closed form solution would be needed instead (see _spring_piece_map).
    Batching the strips changes neither.

    :param piece_maps: A (S, 2, 4) ndarray of floats of each strip's piece map.
    :param moments: A (S, _SPRING_FORCING_SAMPLES) ndarray of floats of each strip's
        total forcing (N*m) at each sample time.
    :param states: A (S, 2) ndarray of floats of each strip's angle (radians) and its
        time derivative (rad/s) at the start of the time step.
    :return: A (S, 2) ndarray of floats of each strip's angle (radians) and its time
        derivative (rad/s) at the end of the time step.
    """
    vectors = np.empty((states.shape[0], 4), dtype=float)
    vectors[:, :2] = states
    for piece in range(_SPRING_FORCING_SAMPLES - 1):
        vectors[:, 2] = moments[:, piece]
        vectors[:, 3] = moments[:, piece + 1] - moments[:, piece]
        vectors[:, :2] = np.einsum("sij,sj->si", piece_maps, vectors)
    return vectors[:, :2].copy()


class SteadyProblem:
    """A class used to contain steady aerodynamics problems."""

    __slots__ = (
        "_airplanes",
        "_operating_point",
        "_reynolds_numbers",
    )

    def __init__(
        self,
        airplanes: list[geometry.airplane.Airplane],
        operating_point: operating_point_mod.OperatingPoint,
    ) -> None:
        """The initialization method.

        :param airplanes: The list of the Airplanes for this SteadyProblem.
        :param operating_point: The OperatingPoint for this SteadyProblem.
        :return: None
        """
        # Validate and store immutable attributes.
        if not isinstance(airplanes, list):
            raise TypeError("airplanes must be a list.")
        if len(airplanes) < 1:
            raise ValueError("airplanes must have at least one element.")
        for airplane in airplanes:
            if not isinstance(airplane, geometry.airplane.Airplane):
                raise TypeError("Every element in airplanes must be an Airplane.")
        # Store as tuple to prevent external mutation via .append(), .pop(), etc.
        self._airplanes: tuple[geometry.airplane.Airplane, ...] = tuple(airplanes)

        if not isinstance(operating_point, operating_point_mod.OperatingPoint):
            raise TypeError("operating_point must be an OperatingPoint.")
        self._operating_point = operating_point

        # Initialize the caches for the properties derived from the immutable
        # attributes.
        self._reynolds_numbers: tuple[float, ...] | None = None

        # Validate that the first Airplane has Cg_GP1_CgP1 set to zeros.
        self._airplanes[0].validate_first_airplane_constraints()

        # Populate GP1_CgP1 coordinates for all Airplanes' Panels. This finds the
        # Panels' positions in the first Airplane's geometry axes, relative to the first
        # Airplane's CG based on their locally defined positions.
        for airplane in self._airplanes:
            # Compute the passive transformation matrix from this Airplane's local
            # geometry axes, relative to its CG, to the first Airplane's geometry axes,
            # relative to the first Airplane's CG.
            T_pas_G_Cg_to_GP1_CgP1 = airplane.T_pas_G_Cg_to_GP1_CgP1

            for wing in airplane.wings:
                assert wing.panels is not None

                # Changed for speed: each Panel's four corners used to be transformed
                # one vector at a time (the commented out loop below), four calls of
                # apply_T_to_vectors per Panel for every new SteadyProblem, which is
                # every time step of an unsteady run. Each call costs a few microseconds
                # of NumPy overhead for a 4 x 4 by 4 product. Gathering each corner of
                # all the Wing's Panels into one stack and transforming it once gives
                # the same bits for every Panel, because the gather copies the values
                # exactly and apply_T_to_vectors is one np.einsum that computes each
                # vector's product independently (checked byte for byte on random
                # stacks). Each Panel then gets its own row, which the set once property
                # makes read only.
                # octowrap: off
                # for panel in np.ravel(wing.panels):
                #     panel.Frpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                #         T_pas_G_Cg_to_GP1_CgP1, panel.Frpp_G_Cg, is_position=True
                #     )
                #     panel.Flpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                #         T_pas_G_Cg_to_GP1_CgP1, panel.Flpp_G_Cg, is_position=True
                #     )
                #     panel.Blpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                #         T_pas_G_Cg_to_GP1_CgP1, panel.Blpp_G_Cg, is_position=True
                #     )
                #     panel.Brpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                #         T_pas_G_Cg_to_GP1_CgP1, panel.Brpp_G_Cg, is_position=True
                #     )
                # octowrap: on
                panels = np.ravel(wing.panels)
                stackFrpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                    T_pas_G_Cg_to_GP1_CgP1,
                    np.array([panel.Frpp_G_Cg for panel in panels], dtype=float),
                    is_position=True,
                )
                stackFlpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                    T_pas_G_Cg_to_GP1_CgP1,
                    np.array([panel.Flpp_G_Cg for panel in panels], dtype=float),
                    is_position=True,
                )
                stackBlpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                    T_pas_G_Cg_to_GP1_CgP1,
                    np.array([panel.Blpp_G_Cg for panel in panels], dtype=float),
                    is_position=True,
                )
                stackBrpp_GP1_CgP1 = _transformations.apply_T_to_vectors(
                    T_pas_G_Cg_to_GP1_CgP1,
                    np.array([panel.Brpp_G_Cg for panel in panels], dtype=float),
                    is_position=True,
                )
                for panel_index, panel in enumerate(panels):
                    panel.Frpp_GP1_CgP1 = stackFrpp_GP1_CgP1[panel_index]
                    panel.Flpp_GP1_CgP1 = stackFlpp_GP1_CgP1[panel_index]
                    panel.Blpp_GP1_CgP1 = stackBlpp_GP1_CgP1[panel_index]
                    panel.Brpp_GP1_CgP1 = stackBrpp_GP1_CgP1[panel_index]

                # Changed for speed: compute this Wing's Panels' derived quantities
                # (legs, front bound vortex points, collocation points, unit normals,
                # and areas) once, as arrays from the same corner stacks, and store them
                # in the Panels' caches. Each Panel used to compute them one at a time
                # on first access through its properties, for every new Airplane, which
                # is every time step of an unsteady run. The stored values are
                # bit-identical to what the properties compute (see
                # set_derived_GP1_caches), so nothing that reads them changes.
                _panel.set_derived_GP1_caches(
                    panels,
                    stackFrpp_GP1_CgP1,
                    stackFlpp_GP1_CgP1,
                    stackBlpp_GP1_CgP1,
                    stackBrpp_GP1_CgP1,
                )

    # --- Immutable: read only properties ---
    @property
    def airplanes(self) -> tuple[geometry.airplane.Airplane, ...]:
        return self._airplanes

    @property
    def operating_point(self) -> operating_point_mod.OperatingPoint:
        return self._operating_point

    # --- Immutable derived: manual lazy caching ---
    @property
    def reynolds_numbers(self) -> tuple[float, ...]:
        """A tuple of Reynolds numbers, one for each Airplane in the SteadyProblem.

        The Reynolds number is calculated as: Re = (V x L) / nu, where V is the
        freestream speed, observed from the Earth frame (vCg__E from OperatingPoint,
        m/s), L is the characteristic length (c_ref from Airplane, m), and nu is the
        kinematic viscosity (nu from OperatingPoint, m^2/s).

        These Reynolds numbers only consider the freestream speed, not any apparent
        velocity due to prescribed motion, so be careful interpreting it for cases where
        this SteadyProblem corresponds to one time step in an UnsteadyProblem.

        :return: A tuple of Reynolds numbers, one for each Airplane.
        """
        if self._reynolds_numbers is None:
            v = self._operating_point.vCg__E
            nu = self._operating_point.nu

            reynolds_list = []
            for airplane in self._airplanes:
                c_ref = airplane.c_ref
                assert c_ref is not None, "Airplane c_ref must be set to calculate Re"
                re = (v * c_ref) / nu
                reynolds_list.append(re)

            # Store as tuple to prevent external mutation.
            self._reynolds_numbers = tuple(reynolds_list)
        return self._reynolds_numbers


class UnsteadyProblem(_core.CoreUnsteadyProblem):
    """A class used to contain unsteady aerodynamics problems.

    The solver populates the mutable load lists during simulation, with one entry per
    Airplane: the final lists for static motion, the final cycle averaged lists for
    cyclic motion, and the final cycle root mean squared lists for variable geometry
    problems. The lists with names ending in Forces_W, ForceCoefficients_W,
    Moments_W_CgP1, and MomentCoefficients_W_CgP1 hold the total force (in wind axes),
    the total moment (in wind axes, relative to the first Airplane's CG), and their
    coefficients. The lists with names ending in Forces_G, ForceCoefficients_G,
    Moments_G_Cg, MomentCoefficients_G_Cg, Moments_W_Cg, and MomentCoefficients_W_Cg
    hold the total force (in geometry axes), the total moment (in geometry axes,
    relative to the CG), the total moment (in wind axes, relative to the CG), and their
    coefficients. In these per-Airplane lists, the G and Cg IDs are used without an
    Airplane index to implicitly mean "in the entry's own Airplane's geometry axes" and
    "relative to the entry's own Airplane's CG". For the first Airplane's entries, the
    Moments_W_Cg and MomentCoefficients_W_Cg lists equal the Moments_W_CgP1 and
    MomentCoefficients_W_CgP1 lists.

    The named load properties derive the named load components and coefficients, as
    defined in AXES_POINTS_AND_FRAMES.md, from the wind axes lists. Each returns one
    float per Airplane, or an empty list until its source list has been populated.
    """

    __slots__ = (
        "_movement",
        "_steady_problems",
    )

    def __init__(
        self,
        movement: movements.movement.Movement,
        only_final_results: bool | np.bool = False,
    ) -> None:
        """The initialization method.

        :param movement: The Movement that contains this UnsteadyProblem's
            OperatingPointMovement and AirplaneMovements.
        :param only_final_results: Determines whether the Solver will only calculate
            loads for the final time step (for static Movements) or (for non static
            Movements) for will only calculate loads for the time steps in the final
            complete motion cycle (of the Movement's sub Movement with the longest
            period), which increases simulation speed. Can be a bool or a numpy bool and
            will be converted internally to a bool. The default is False.
        :return: None
        """
        # Validate and store the Movement before calling super().__init__() because the
        # Movement provides the parameters that the core class needs.
        if not isinstance(movement, movements.movement.Movement):
            raise TypeError("movement must be a Movement.")
        self._movement = movement

        # Delegate shared initialization (validation, first_averaging_step computation,
        # load list initialization) to the core class.
        super().__init__(
            only_final_results=only_final_results,
            delta_time=self._movement.delta_time,
            num_steps=self._movement.num_steps,
            max_wake_rows=self._movement.max_wake_rows,
            lcm_period=self._movement.lcm_period,
        )

        # Initialize an empty list to hold the SteadyProblems as they are generated.
        steady_problems_temp: list[SteadyProblem] = []

        # Iterate through the UnsteadyProblem's time steps.
        for step_id in range(self._num_steps):

            # Get the Airplanes and the OperatingPoint associated with this time step.
            these_airplanes = []
            for this_base_airplane in movement.airplanes:
                these_airplanes.append(this_base_airplane[step_id])
            this_operating_point = movement.operating_points[step_id]

            # Initialize the SteadyProblem at this time step.
            this_steady_problem = SteadyProblem(
                airplanes=these_airplanes, operating_point=this_operating_point
            )

            # Append this SteadyProblem to the temporary list.
            steady_problems_temp.append(this_steady_problem)

        # Store as tuple to prevent external mutation via .append(), .pop(), etc.
        self._steady_problems: tuple[SteadyProblem, ...] = tuple(steady_problems_temp)

    # --- Immutable: read only properties ---
    @property
    def movement(self) -> movements.movement.Movement:
        return self._movement

    @property
    def steady_problems(self) -> tuple[SteadyProblem, ...]:
        return self._steady_problems


class _ArrayStep:
    """A coupled problem's time step that an array path run solved without building its
    SteadyProblem, which is built from it the first time it is read.

    It exists because the array path builds no Airplanes during the run, so a time step
    is kept as what building it later needs: its OperatingPoint, and, once the run ends,
    its loads and its wake ring vortex corners. Its Airplane's step parameters are in
    the problem's record.

    **Contains the following attributes:**

    operating_point: The time step's OperatingPoint.

    loads: The time step's official StepLoads, or None if the time step finds no loads
    (or before the run ends).

    wake_corners: The time step's wake ring vortex corners (front left, front right,
    back left, and back right, each a (num_wake_vortices, 3) ndarray of floats in the
    solvers' wake order), or None at the first time step (or before the run ends).

    num_wake_rows: The number of chordwise wake rows each Wing has at the time step.

    wing_shapes: Each Wing's (num_chordwise_panels, num_spanwise_panels), in global Wing
    order.
    """

    __slots__ = (
        "operating_point",
        "loads",
        "wake_corners",
        "num_wake_rows",
        "wing_shapes",
    )

    def __init__(self, operating_point: operating_point_mod.OperatingPoint) -> None:
        """The initialization method.

        :param operating_point: The time step's OperatingPoint.
        :return: None
        """
        self.operating_point = operating_point
        self.loads: _loads_arrays.StepLoads | None = None
        self.wake_corners: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None
        self.num_wake_rows = 0
        self.wing_shapes: tuple[tuple[int, int], ...] = ()


def _write_step_results(
    steady_problem: SteadyProblem,
    loads: _loads_arrays.StepLoads | None,
    wake_corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    num_wake_rows: int,
    wing_shapes: tuple[tuple[int, int], ...],
) -> None:
    """Writes an array path run's results at one time step onto that time step's
    SteadyProblem's Airplanes, Wings, and Panels.

    It replaces the object path's writes during the run: process_solver_loads' writes of
    the loads onto the Panels and Airplanes, and the wake update's setting of each
    Wing's wake point grid.

    It exists because the array path writes no objects during the run, so a time step's
    objects get the results they would have carried when they are written (for a plain
    problem's Airplanes, when the run ends) or built (for a coupled problem's, when they
    are first read). It writes exactly what the object path writes.

    :param steady_problem: The time step's SteadyProblem.
    :param loads: The time step's official StepLoads, or None if it finds no loads.
    :param wake_corners: The time step's wake ring vortex corners (front left, front
        right, back left, and back right), or None if its Wings carry no wake point grid
        (the first time step).
    :param num_wake_rows: The number of chordwise wake rows each Wing has at the time
        step.
    :param wing_shapes: Each Wing's (num_chordwise_panels, num_spanwise_panels), in
        global Wing order.
    :return: None
    """
    wings = [wing for airplane in steady_problem.airplanes for wing in airplane.wings]
    if loads is not None:
        panels = np.array(
            [
                panel
                for wing in wings
                for panel in np.ravel(cast(np.ndarray, wing.panels))
            ],
            dtype=object,
        )
        _loads_arrays.apply_step_loads_to_objects(
            loads, panels, steady_problem.airplanes
        )
    if wake_corners is not None:
        grids = _wake_arrays.wake_grids_from_ring_vortices(
            wing_shapes, *wake_corners, num_wake_rows
        )
        for wing, grid in zip(wings, grids):
            wing.gridWrvp_GP1_CgP1 = grid


class _CoupledUnsteadyProblem(_core.CoreUnsteadyProblem):
    """A class for coupled unsteady aerodynamics problems.

    This class extends CoreUnsteadyProblem to manage SteadyProblems for coupled
    simulations where the geometry at each time step depends on the solver's results
    from previous time steps.
    """

    __slots__ = (
        "_movement",
        "_steady_problems",
        "_airplane_step_parameters",
    )

    def __init__(
        self,
        movement: _core.CoreMovement,
        initial_airplanes: list[geometry.airplane.Airplane],
        initial_operating_point: operating_point_mod.OperatingPoint,
    ) -> None:
        """The initialization method.

        Initializes the coupled unsteady problem with the first time step's geometry and
        the motion parameters from the provided CoreMovement.

        :param movement: A CoreMovement object that defines the motion parameters
            (delta_time, num_steps, max_wake_rows, lcm_period) for this problem.
        :param initial_airplanes: The list of Airplanes at the first time step.
        :param initial_operating_point: The OperatingPoint at the first time step.
        :return: None
        """
        self._movement = movement

        # Delegate shared initialization (validation, first_averaging_step computation,
        # load list initialization) to the core class. _CoupledUnsteadyProblems require
        # per step results to feed the coupling hook, so only_final_results is always
        # False.
        super().__init__(
            only_final_results=False,
            delta_time=self._movement.delta_time,
            num_steps=self._movement.num_steps,
            max_wake_rows=self._movement.max_wake_rows,
            lcm_period=self._movement.lcm_period,
        )

        # Coupled-specific state: a mutable list of SteadyProblems that grows as the
        # solver advances. Subclass initialize_next_problem overrides append to this
        # list. External code reads through the steady_problems tuple-view property to
        # preserve the read-only contract inherited from UnsteadyProblem. Seed with a
        # SteadyProblem built from the initial geometry so step zero is always ready.
        # Changed for the arrays rewrite (step 7): an array path run appends an
        # _ArrayStep instead, which is built into its SteadyProblem the first time it is
        # read (see _built_steady_problem).
        self._steady_problems: list[SteadyProblem | _ArrayStep] = [
            SteadyProblem(
                airplanes=initial_airplanes,
                operating_point=initial_operating_point,
            )
        ]

        # The AirplaneStepParameters each time step's (first) Airplane is built from,
        # keyed by time step, which the solvers' array path meshes instead of reading
        # the Airplanes. The subclasses record them as they build each time step's
        # Airplane. An array path run also builds its time steps' SteadyProblems from
        # them when they are first read. They aren't saved in .psz files (saving builds
        # every time step first), and a loaded problem has None here.
        self._airplane_step_parameters: (
            dict[int, _step_parameters.AirplaneStepParameters] | None
        ) = {}

    # --- Immutable: read only properties ---
    @property
    def movement(self) -> _core.CoreMovement:
        return self._movement

    @property
    def steady_problems(self) -> tuple[SteadyProblem, ...]:
        # Changed for the arrays rewrite (step 7): an array path run's time steps are
        # built the first time they are read. The old code was:
        # return tuple(self._steady_problems)
        return tuple(
            self._built_steady_problem(step)
            for step in range(len(self._steady_problems))
        )

    def get_operating_point(self, step: int) -> operating_point_mod.OperatingPoint:
        """Gets the OperatingPoint at a given time step, without building its
        SteadyProblem.

        It exists because the array path's solver reads each time step's OperatingPoint
        during the run, and an array path run's time steps aren't built until they are
        read.

        :param step: The time step index (zero indexed). Must be greater than or equal
            to zero and less than the number of time steps initialized so far.
        :return: The OperatingPoint at the specified time step.
        """
        step = _parameter_validation.int_in_range_return_int(
            step, "step", 0, True, len(self._steady_problems), False
        )
        return self._steady_problems[step].operating_point

    def _append_array_step(
        self, operating_point: operating_point_mod.OperatingPoint
    ) -> None:
        """Appends the next time step as an _ArrayStep, on the array path.

        It replaces appending the next time step's SteadyProblem, which the array path
        builds only when it is first read.

        It exists so every subclass appends an array path time step the same way. Its
        step parameters must already be recorded.

        :param operating_point: The next time step's OperatingPoint.
        :return: None
        """
        self._steady_problems.append(_ArrayStep(operating_point))

    def _store_array_results(
        self,
        step: int,
        loads: _loads_arrays.StepLoads | None,
        wake_corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        num_wake_rows: int,
        wing_shapes: tuple[tuple[int, int], ...],
    ) -> None:
        """Keeps an array path run's results at one time step, for building its
        SteadyProblem later, or writes them now if it is already built.

        It replaces writing the results onto the time step's objects, which the array
        path's solver does for a plain problem.

        It exists because the solver hands every time step's results to the problem when
        the run ends, and a coupled problem's time steps are built only when they are
        read. The first time step's SteadyProblem is built when the problem is created,
        so its results are written onto it here.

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
        entry = self._steady_problems[step]
        if isinstance(entry, _ArrayStep):
            entry.loads = loads
            entry.wake_corners = wake_corners
            entry.num_wake_rows = num_wake_rows
            entry.wing_shapes = wing_shapes
            return
        _write_step_results(entry, loads, wake_corners, num_wake_rows, wing_shapes)

    def _built_steady_problem(self, step: int) -> SteadyProblem:
        """Returns the SteadyProblem at a given time step, building it first if an array
        path run left it unbuilt.

        It replaces building each time step's SteadyProblem during the run, which the
        object path does.

        It exists because the array path builds no Airplanes during the run. A time step
        is built from its recorded step parameters with its Airplane movement's
        _airplane_from_parameters (the object path's builder), so its Airplane is
        exactly the object path's, and its loads and wake point grids are written onto
        it as the object path writes them. The built SteadyProblem replaces the
        _ArrayStep, so it is built once.

        :param step: The time step.
        :return: The SteadyProblem.
        """
        entry = self._steady_problems[step]
        if isinstance(entry, SteadyProblem):
            return entry
        airplane = self._array_step_airplane(step)
        steady_problem = SteadyProblem(
            airplanes=[airplane], operating_point=entry.operating_point
        )
        _write_step_results(
            steady_problem,
            entry.loads,
            entry.wake_corners,
            entry.num_wake_rows,
            entry.wing_shapes,
        )
        self._steady_problems[step] = steady_problem
        return steady_problem

    def _array_step_airplane(self, step: int) -> geometry.airplane.Airplane:
        """Returns the first Airplane of an array path run's time step, for building its
        SteadyProblem when it is first read.

        It replaces the Airplane the object path builds for the time step during the
        run.

        It exists so a subclass can give the same Airplane the object path uses. By
        default it is built from the time step's recorded step parameters with the
        object path's builder.

        :param step: The time step.
        :return: The Airplane.
        """
        # noinspection PyProtectedMember
        return self._step_airplane_movement()._airplane_from_parameters(
            self.get_airplane_step_parameters(step)
        )

    def _step_airplane_movement(self) -> _core.CoreAirplaneMovement:
        """Returns the movement of the first Airplane, whose _airplane_from_parameters
        builds each time step's Airplane from its step parameters.

        It exists so _built_steady_problem can build a time step's Airplane with the
        builder each subclass uses.

        :return: The first Airplane's movement.
        """
        raise NotImplementedError(
            "Subclasses that run on the array path must override "
            "_step_airplane_movement."
        )

    def _build_loaded_airplane(
        self, step: int, loads: _loads_arrays.StepLoads | None
    ) -> geometry.airplane.Airplane:
        """Builds a time step's first Airplane from its step parameters and writes the
        given loads onto it.

        It replaces passing the solver's current (or coupling trial) Airplane, which the
        object path builds during the run, to the public external_loads_fn.

        It exists because the array path builds no Airplanes during the run, but the
        external_loads_fn takes one. It is called only when an external_loads_fn is
        given, so a run without one builds no Airplane.

        :param step: The time step whose geometry the Airplane has.
        :param loads: The StepLoads to write onto it, or None for none.
        :return: The Airplane.
        """
        # noinspection PyProtectedMember
        airplane = self._step_airplane_movement()._airplane_from_parameters(
            self.get_airplane_step_parameters(step)
        )
        if loads is not None:
            panels = np.array(
                [
                    panel
                    for wing in airplane.wings
                    for panel in np.ravel(cast(np.ndarray, wing.panels))
                ],
                dtype=object,
            )
            _loads_arrays.apply_step_loads_to_objects(loads, panels, (airplane,))
        return airplane

    def _record_airplane_step_parameters(
        self, step: int, parameters: _step_parameters.AirplaneStepParameters
    ) -> None:
        """Records the AirplaneStepParameters the first Airplane at a given time step is
        built from.

        It exists so every subclass records them the same way, for
        get_airplane_step_parameters to return to the array path.

        :param step: The time step.
        :param parameters: The AirplaneStepParameters.
        :return: None
        """
        assert self._airplane_step_parameters is not None
        self._airplane_step_parameters[step] = parameters

    def get_airplane_step_parameters(
        self, step: int
    ) -> _step_parameters.AirplaneStepParameters:
        """Gets the AirplaneStepParameters the first Airplane at a given time step was
        built from.

        It exists because a coupled problem's geometry at each time step depends on the
        run, so the array path can't get it from the movement. The coupled solver meshes
        each time step from the values recorded here.

        :param step: The time step. Its Airplane must already have been built.
        :return: The AirplaneStepParameters.
        """
        if self._airplane_step_parameters is None or step not in (
            self._airplane_step_parameters
        ):
            raise ValueError(
                f"The Airplane at time step {step} hasn't been built from recorded "
                f"step parameters."
            )
        return self._airplane_step_parameters[step]

    def get_steady_problem(self, step: int) -> SteadyProblem:
        """Get the SteadyProblem at a given time step.

        :param step: The time step index (zero indexed). Must be greater than or equal
            to zero and less than the total number of time steps.
        :return: The SteadyProblem at the specified time step.
        """
        step = _parameter_validation.int_in_range_return_int(
            step, "step", 0, True, len(self._steady_problems), False
        )

        # Changed for the arrays rewrite (step 7): an array path run's time steps are
        # built the first time they are read. The old code was:
        # return self._steady_problems[step]
        return self._built_steady_problem(step)

    def initialize_next_problem(
        self,
        solver: CoupledUnsteadyRingVortexLatticeMethodSolver,
        step: int,
    ) -> None:
        """Initialize the next time step's SteadyProblem and perform per step work.

        Subclasses must override this method. It is invoked by the solver on every step,
        so subclasses are responsible for guarding any work that depends on a next step
        existing (such as building the next SteadyProblem) with step < self.num_steps -
        1. Per step work that should run on every step (such as recording the current
        step's loads) belongs outside that guard.

        :param solver: The solver driving this problem, which provides the aerodynamic
            data from the current time step.
        :param step: The current time step index (zero indexed).
        :return: None
        :raises NotImplementedError: Always. Subclasses must override this method.
        """
        raise NotImplementedError("Subclasses must implement initialize_next_problem.")


class FreeFlightUnsteadyProblem(_CoupledUnsteadyProblem):
    """A class used to contain problems with coupled unsteady aerodynamics and rigid
    body dynamics."""

    __slots__ = (
        "_I_BP1_CgP1",
        "_mass",
        "_external_loads_fn",
        "_external_loads_validated",
        "_k_max",
        "_mujoco_model",
        "_approximations",
        "_carried_relaxation_factor",
        "_run_checks",
        "run_check_angles_of_attack_deg",
        "run_check_largest_strengths",
        "run_check_strength_growths",
        "run_check_condition_numbers",
    )

    def __init__(
        self,
        movement: movements.free_flight_movement.FreeFlightMovement,
        mass: float | int,
        I_BP1_CgP1: np.ndarray | Sequence[Sequence[float | int]],
        external_loads_fn: (
            Callable[
                [
                    operating_point_mod.OperatingPoint,
                    geometry.airplane.Airplane,
                ],
                tuple[np.ndarray, np.ndarray],
            ]
            | None
        ) = None,
        k_max: int = 20,
        integrator: str = "RK4",
        extra_xml: dict[str, str] | None = None,
        mujoco_assets: dict[str, bytes] | None = None,
        approximations: approximations_mod.Approximations | None = None,
        run_checks: run_checks_mod.RunChecks | None = None,
    ) -> None:
        """The initialization method.

        :param movement: The FreeFlightMovement that defines the prescribed Airplane
            geometry for this FreeFlightUnsteadyProblem. The initial Airplane and
            OperatingPoint are derived from the FreeFlightMovement at the first time
            step. The FreeFlightMovement must contain exactly one AirplaneMovement;
            multi-airplane free flight is not supported in this release.
        :param mass: A number (int or float) representing the mass of the Airplane. It
            must be greater than zero and will be converted internally to a float. The
            units are in kilograms. It must satisfy weight == mass * np.linalg.norm(g_E)
            within floating point tolerance, where weight is the Airplane's weight and
            g_E is the OperatingPoint's gravitational acceleration, which keeps the
            Airplane's weight, the supplied mass, and the gravitational field mutually
            consistent.
        :param I_BP1_CgP1: An array-like object of numbers (int or float) with shape
            (3,3) representing the inertia matrix of the Airplane (in the first
            Airplane's body axes, relative to the first Airplane's CG). It must be
            symmetric. Can be a tuple, list, or ndarray. Values are converted to floats
            internally. The units are in kilogram square meters.
        :param external_loads_fn: A callable that computes additional forces and moments
            to apply to the Airplane during the simulation. It takes an OperatingPoint
            and an Airplane and returns a tuple of two (3,) ndarrays of floats: the
            additional force (in wind axes, in Newtons) and the additional moment (in
            wind axes, relative to the first Airplane's CG, in Newton meters). The
            return value is validated on the callable's first invocation; a return that
            is not a pair of (3,) finite numeric vectors raises a descriptive error. The
            physical correctness of the forces and moments themselves is not checked.
            Setting this to None applies no additional loads. The default is None. This
            is the only mechanism for non-aerodynamic loads in free flight: the
            OperatingPoint's externalFX_W is never applied and must be zero.
        :param k_max: An int giving the maximum number of strongly coupled sub-
            iterations per free-flight time step. Each time step drives the aerodynamic
            loads and the rigid body state to mutual consistency with an Aitken-relaxed
            fixed-point sub-iteration; this caps the iterations spent before the step is
            accepted. A step that reaches the cap without converging is accepted anyway,
            with a warning. It must be greater than zero and will be converted
            internally to an int. Raising it trades more work per step for a tighter
            solve when convergence is slow, which can happen for a very light vehicle (a
            large added-mass ratio). The default is 20.
        :param integrator: A str naming the MuJoCo integrator used to advance the rigid
            body dynamics. It must be one of "Euler", "RK4", "implicit", or
            "implicitfast". The choice is baked into the generated MuJoCo model XML, so
            it survives saving and loading. "RK4" is accurate for smooth dynamics but
            handles contacts poorly, so runs with collision geometry (injected via
            extra_xml) should prefer "implicit" or "implicitfast". The default is "RK4".
        :param extra_xml: A dict mapping injection point names to XML fragment strings
            to inject into the MuJoCo model's XML. Supported keys are "default",
            "asset", "visual", "worldbody", and "body". Setting this to None injects no
            extra XML. The default is None. The argument is checked to be a dict (or
            None) whose keys are supported injection points and whose values are
            strings; the XML fragments themselves are not validated, which is left to
            MuJoCo, so this is an advanced-user parameter. Any file a fragment
            references (such as a mesh) must be supplied through mujoco_assets, and
            construction raises a ValueError if a fragment references an on-disk path
            instead.
        :param mujoco_assets: A dict mapping virtual filenames to their binary contents
            for the MuJoCo model. Setting this to None provides no extra assets. The
            default is None. Each key must be a bare filename with a nonempty extension
            (for example "body.stl"), with no path separators or drive prefixes, because
            MuJoCo selects its asset decoder from the extension and machine-specific
            paths must stay out of saved files. Supply a file by reading its bytes (for
            example Path("body.stl").read_bytes()) under the virtual filename that the
            extra_xml fragments reference. Whether a referenced asset is actually
            supplied is left to MuJoCo, so this is an advanced-user parameter. The
            assets are serialized into saved files, so a FreeFlightUnsteadyProblem built
            with mujoco_assets saves and loads without touching the filesystem.
        :param approximations: An Approximations holding the opt in approximations that
            make the strongly coupled sub-iteration faster in exchange for small,
            measured changes to the results (see the Approximations class), or None. If
            None, a default Approximations is used, which turns every approximation off,
            so the results are exactly the reference results. The default is None.
        :param run_checks: A RunChecks holding the thresholds at which the run warns
            that it is outside the UVLM's normal operating range and at which it stops
            because its solve has broken down (see the RunChecks class), or None. If
            None, a default RunChecks is used, with the measured thresholds. The default
            is None.
        :return: None
        """
        if not isinstance(movement, free_flight_movement.FreeFlightMovement):
            raise TypeError("movement must be a FreeFlightMovement.")

        if len(movement.airplane_movements) != 1:
            raise ValueError(
                "movement must have exactly one AirplaneMovement. "
                "Multi-airplane free flight is not supported in this release."
            )

        # Derive the initial Airplane and OperatingPoint from the FreeFlightMovement's
        # first time step. SteadyProblem mutates each Panel's GP1_CgP1 attributes once,
        # so the initial Airplane must be a fresh object, which
        # generate_airplane_at_time_step returns.
        initial_airplane_movement = movement.airplane_movements[0]
        # Changed for the arrays rewrite: the initial Airplane is built from its step
        # parameters, which are recorded for the array path, through the same two halves
        # generate_airplane_at_time_step calls, so it is identical. The old code was:
        # octowrap: off
        # initial_airplane = initial_airplane_movement.generate_airplane_at_time_step(
        #     step=0, delta_time=movement.delta_time
        # )
        # octowrap: on
        # noinspection PyProtectedMember
        initial_airplane_parameters = (
            initial_airplane_movement._generate_airplane_parameters_at_time_step(
                0, movement.delta_time
            )
        )
        # noinspection PyProtectedMember
        initial_airplane = initial_airplane_movement._airplane_from_parameters(
            initial_airplane_parameters
        )
        initial_operating_point = movement.operating_point_movement.operating_points[0]

        super().__init__(
            movement=movement,
            initial_airplanes=[initial_airplane],
            initial_operating_point=initial_operating_point,
        )
        self._record_airplane_step_parameters(0, initial_airplane_parameters)

        I_BP1_CgP1 = _parameter_validation.m_by_n_number_arrayLike_return_float(
            I_BP1_CgP1, "I_BP1_CgP1", 3, 3
        )
        if not np.allclose(I_BP1_CgP1, I_BP1_CgP1.T):
            raise ValueError("I_BP1_CgP1 must be symmetric.")
        self._I_BP1_CgP1 = I_BP1_CgP1
        self._I_BP1_CgP1.flags.writeable = False

        self._mass = _parameter_validation.number_in_range_return_float(
            mass,
            "mass",
            min_val=0.0,
            min_inclusive=False,
        )

        # The Airplane's weight, the supplied mass, and the gravitational field must be
        # mutually consistent: weight == mass * |g_E|. The free-flight dynamics derive
        # the gravitational force as mass * g_E, while the Airplane's weight is used
        # elsewhere (for example by the trim functions), so a disagreement would be a
        # silent modeling error. g_E is constant across the run, so checking the initial
        # OperatingPoint suffices. A zero g_E (the default, no gravitational field)
        # consistently requires a zero weight.
        expected_weight = self._mass * float(
            np.linalg.norm(initial_operating_point.g_E)
        )
        if not np.isclose(initial_airplane.weight, expected_weight):
            raise ValueError(
                "The Airplane's weight must equal mass * |g_E| within floating point "
                f"tolerance: the Airplane's weight is {initial_airplane.weight} N, but "
                f"mass * |g_E| is {expected_weight} N. Set the Airplane's weight, the "
                "mass, and the OperatingPoint's g_E so they agree (for a zero-gravity "
                "simulation, leave both g_E and the weight at zero)."
            )

        # The free-flight dynamics never apply externalFX_W: Non-aerodynamic loads enter
        # free flight only through external_loads_fn, which is strictly more capable
        # (full force and moment, time varying). A nonzero value would be silently
        # ignored, so raise instead.
        if initial_operating_point.externalFX_W != 0.0:
            raise ValueError(
                "The OperatingPoint's externalFX_W must be zero for free flight. The "
                "free-flight dynamics never apply externalFX_W; use external_loads_fn "
                "to model thrust or other additional loads."
            )

        if external_loads_fn is not None and not callable(external_loads_fn):
            raise TypeError("external_loads_fn must be callable or None.")
        self._external_loads_fn = external_loads_fn

        # Tracks whether the external_loads_fn's return structure has been validated.
        # The return contract is static across time steps, so it is checked once, on the
        # function's first invocation in initialize_next_problem, rather than every
        # step.
        self._external_loads_validated = False

        # This is the cap on the strongly coupled sub-iteration count per free-flight
        # time step. The remaining sub-iteration tunables stay module constants by
        # design (they are universal dimensionless constants), so the cap is the only
        # one exposed.
        self._k_max = _parameter_validation.int_in_range_return_int(
            k_max,
            "k_max",
            min_val=0,
            min_inclusive=False,
        )

        # These are the opt in approximations of the strongly coupled sub-iteration (see
        # the Approximations class). None means every approximation is off. The run's
        # log says when any is on, since its results are then not the reference ones.
        self._approximations = _validate_approximations(approximations)
        if self._approximations.any_enabled:
            _logger.info(
                "Free flight approximations are on: %s.",
                self._approximations.describe(),
            )

        # This is the relaxation factor carried from one free flight time step to the
        # next when adaptive_relaxation is on. It is None until a time step has carried
        # one, and it stays None when adaptive_relaxation is off.
        self._carried_relaxation_factor: float | None = None

        # These are the run's operating range checks (see the RunChecks class), and the
        # histories the solver fills with each finished time step's checked values: the
        # angle of attack (deg), the largest bound ring vortex strength (m^2/s), the
        # strength growth over the largest of every earlier time step, and the bound
        # system's estimated condition number (None where not measured).
        self._run_checks = _validate_run_checks(run_checks)
        self.run_check_angles_of_attack_deg: list[float] = []
        self.run_check_largest_strengths: list[float] = []
        self.run_check_strength_growths: list[float | None] = []
        self.run_check_condition_numbers: list[float | None] = []

        # Validate the integrator name against the supported MuJoCo integrators. The
        # MuJoCoModel sets the validated name in the generated model XML's option
        # element, so the choice survives saving and loading.
        integrator = _parameter_validation.str_return_str(integrator, "integrator")
        if integrator not in _MUJOCO_INTEGRATORS:
            raise ValueError(
                f'integrator "{integrator}" is not a supported MuJoCo integrator; '
                f"expected one of {sorted(_MUJOCO_INTEGRATORS)}."
            )

        # Validate the extra_xml injection-point dict (it must be a dict, or None, whose
        # keys are permitted injection points and whose values are XML fragment strings)
        # and rebuild it from the validated values. Deeper XML correctness is left to
        # MuJoCo's own parser. The integrator, extra_xml, and mujoco_assets arguments
        # are the only raw user input forwarded to the MuJoCoModel, which performs no
        # validation of its own.
        if extra_xml is not None:
            if not isinstance(extra_xml, dict):
                raise TypeError("extra_xml must be a dict or None.")
            validated_extra_xml: dict[str, str] = {}
            for key, value in extra_xml.items():
                if key not in _EXTRA_XML_INJECTION_POINTS:
                    raise ValueError(
                        f'extra_xml key "{key}" is not a permitted injection point; '
                        f"expected one of {sorted(_EXTRA_XML_INJECTION_POINTS)}."
                    )
                validated_extra_xml[key] = _parameter_validation.str_return_str(
                    value, f'extra_xml["{key}"]'
                )
            extra_xml = validated_extra_xml

        # Validate the mujoco_assets dict (it must be a dict, or None, mapping str
        # filenames to bytes, where each filename is a bare basename with a nonempty
        # extension). Whether a referenced asset is actually supplied is left to
        # MuJoCo's own parser.
        if mujoco_assets is not None:
            if not isinstance(mujoco_assets, dict):
                raise TypeError("mujoco_assets must be a dict or None.")
            for filename, contents in mujoco_assets.items():
                if not isinstance(filename, str):
                    raise TypeError(
                        "mujoco_assets keys must be str filenames, not "
                        f"{type(filename).__name__}."
                    )

                # Windows path rules recognize both separator styles and drive prefixes,
                # so a single PureWindowsPath check rejects every path shape on all
                # platforms. The basename requirement keeps machine-specific paths out
                # of saved files.
                if PureWindowsPath(filename).name != filename:
                    raise ValueError(
                        f'mujoco_assets key "{filename}" must be a bare filename '
                        "with no path separators or drive prefixes."
                    )

                # MuJoCo selects its asset decoder from the extension, so an
                # extension-less virtual filename fails to compile even with an explicit
                # content_type attribute.
                stem, _, extension = filename.rpartition(".")
                if not stem or not extension:
                    raise ValueError(
                        f'mujoco_assets key "{filename}" must be a filename with a '
                        "nonempty extension."
                    )

                if not isinstance(contents, bytes):
                    raise TypeError(
                        f'mujoco_assets["{filename}"] must be bytes, not '
                        f"{type(contents).__name__}."
                    )

        self._mujoco_model = _mujoco_model.MuJoCoModel(
            name=initial_airplane.name,
            mass=self._mass,
            omegas_BP1__E=initial_operating_point.omegas_BP1__E,
            T_pas_BP1_CgP1_to_E_CgP1=initial_operating_point.T_pas_BP1_CgP1_to_E_CgP1,
            vCg_E__E=-1
            * _transformations.apply_T_to_vectors(
                initial_operating_point.T_pas_GP1_CgP1_to_E_CgP1,
                initial_operating_point.vInf_GP1__E,
                is_position=False,
            ),
            I_BP1_CgP1=self._I_BP1_CgP1,
            delta_time=movement.delta_time,
            integrator=integrator,
            CgP1_E_Eo=initial_operating_point.CgP1_E_Eo,
            extra_xml=extra_xml,
            mujoco_assets=mujoco_assets,
        )

        # A file reference that mujoco_assets does not cover was resolved from the local
        # filesystem when the model compiled, which ties the simulation to a
        # machine-specific path and would make it unsaveable. Reject it now, before an
        # expensive run, rather than surprising the user at save time. This check has to
        # run after the MuJoCoModel is constructed because the references live in the
        # generated model XML.
        uncovered_file_references = self._mujoco_model.uncovered_file_references()
        if uncovered_file_references:
            raise ValueError(
                "The MuJoCo model XML references files that mujoco_assets does not "
                f"cover: {uncovered_file_references}. Supply each referenced file's "
                "contents through mujoco_assets instead of referencing it by path, "
                "which would tie the simulation to files on this machine and make it "
                "unsaveable."
            )

    # --- Immutable: read only properties ---
    @property
    def I_BP1_CgP1(self) -> np.ndarray:
        return self._I_BP1_CgP1

    @property
    def mass(self) -> float:
        return self._mass

    @property
    def k_max(self) -> int:
        return self._k_max

    @property
    def approximations(self) -> approximations_mod.Approximations:
        return self._approximations

    @property
    def run_checks(self) -> run_checks_mod.RunChecks:
        return self._run_checks

    @property
    def external_loads_fn(
        self,
    ) -> (
        Callable[
            [
                operating_point_mod.OperatingPoint,
                geometry.airplane.Airplane,
            ],
            tuple[np.ndarray, np.ndarray],
        ]
        | None
    ):
        return self._external_loads_fn

    @property
    def _free_flight_movement(self) -> free_flight_movement.FreeFlightMovement:
        """Type narrowed view of the inherited _movement attribute.

        The parent stores _movement as a CoreMovement (widened to let subclasses pass
        their own variants). __init__ accepts only a FreeFlightMovement, so the cast
        here is safe.

        :return: The _movement narrowed to FreeFlightMovement.
        """
        return cast(free_flight_movement.FreeFlightMovement, self._movement)

    @staticmethod
    def _validate_external_loads_return(result: object) -> None:
        """Validates the structure of a value returned by the external_loads_fn.

        The external_loads_fn must return a (force, moment) pair, where each is a (3,)
        array-like of finite numbers (the force in wind axes in Newtons, the moment in
        wind axes relative to the first Airplane's CG in Newton meters). This checks
        only the shape and finiteness of the return value, not the physical correctness
        of the forces and moments, which cannot be validated in general. It is called
        once, on the external_loads_fn's first invocation, because the return contract
        is static across time steps.

        :param result: The object returned by a call to the external_loads_fn.
        :return: None
        """
        if not isinstance(result, (tuple, list, np.ndarray)):
            raise TypeError(
                "external_loads_fn must return a (force, moment) pair as a tuple, "
                f"list, or ndarray, but got {type(result).__name__}."
            )
        if len(result) != 2:
            raise ValueError(
                "external_loads_fn must return a (force, moment) pair, but its return "
                f"value had {len(result)} items."
            )

        # Each component must be a (3,) vector of finite numbers. Defer the shape,
        # finiteness, and numeric-type checks to the package's standard validator.
        _parameter_validation.threeD_number_vectorLike_return_float(
            result[0], "external_loads_fn's returned force"
        )
        _parameter_validation.threeD_number_vectorLike_return_float(
            result[1], "external_loads_fn's returned moment"
        )

    def _assemble_interval_loads(
        self,
        operating_point: operating_point_mod.OperatingPoint,
        airplane: geometry.airplane.Airplane | None,
        step: int,
        loads: _loads_arrays.StepLoads | None = None,
        airplane_step: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Assembles the Earth-axes interval load to apply over the next time step.

        In the free flight phase, returns the total force and moment (in Earth axes,
        relative to the first Airplane's CG) to apply to the MuJoCo model: the
        aerodynamic loads plus any external loads, transformed from wind axes to Earth
        axes, with the weight added. In the prescribed phase, returns None so the loads
        are withheld and the body coasts at its initial trimmed condition (MuJoCo's
        internal gravity is off and weight is applied through the loads, so withholding
        them leaves zero net force and the body keeps its initial velocity and
        orientation), letting the wake develop at a steady operating condition before
        the rigid body dynamics are released. The external_loads_fn is still invoked
        once, on the first step, so its return structure is validated fail-fast rather
        than only when the free flight phase begins.

        :param operating_point: The OperatingPoint at which the loads are evaluated.
        :param airplane: The first Airplane, carrying the aerodynamic loads the solver
            calculated at this operating point, or None on the array path, which builds
            no Airplanes during the run.
        :param step: The current time step index (zero indexed).
        :param loads: The solver's StepLoads at this operating point, from which the
            array path reads the aerodynamic loads (the same values the Airplane
            carries), or None to read them from the Airplane. The default is None.
        :param airplane_step: On the array path (airplane is None), the time step whose
            geometry the Airplane passed to the external_loads_fn has, which is built
            from its step parameters only if there is an external_loads_fn. The default
            is None.
        :return: A tuple of two (3,) ndarrays of floats representing the total force and
            moment (in Earth axes, relative to the first Airplane's CG) to apply, in
            Newtons and Newton meters, or None to withhold the loads in the prescribed
            phase.
        """
        in_free_phase = step >= self._free_flight_movement.prescribed_num_steps

        # Changed for the arrays rewrite (step 7): the array path passes no Airplane, so
        # the external_loads_fn gets one built from the step parameters, with the loads
        # written onto it, as the object path's Airplane carries them. It is built only
        # if there is an external_loads_fn.
        if airplane is None and self._external_loads_fn is not None:
            assert airplane_step is not None
            airplane = self._build_loaded_airplane(airplane_step, loads)

        if not in_free_phase:
            # In the prescribed phase the loads are withheld, but the external_loads_fn
            # is still invoked once, on the first step, so its return structure is
            # validated fail-fast rather than only when the free flight phase begins.
            if (
                step == 0
                and self._external_loads_fn is not None
                and not self._external_loads_validated
            ):
                # On the array path, the Airplane was built above.
                assert airplane is not None
                self._validate_external_loads_return(
                    self._external_loads_fn(operating_point, airplane)
                )
                self._external_loads_validated = True
            return None

        # Changed for the arrays rewrite: the array path reads the aerodynamic loads
        # from the solver's StepLoads, which hold the same values it writes onto the
        # Airplane.
        if loads is not None:
            aeroForces_W = loads.stackAirplaneForces_W[0]
            aeroMoments_W_CgP1 = loads.stackAirplaneMoments_W_CgP1[0]
        else:
            assert airplane is not None
            _aeroForces_W = airplane.forces_W
            assert _aeroForces_W is not None
            _aeroMoments_W_CgP1 = airplane.moments_W_CgP1
            assert _aeroMoments_W_CgP1 is not None
            aeroForces_W = _aeroForces_W
            aeroMoments_W_CgP1 = _aeroMoments_W_CgP1

        # Start from the aerodynamic loads and add any external loads from the
        # external_loads_fn.
        if self._external_loads_fn is not None:
            # On the array path, the Airplane was built above.
            assert airplane is not None
            external_result = self._external_loads_fn(operating_point, airplane)
            # Validate the return structure once, on the first invocation.
            if not self._external_loads_validated:
                self._validate_external_loads_return(external_result)
                self._external_loads_validated = True
            externalForces_W, externalMoments_W_CgP1 = external_result
            totalForces_W = aeroForces_W + externalForces_W
            totalMoments_W_CgP1 = aeroMoments_W_CgP1 + externalMoments_W_CgP1
        else:
            totalForces_W = aeroForces_W
            totalMoments_W_CgP1 = aeroMoments_W_CgP1

        # Transform loads from wind axes to Earth axes.
        T_pas_W_CgP1_to_E_CgP1 = operating_point.T_pas_W_CgP1_to_E_CgP1
        totalForces_E = _transformations.apply_T_to_vectors(
            T_pas_W_CgP1_to_E_CgP1, totalForces_W, is_position=False
        )
        totalMoments_E_CgP1 = _transformations.apply_T_to_vectors(
            T_pas_W_CgP1_to_E_CgP1, totalMoments_W_CgP1, is_position=False
        )

        # Add the weight force in Earth axes. The gravitational force is mass * g_E,
        # which is zero when g_E is zero (no gravitational field).
        totalForces_E = totalForces_E + self._mass * operating_point.g_E

        return totalForces_E, totalMoments_E_CgP1

    def _advance_body(
        self, interval_loads_E: tuple[np.ndarray, np.ndarray] | None
    ) -> _mujoco_model.MuJoCoState:
        """Applies the interval load (if any) and steps the dynamics, returning the new
        state.

        Applies the given Earth-axes force and moment to the MuJoCo model, steps the
        rigid body dynamics forward by one time step, and returns the new state. When
        the load is None (the prescribed phase) no load is applied and the body coasts.
        The MuJoCo model is stepped from its current state; restoring it to a frozen
        snapshot, when re-stepping within a strongly coupled sub-iteration, is the
        caller's responsibility.

        :param interval_loads_E: A tuple of two (3,) ndarrays of floats representing the
            force and moment (in Earth axes, relative to the first Airplane's CG) to
            apply over the interval, in Newtons and Newton meters, or None to apply no
            load.
        :return: The MuJoCo model's state after the step, as returned by
            MuJoCoModel.get_state.
        """
        if interval_loads_E is not None:
            forces_E, moments_E_CgP1 = interval_loads_E
            self._mujoco_model.apply_loads(forces_E, moments_E_CgP1)
        self._mujoco_model.step()

        return self._mujoco_model.get_state()

    def _operating_point_from_state(
        self,
        state: _mujoco_model.MuJoCoState,
        reference_operating_point: operating_point_mod.OperatingPoint,
    ) -> operating_point_mod.OperatingPoint:
        """Builds the next OperatingPoint from a MuJoCo state.

        Derives the speed, angle of attack, sideslip angle, and Earth-to-body Euler
        angles from the rigid body state, and carries the environmental quantities
        (fluid density, surface geometry, external force, kinematic viscosity, and
        gravity) across from the reference OperatingPoint unchanged.

        :param state: A MuJoCo state, as returned by MuJoCoModel.get_state.
        :param reference_operating_point: The current OperatingPoint, whose
            environmental quantities are carried across to the new OperatingPoint.
        :return: The OperatingPoint describing the new rigid body state.
        """
        angles_E_to_BP1_izyx = _transformations.R_to_angles_izyx(
            state["R_pas_E_to_BP1"]
        )

        return self._build_next_operating_point(
            position_E_Eo=state["position_E_Eo"],
            angles_E_to_BP1_izyx=angles_E_to_BP1_izyx,
            velocity_E__E=state["velocity_E__E"],
            omegas_BP1__E=state["omegas_BP1__E"],
            reference_operating_point=reference_operating_point,
        )

    def _operating_point_from_vector(
        self,
        x: np.ndarray,
        reference_operating_point: operating_point_mod.OperatingPoint,
        R_reference_pas_E_to_BP1: np.ndarray,
    ) -> operating_point_mod.OperatingPoint:
        """Builds the next OperatingPoint from a rigid body state 12-vector.

        The 12-vector is a relaxed trial state of the sub-iteration, expressed in Earth
        axes with angular quantities in radians (see _state_to_vector). Unlike a MuJoCo
        state, a relaxed trial state need not correspond to any state MuJoCo produced,
        so the OperatingPoint is built from the 12-vector directly. The attitude is
        turned back from its rotation vector into a rotation matrix and then into the
        Euler angles the OperatingPoint expects (which reproduce the matrix at any
        attitude, the pitch pole included), and the angular rate is rotated from Earth
        axes back into the first Airplane's body axes and converted to degrees per
        second.

        :param x: A (12,) ndarray of floats representing the rigid body state 12-vector,
            as produced by _state_to_vector.
        :param reference_operating_point: The current OperatingPoint, whose
            environmental quantities are carried across to the new OperatingPoint.
        :param R_reference_pas_E_to_BP1: A (3,3) ndarray of floats representing the
            reference attitude the 12-vector's attitude block is measured from (see
            _state_to_vector).
        :return: The OperatingPoint describing the trial rigid body state.
        """
        position_E_Eo = x[0:3]
        velocity_E__E = x[6:9]
        omegasRad_E__E = x[9:12]

        # Changed for attitudes past a pitch of 90 degrees: the attitude block was the
        # intrinsic zyx Euler angles in radians, converted to degrees here. It is now a
        # rotation vector from the reference attitude (see _attitude_increment). The old
        # lines were:
        # anglesRad_E_to_BP1_izyx = x[3:6]
        # angles_E_to_BP1_izyx = np.rad2deg(anglesRad_E_to_BP1_izyx)
        R_pas_E_to_BP1 = _attitude_from_increment(x[3:6], R_reference_pas_E_to_BP1)
        angles_E_to_BP1_izyx = _transformations.R_to_angles_izyx(R_pas_E_to_BP1)

        # Rotate the angular rate from Earth axes back into the first Airplane's body
        # axes (v_BP1 = R_pas_E_to_BP1 @ v_E) and convert to degrees per second for the
        # OperatingPoint.
        omegas_BP1__E = np.rad2deg(R_pas_E_to_BP1 @ omegasRad_E__E)

        return self._build_next_operating_point(
            position_E_Eo=position_E_Eo,
            angles_E_to_BP1_izyx=angles_E_to_BP1_izyx,
            velocity_E__E=velocity_E__E,
            omegas_BP1__E=omegas_BP1__E,
            reference_operating_point=reference_operating_point,
        )

    @staticmethod
    def _build_next_operating_point(
        position_E_Eo: np.ndarray,
        angles_E_to_BP1_izyx: np.ndarray,
        velocity_E__E: np.ndarray,
        omegas_BP1__E: np.ndarray,
        reference_operating_point: operating_point_mod.OperatingPoint,
    ) -> operating_point_mod.OperatingPoint:
        """Builds the next OperatingPoint from already-extracted rigid body components.

        Derives the speed, angle of attack, and sideslip angle from the velocity and
        attitude, and carries the environmental quantities (fluid density, surface
        geometry, external force, kinematic viscosity, and gravity) across from the
        reference OperatingPoint unchanged. The attitude and angular rate are supplied
        in the form the OperatingPoint expects: the intrinsic zyx Euler angles from
        Earth axes to the first Airplane's body axes in degrees, and the body angular
        rate in the first Airplane's body axes in degrees per second.

        :param position_E_Eo: A (3,) ndarray of floats representing the first Airplane's
            CG position (in Earth axes, relative to the Earth origin) in meters.
        :param angles_E_to_BP1_izyx: A (3,) ndarray of floats representing the intrinsic
            zyx Euler angles from Earth axes to the first Airplane's body axes, in
            degrees.
        :param velocity_E__E: A (3,) ndarray of floats representing the first Airplane's
            CG velocity (in Earth axes, observed from the Earth frame) in meters per
            second.
        :param omegas_BP1__E: A (3,) ndarray of floats representing the body angular
            rate (in the first Airplane's body axes, observed from the Earth frame) in
            degrees per second.
        :param reference_operating_point: The current OperatingPoint, whose
            environmental quantities are carried across to the new OperatingPoint.
        :return: The OperatingPoint describing the new rigid body state.
        """
        vCg__E = float(np.linalg.norm(velocity_E__E))
        T_pas_E_CgP1_to_BP1_CgP1 = _transformations.generate_rot_T(
            angles=angles_E_to_BP1_izyx,
            passive=True,
            intrinsic=True,
            order="zyx",
        )
        vInf_E__E = -velocity_E__E
        vInf_BP1__E = _transformations.apply_T_to_vectors(
            T_pas_E_CgP1_to_BP1_CgP1, vInf_E__E, is_position=False
        )
        alpha, beta = _transformations.alpha_and_beta_from_vInf_BP1(vInf_BP1__E, vCg__E)

        return operating_point_mod.OperatingPoint(
            rho=reference_operating_point.rho,
            vCg__E=vCg__E,
            alpha=alpha,
            beta=beta,
            angles_E_to_BP1_izyx=angles_E_to_BP1_izyx,
            CgP1_E_Eo=position_E_Eo,
            surfaceNormal_E=reference_operating_point.surfaceNormal_E,
            surfacePoint_E_Eo=reference_operating_point.surfacePoint_E_Eo,
            externalFX_W=reference_operating_point.externalFX_W,
            nu=reference_operating_point.nu,
            g_E=reference_operating_point.g_E,
            omegas_BP1__E=omegas_BP1__E,
        )

    @staticmethod
    def _state_to_vector(
        state: _mujoco_model.MuJoCoState, R_reference_pas_E_to_BP1: np.ndarray
    ) -> np.ndarray:
        """Converts a MuJoCo state to the rigid body state 12-vector.

        The 12-vector concatenates the four blocks of the rigid body state, all
        expressed in Earth axes with angular quantities in radians, so the sub-
        iteration's residuals and updates are plain vector arithmetic: the CG position
        (relative to the Earth origin, in meters), the attitude's turn from the
        reference attitude as a rotation vector (in radians, see _attitude_increment),
        the CG velocity (observed from the Earth frame, in meters per second), and the
        body angular rate (observed from the Earth frame, in radians per second). The
        sub-iteration's reference attitude is its time step's snapshot, so the attitude
        block stays small and is well defined at any attitude, a pitch past 90 degrees
        included. The MuJoCo state carries the angular rate in the first Airplane's body
        axes in degrees per second, so this method rotates it into Earth axes and
        converts it to radians per second.

        :param state: A MuJoCo state, as returned by MuJoCoModel.get_state.
        :param R_reference_pas_E_to_BP1: A (3,3) ndarray of floats representing the
            reference attitude, the passive rotation matrix from Earth axes to the first
            Airplane's body axes.
        :return: A (12,) ndarray of floats representing the rigid body state 12-vector.
        """
        R_pas_E_to_BP1 = state["R_pas_E_to_BP1"]

        position_E_Eo = state["position_E_Eo"]
        # Changed for attitudes past a pitch of 90 degrees: the attitude block was the
        # intrinsic zyx Euler angles, which are singular at the pitch pole and jump
        # branches past it (see _attitude_increment). The old lines were:
        # anglesRad_E_to_BP1_izyx = np.deg2rad(
        #     _transformations.R_to_angles_izyx(R_pas_E_to_BP1)
        # )
        attitudeIncrement = _attitude_increment(
            R_pas_E_to_BP1, R_reference_pas_E_to_BP1
        )
        velocity_E__E = state["velocity_E__E"]
        # Rotate the angular rate from the first Airplane's body axes into Earth axes
        # (v_E = R_pas_E_to_BP1.T @ v_BP1, a proper rotation that preserves the
        # axial-vector sign) and convert to radians per second.
        omegasRad_E__E = R_pas_E_to_BP1.T @ np.deg2rad(state["omegas_BP1__E"])

        return np.concatenate(
            [position_E_Eo, attitudeIncrement, velocity_E__E, omegasRad_E__E]
        )

    def _step_airplane_movement(self) -> _core.CoreAirplaneMovement:
        return self._free_flight_movement.airplane_movements[0]

    def _array_step_airplane(self, step: int) -> geometry.airplane.Airplane:
        """Returns the first Airplane of an array path run's time step, for building its
        SteadyProblem when it is first read.

        It replaces the default, which builds a new Airplane from the step parameters.

        It exists because the object path's time steps use the movement's own Airplanes
        (self._free_flight_movement.airplanes[0][step]), which therefore carry the run's
        loads, so the array path uses them too. The movement builds them the first time
        they are read, with its static and periodic geometry shortcuts.

        :param step: The time step.
        :return: The Airplane.
        """
        return self._free_flight_movement.airplanes[0][step]

    def _build_relaxation_weights(self) -> np.ndarray:
        """Builds the diagonal of the sub-iteration weighting matrix D.

        D nondimensionalizes the rigid body state 12-vector so the convergence test and
        the Aitken inner products combine its four blocks (position, attitude, velocity,
        and angular rate) on a common scale despite their differing units and their
        differing powers of the time step under a load perturbation. It is diagonal and
        block constant, ordered like the state as (position, attitude, velocity, angular
        rate):

            D = diag( (1 / L_ref) I3, (1 / theta_ref) I3,
                      (delta_time / L_ref) I3, (delta_time / theta_ref) I3 )

        The reference length L_ref is the first Airplane's reference chord. The reference
        angle theta_ref is mass * L_ref**2 / I_bar, with I_bar the mean of the body
        inertia's principal moments (one third of its trace), a rotation invariant chosen
        so D stays constant as the body reorients. The delta_time factors on the velocity
        and angular-rate blocks convert a rate into the increment it produces over one
        step, lifting those blocks to match the configuration blocks. All inputs are
        fixed for a run, so D is constant.

        :return: A (12,) ndarray of floats representing the diagonal of the weighting
            matrix D.
        """
        # Changed for the arrays rewrite (step 7): the reference chord used to be read
        # from the first time step's Airplane (self._free_flight_movement.airplanes[0]
        # [0]), which is built with the base Airplane's reference dimensions, so it is
        # read from the base Airplane, without building the movement's Airplanes.
        airplane = self._free_flight_movement.airplane_movements[0].base_airplane
        L_ref = airplane.c_ref
        assert L_ref is not None

        mean_inertia = float(np.trace(self._I_BP1_CgP1)) / 3.0
        theta_ref = self._mass * L_ref**2 / mean_inertia

        delta_time = self.delta_time

        return np.concatenate(
            [
                np.full(3, 1.0 / L_ref),
                np.full(3, 1.0 / theta_ref),
                np.full(3, delta_time / L_ref),
                np.full(3, delta_time / theta_ref),
            ]
        )

    def _commit_next_problem(
        self,
        next_operating_point: operating_point_mod.OperatingPoint,
        step: int,
        use_arrays: bool = False,
    ) -> None:
        """Commits the next time step's OperatingPoint and SteadyProblem.

        Appends the new OperatingPoint to the operating point movement's history and
        appends the next SteadyProblem (the prescribed Airplane geometry for the next
        step paired with the new OperatingPoint) to the problem's steady problems. These
        are the once-per-time-step side effects of advancing to the next step.

        :param next_operating_point: The OperatingPoint for the next time step.
        :param step: The current time step index (zero indexed).
        :param use_arrays: Whether the run is on the array path, which appends an
            _ArrayStep instead, built into the SteadyProblem when it is first read. The
            default is False.
        :return: None
        """
        self._free_flight_movement.operating_point_movement.operating_points.append(
            next_operating_point
        )

        # Changed for the arrays rewrite (step 7): the array path doesn't read the
        # movement's Airplanes.
        if use_arrays:
            self._append_array_step(next_operating_point)
            return

        next_airplane = self._free_flight_movement.airplanes[0][step + 1]

        next_steady_problem = SteadyProblem(
            airplanes=[next_airplane],
            operating_point=next_operating_point,
        )
        self._steady_problems.append(next_steady_problem)

    def _advance_strongly_coupled(
        self,
        solver: FreeFlightUnsteadyRingVortexLatticeMethodSolver,
        current_airplane: geometry.airplane.Airplane | None,
        current_operating_point: operating_point_mod.OperatingPoint,
        step: int,
    ) -> None:
        """Advances the body to the next step by the strongly coupled sub-iteration.

        Within one free flight time step, drives the aerodynamic loads and the rigid
        body state to mutual consistency by an Aitken-relaxed fixed-point iteration on
        the rigid body state 12-vector. The snapshot MuJoCo state and the solver's
        frozen step data are saved once. Each iteration evaluates the aerodynamic loads
        at the current trial state, integrates the body from the snapshot under those
        loads, and relaxes the trial state toward the dynamics-propagated state until
        the weighted residual passes the convergence test or the iteration cap is
        reached. The accepted state is the final dynamics-propagated state (a genuine
        MuJoCo trajectory output), and its OperatingPoint is committed as the next
        step's. The solver's current-step state is then restored for the inherited run
        loop's official wake build.

        :param solver: The FreeFlightUnsteadyRingVortexLatticeMethodSolver providing the
            aerodynamic evaluation at each trial state.
        :param current_airplane: The first Airplane at the current step, carrying the
            current step's solved aerodynamic loads, used to seed the iteration.
        :param current_operating_point: The current step's OperatingPoint, the reference
            for the environmental quantities carried into each trial OperatingPoint.
        :param step: The current time step index (zero indexed).
        :return: None
        """
        # Freeze: while the model is still at it, snapshot the MuJoCo state and the
        # current step's state 12-vector, the solver's frozen step data, and the
        # weighting. Build the transient next-step SteadyProblem over a scratch copy of
        # the prescribed next-step Airplane, so the trials evaluate aerodynamics on the
        # copy and the canonical Airplane's set-once Panel coordinates are reserved for
        # the official SteadyProblem committed once the solve accepts. Its
        # OperatingPoint is a placeholder. The trial OperatingPoint is supplied to each
        # trial.
        snapshot = self._mujoco_model.save_state()
        # The snapshot's attitude, which the 12-vectors' attitude blocks are measured
        # from (see _state_to_vector).
        snapshot_state = self._mujoco_model.get_state()
        R_snapshot_pas_E_to_BP1 = np.array(
            snapshot_state["R_pas_E_to_BP1"], dtype=float
        )
        snapshot_x = self._state_to_vector(snapshot_state, R_snapshot_pas_E_to_BP1)
        # Changed for the arrays rewrite (step 7): the array path's trials mesh the next
        # time step's recorded step parameters, so it builds no transient SteadyProblem
        # and copies no Airplane.
        transient_next_steady_problem: SteadyProblem | None = None
        if not solver.use_arrays:
            next_airplane = self._free_flight_movement.airplanes[0][step + 1]
            transient_next_steady_problem = SteadyProblem(
                airplanes=[copy.deepcopy(next_airplane)],
                operating_point=current_operating_point,
            )
        solver.freeze_substep(transient_next_steady_problem)
        weights = self._build_relaxation_weights()

        # Seed the iteration with the loose step, S(x_n, l_n), evaluated from the
        # snapshot.
        snapshot_interval_loads = self._assemble_interval_loads(
            current_operating_point,
            current_airplane,
            step,
            loads=solver._current_step_loads if solver.use_arrays else None,
            airplane_step=step,
        )
        trial_x = self._state_to_vector(
            _advance_or_stop(
                lambda: self._advance_body(snapshot_interval_loads),
                solver,
                step,
                0,
                current_operating_point,
            ),
            R_snapshot_pas_E_to_BP1,
        )

        # Changed for speed (opt in): the first update's relaxation factor used to
        # always be _SUBITERATION_INITIAL_RELAXATION_FACTOR (the commented out line
        # below). It still is, unless the Approximations has adaptive_relaxation and a
        # factor was carried from the previous free flight time step (see
        # _first_relaxation_factor). The same factor is the Aitken fallback below, as in
        # the measured prototype. last_aitken_factor records the last Aitken factor this
        # time step computes, for _relaxation_factor_to_carry after the loop.
        # relaxation_factor = _SUBITERATION_INITIAL_RELAXATION_FACTOR
        first_relaxation_factor = _first_relaxation_factor(
            self._approximations, self._carried_relaxation_factor
        )
        relaxation_factor = first_relaxation_factor
        last_aitken_factor: float | None = None
        previous_residual: np.ndarray | None = None
        residual_norm = 0.0
        converged = False

        for iteration in range(self.k_max + 1):
            # Aerodynamic loads at the trial state: build the trial OperatingPoint,
            # evaluate the aerodynamics at it, and assemble the Earth-axes interval
            # load.
            trial_operating_point = self._operating_point_from_vector(
                trial_x, current_operating_point, R_snapshot_pas_E_to_BP1
            )
            trial_airplane = solver.evaluate_trial_aero_loads(
                trial_operating_point, step
            )
            interval_loads = self._assemble_interval_loads(
                trial_operating_point,
                trial_airplane,
                step,
                loads=solver._current_step_loads if solver.use_arrays else None,
                airplane_step=step + 1,
            )

            # Integrate the body from the snapshot under the trial load.
            self._mujoco_model.restore_state(snapshot)
            propagated_x = self._state_to_vector(
                _advance_or_stop(
                    lambda: self._advance_body(interval_loads),
                    solver,
                    step,
                    iteration + 1,
                    trial_operating_point,
                ),
                R_snapshot_pas_E_to_BP1,
            )

            residual = propagated_x - trial_x
            increment = trial_x - snapshot_x
            residual_norm = _fixed_point_relaxation.weighted_norm(weights, residual)

            # The relaxation factor applied this iteration: the initial factor on the
            # first iteration, the Aitken factor thereafter.
            if iteration > 0:
                assert previous_residual is not None
                # Changed for speed (opt in): the fallback factor was
                # _SUBITERATION_INITIAL_RELAXATION_FACTOR. It is now this time step's
                # first factor, which is the same value unless adaptive_relaxation
                # carried one.
                relaxation_factor = _fixed_point_relaxation.aitken_relaxation_factor(
                    weights,
                    residual,
                    previous_residual,
                    relaxation_factor,
                    first_relaxation_factor,
                    _SUBITERATION_DIVERGENCE_TOLERANCE,
                )
                last_aitken_factor = relaxation_factor

            _logger.debug(
                _logging.indent()
                + "Free flight step %d, sub-iteration %d: weighted residual norm "
                "%#.3G, relaxation factor %#.3G",
                step,
                iteration,
                residual_norm,
                relaxation_factor,
            )

            # Changed for speed (opt in): the relative tolerance was always
            # _SUBITERATION_RELATIVE_TOLERANCE. It is now the Approximations'
            # coupling_relative_tolerance, which is the same 1e-6 by default.
            if _fixed_point_relaxation.is_converged(
                weights,
                residual,
                increment,
                self._approximations.coupling_relative_tolerance,
                _SUBITERATION_ABSOLUTE_TOLERANCE,
            ):
                converged = True
                break

            if iteration == self.k_max:
                break

            trial_x = trial_x + relaxation_factor * residual
            previous_residual = residual

        # With adaptive_relaxation, carry this time step's last Aitken factor to the
        # next free flight time step's first update if it is within the bounds, and
        # otherwise restart the next time step at
        # _SUBITERATION_INITIAL_RELAXATION_FACTOR (see _relaxation_factor_to_carry).
        # Without it, nothing is carried.
        self._carried_relaxation_factor = _relaxation_factor_to_carry(
            self._approximations, last_aitken_factor, self._carried_relaxation_factor
        )

        # Changed for speed (opt in): with reuse_final_trial, keep the final trial's
        # solution, which the solver still holds, so the next time step's official solve
        # can reuse it instead of solving again (see the solver's
        # _evaluate_step_aerodynamics). Only after a converged coupling: a capped
        # coupling's final trial can be far from the accepted state, so the next time
        # step is then solved as usual. This must come before restore_substep, which
        # puts the current time step's state back on the solver.
        if converged and self._approximations.reuse_final_trial:
            solver.keep_final_trial()

        if not converged:
            _logger.warning(
                _logging.indent()
                + "Free flight sub-iteration at step %d reached the %d-iteration "
                "cap without converging",
                step,
                self.k_max,
            )
            _logger.warning(
                _logging.indent()
                + "Accepting the capped iterate with weighted residual norm %#.3G",
                residual_norm,
            )

        # Accept: The final dynamics-propagated state, at which the model now sits, is
        # the next step's state. Commit its OperatingPoint, then restore the solver's
        # current-step state for the official wake build in the inherited run loop.
        accepted_operating_point = self._operating_point_from_state(
            self._mujoco_model.get_state(), current_operating_point
        )
        self._commit_next_problem(accepted_operating_point, step, solver.use_arrays)
        solver.restore_substep(step)

    def initialize_next_problem(
        self,
        solver: CoupledUnsteadyRingVortexLatticeMethodSolver,
        step: int,
    ) -> None:
        """Initializes the next time step's SteadyProblem from rigid body dynamics.

        On every step except the last one, advances the MuJoCo dynamics and creates the
        next SteadyProblem with the new OperatingPoint and the prescribed Airplane
        geometry for the next step. During the prescribed phase, the loads are withheld
        so the body coasts at its initial trimmed condition while the wake develops, and
        the body advances once. During the free flight phase (once the step index
        reaches the movement's prescribed_num_steps), the aerodynamic loads and the
        rigid body state are driven to mutual consistency by the strongly coupled sub-
        iteration before the next step is committed.

        :param solver: The solver driving this problem, which provides the aerodynamic
            data from the current time step.
        :param step: The current time step index (zero indexed).
        :return: None
        """
        # Changed for the arrays rewrite (step 7): the array path doesn't read the
        # solver's current Airplanes. The old code was:
        # current_airplane = solver.current_airplanes[0]
        current_airplane: geometry.airplane.Airplane | None = (
            None if solver.use_arrays else solver.current_airplanes[0]
        )
        current_operating_point = solver.current_operating_point

        if step < self.num_steps - 1:
            # Changed for the arrays rewrite: the next time step's geometry is
            # prescribed, so the array path meshes it from the movement's step
            # parameters, recorded here for the coupling trials and the official solve,
            # while the object path keeps reading the movement's Airplanes.
            if solver.use_arrays:
                # noinspection PyProtectedMember
                self._record_airplane_step_parameters(
                    step + 1,
                    self._free_flight_movement.airplane_movements[
                        0
                    ]._generate_airplane_parameters_at_time_step(
                        step + 1, self._free_flight_movement.delta_time
                    ),
                )
            if step >= self._free_flight_movement.prescribed_num_steps:
                # Free flight phase: drive the loads and the body state to mutual
                # consistency before committing the next step.
                self._advance_strongly_coupled(
                    cast(
                        "FreeFlightUnsteadyRingVortexLatticeMethodSolver",
                        solver,
                    ),
                    current_airplane,
                    current_operating_point,
                    step,
                )
            else:
                # Prescribed phase: The loads are withheld, so the body coasts at its
                # trimmed condition while the wake develops. Advance once and commit the
                # next step's SteadyProblem from the new state.
                interval_loads_E = self._assemble_interval_loads(
                    current_operating_point,
                    current_airplane,
                    step,
                    loads=solver._current_step_loads if solver.use_arrays else None,
                    airplane_step=step,
                )
                new_state = self._advance_body(interval_loads_E)
                next_operating_point = self._operating_point_from_state(
                    new_state, current_operating_point
                )
                self._commit_next_problem(next_operating_point, step, solver.use_arrays)


class AeroelasticUnsteadyProblem(_CoupledUnsteadyProblem):
    """A class used to contain problems that couple aeroelastic wing deformations with
    unsteady aerodynamics.

    This class couples aerodynamic loads with wing structural dynamics (spring-mass-
    damper system) to simulate aeroelastic deformation. Each time step, wing
    deformations are calculated based on the combined effects of each strip's
    aerodynamic, inertial, and spring-damper restoring torsional moments, all taken as y
    components (in the first Airplane's geometry axes) of moments relative to the
    strip's leading edge point.

    The aeroelastic coupling assumes a torsional spring-mass-damper model for each
    spanwise section. Wing motion is prescribed through wing flapping, and each strip's
    aerodynamic moment y components (in the first Airplane's geometry axes, relative to
    the strip's leading edge point) are combined with its inertial and spring restoring
    moments about the same axis and point via ODE integration to produce structural
    deformations.
    """

    __slots__ = (
        "_wing_density",
        "_spring_constant_rad",
        "_damping_constant_rad",
        "_step_discards",
        "_use_analytical_spring_solver",
        "listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz",
        "_listDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz",
    )

    def __init__(
        self,
        movement: aeroelastic_movement_mod.AeroelasticMovement,
        wing_density: float,
        spring_constant_rad: float,
        damping_constant_rad: float,
        step_discards: int = 5,
        use_analytical_spring_solver: bool | np.bool = False,
    ) -> None:
        """The initialization method.

        Sets up the aeroelastic problem with structural parameters for the torsional
        spring-mass-damper model applied to each wing spanwise section. Initializes the
        per-wing structural state time series.

        :param movement: An AeroelasticMovement containing the prescribed motion and
            aerodynamic setup for the aeroelastic simulation.
        :param wing_density: The mass per unit span area of the wing (kg/m^2). Used to
            distribute wing mass across Panels for inertial calculations.
        :param spring_constant_rad: The torsional spring stiffness for the spring-mass-
            damper model (N*m/rad). Controls the restoring moment opposing deformation.
        :param damping_constant_rad: The torsional damping coefficient (N*m*s/rad).
            Controls the viscous damping in the spring-mass-damper system.
        :param step_discards: The number of initial time steps to discard for numerical
            stability (there are inconsistent startup effects from the UVLM solver).
            During these time steps, the solver will run but the results will not be
            applied to the deformation of the Wings. The default is 5.
        :param use_analytical_spring_solver: Determines how each strip's torsional
            spring-damper ODE is solved over a time step. If False, it is integrated
            numerically with scipy's solve_ivp (_spring_numerical_ode). If True, it is
            solved exactly with a matrix exponential, treating the forcing as linear
            between evenly spaced samples (_spring_analytical_ode). The analytical solve
            costs the same for any strip inertia, while the numerical one slows down
            sharply for light strips, whose ODEs are stiff. The analytical solve is
            exact for a FlapDrive's sampled flap acceleration. For a prescribed
            sinusoidal flap motion, the straight lines between samples miss the forcing
            by about (omega * h)^2 / 8 of its amplitude, where omega is the flap's
            angular frequency and h is the time step divided by (_SPRING_FORCING_SAMPLES
            - 1). That is about 5e-6 for a 10 Hz flap at a 0.01 s time step, and much
            less for slower flaps or shorter time steps. Can be a bool or a numpy bool.
            The default is False.
        :return: None
        """
        if not isinstance(
            movement,
            (
                aeroelastic_movement_mod.AeroelasticMovement,
                movements.free_flight_movement.FreeFlightAeroelasticMovement,
            ),
        ):
            raise TypeError("movement must be an AeroelasticMovement.")

        # Generate the initial Airplane at step 0 with no deformation. Changed for the
        # arrays rewrite: it is built from its step parameters, which are recorded for
        # the array path, through the same two halves generate_airplane_at_time_step
        # calls, so it is identical. The old code was:
        # octowrap: off
        # initial_airplane = movement.generate_airplane_at_time_step(
        #     airplane_movement_index=0, step=0
        # )
        # octowrap: on
        # noinspection PyProtectedMember
        initial_airplane_parameters = (
            movement._generate_airplane_parameters_at_time_step(0, 0)
        )
        # noinspection PyProtectedMember
        initial_airplane = movement.airplane_movements[0]._airplane_from_parameters(
            initial_airplane_parameters
        )

        super().__init__(
            movement=movement,
            initial_airplanes=[initial_airplane],
            initial_operating_point=movement.operating_points[0],
        )
        self._record_airplane_step_parameters(0, initial_airplane_parameters)

        # These are the tunable parameters.
        self._wing_density = wing_density  # This is per unit height, in kg/m^2.
        self._spring_constant_rad = spring_constant_rad
        self._damping_constant_rad = damping_constant_rad

        # These are the permanent parameters.
        self._step_discards = step_discards
        self._use_analytical_spring_solver = _parameter_validation.boolLike_return_bool(
            use_analytical_spring_solver, "use_analytical_spring_solver"
        )

        # This is the per-wing time series of the cumulative torsional deformation
        # state, indexed as [wing_idx][entry], where entry 0 is the zero-valued initial
        # state and every generated next step appends one entry, so the last entry is
        # always the state. Each entry is a (num_spanwise_panels + 1,) ndarray whose
        # element n is the y component (radians) of the deformation angle vector that
        # perturbs the corresponding WingCrossSection's angles_Wcsp_to_Wcs_ixyz (angles
        # describing the orientation of the wing cross section axes relative to the wing
        # cross section parent axes using an intrinsic xy'z" sequence). The
        # perturbations' x and z components are structurally zero, so only the y
        # components are stored. The derivative entries are the angle elements' time
        # derivatives (rad/s). They are rates of change of scalar angle components, not
        # angular velocity vector components, and they carry no reference frame ID
        # because differentiating a scalar coordinate involves no rotating basis (see
        # the Angle Component Time Derivatives section of
        # ANGLE_VECTORS_AND_TRANSFORMATIONS.md).
        self.listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz: list[list[np.ndarray]] = []
        self._listDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz: list[
            list[np.ndarray]
        ] = []

        # Initialize per-wing state now that we have the initial Airplane's geometry.
        self._initialize_per_wing_state(initial_airplane)

    # --- Immutable: read only properties ---
    @property
    def _aeroelastic_movement(
        self,
    ) -> aeroelastic_movement_mod.AeroelasticMovement:
        # The parent stores the Movement as a CoreMovement in _movement. The constructor
        # guarantees it is an AeroelasticMovement, so the cast here is safe.
        return cast(
            aeroelastic_movement_mod.AeroelasticMovement,
            self._movement,
        )

    @property
    def wing_density(self) -> float:
        return self._wing_density

    @property
    def spring_constant_rad(self) -> float:
        return self._spring_constant_rad

    @property
    def damping_constant_rad(self) -> float:
        return self._damping_constant_rad

    @property
    def step_discards(self) -> int:
        return self._step_discards

    @property
    def use_analytical_spring_solver(self) -> bool:
        return self._use_analytical_spring_solver

    def _initialize_per_wing_state(self, airplane: geometry.airplane.Airplane) -> None:
        """Allocate per-wing time series lists sized to the Airplane's geometry.

        Called once from __init__ after the initial Airplane is generated. Iterates over
        every Wing in the Airplane and appends one entry per Wing to each per-wing time
        series list. listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz and
        _listDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz are each seeded with a
        zero-valued (num_spanwise_panels + 1,) initial-state entry, so their last
        entries always hold the current structural state.

        :param airplane: The initial Airplane whose Wings define the geometry.
        :return: None
        """
        for wing in airplane.wings:
            num_spanwise_panels = wing.num_spanwise_panels
            assert num_spanwise_panels is not None
            self.listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz.append(
                [np.zeros(num_spanwise_panels + 1, dtype=float)]
            )
            self._listDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz.append(
                [np.zeros(num_spanwise_panels + 1, dtype=float)]
            )

    def _record_null_step_for_wing(self, wing_idx: int) -> None:
        """Append zero-valued entries to the time series lists for a non-aeroelastic
        Wing.

        Called once per time step for Wings backed by a standard WingMovement (no
        deformation). Keeps the time series lists length-consistent with the aeroelastic
        Wings so that indexing by time step is always valid.

        :param wing_idx: Index of the Wing in airplane.wings (and the per-wing lists).
        :return: None
        """
        num_wing_cross_sections = self.listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[
            wing_idx
        ][-1].shape[0]
        self.listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[wing_idx].append(
            np.zeros(num_wing_cross_sections, dtype=float)
        )
        self._listDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz[wing_idx].append(
            np.zeros(num_wing_cross_sections, dtype=float)
        )

    def _calculate_mass_matrix(self, wing: geometry.wing.Wing) -> np.ndarray:
        """Generate the mass distribution matrix for all of a Wing's Panels.

        Distributes the total spanwise mass (wing_density) across Panel areas to form a
        panel-by-panel mass matrix. Each Panel's mass is proportional to its area times
        the specified wing_density.

        :param wing: The Wing whose Panels define the mass distribution.
        :return: A (num_chordwise_panels, num_spanwise_panels, 3) ndarray of floats
            representing the mass at each Panel. The three components are identical
            (mass scalar replicated for x, y, z axes).
        """
        assert wing.panels is not None
        areas = np.array([[panel.area for panel in row] for row in wing.panels])
        return np.repeat(areas[:, :, None], 3, axis=2) * self.wing_density

    def initialize_next_problem(
        self,
        solver: CoupledUnsteadyRingVortexLatticeMethodSolver,
        step: int,
    ) -> None:
        # The solver invokes this on every step. Aeroelasticity only builds the next
        # step's deformed geometry, so there is nothing to do on the final step.
        if step >= self.num_steps - 1:
            return

        aeroelastic_solver = cast(
            "AeroelasticUnsteadyRingVortexLatticeMethodSolver", solver
        )

        next_step = len(self._steady_problems)

        # _calculate_wing_deformation returns a per-wing list: Each element is either
        # the deformation ndarray for an aeroelastic Wing or None for a standard Wing.
        deformationAnglesRad_Wcsp_to_Wcs_ixyz = self._calculate_wing_deformation(
            aeroelastic_solver, next_step
        )

        # The structural model works in radians. The geometry API expects degrees.
        deformationAngles_Wcsp_to_Wcs_ixyz = [
            np.rad2deg(arr) if arr is not None else None
            for arr in deformationAnglesRad_Wcsp_to_Wcs_ixyz
        ]

        # Generate the deformed Airplane at this step. Changed for the arrays rewrite:
        # it is built from its step parameters, which are recorded for the array path,
        # through the same two halves generate_airplane_at_time_step calls, so it is
        # identical. The old code was:
        # octowrap: off
        # airplane = self._aeroelastic_movement.generate_airplane_at_time_step(
        #     airplane_movement_index=0,
        #     step=next_step,
        #     deformationAngles_Wcsp_to_Wcs_ixyz=deformationAngles_Wcsp_to_Wcs_ixyz,
        # )
        # octowrap: on
        # Changed for the arrays rewrite (step 7): the array path records the step
        # parameters without building the Airplane, and appends an _ArrayStep, built
        # into the SteadyProblem when it is first read.
        operating_point = self._aeroelastic_movement.operating_points[next_step]
        if solver.use_arrays:
            self._build_recorded_airplane(
                next_step, deformationAngles_Wcsp_to_Wcs_ixyz, build=False
            )
            self._append_array_step(operating_point)
            return
        airplane = self._build_recorded_airplane(
            next_step, deformationAngles_Wcsp_to_Wcs_ixyz
        )
        assert airplane is not None

        self._steady_problems.append(
            SteadyProblem(
                airplanes=[airplane],
                operating_point=operating_point,
            )
        )

    def _step_airplane_movement(self) -> _core.CoreAirplaneMovement:
        return self._aeroelastic_movement.airplane_movements[0]

    def _build_recorded_airplane(
        self,
        step: int,
        deformationAngles_Wcsp_to_Wcs_ixyz: list[np.ndarray | None],
        build: bool = True,
    ) -> geometry.airplane.Airplane | None:
        """Builds a time step's deformed Airplane from its step parameters, and records
        them for the solvers' array path.

        It replaces the movement's generate_airplane_at_time_step calls in
        AeroelasticUnsteadyProblem.initialize_next_problem and
        FreeFlightAeroelasticUnsteadyProblem.initialize_next_problem.

        It exists so the aeroelastic problems record each time step's values for the
        array path in the same place they build the Airplane, so the recorded values are
        always the ones the Airplane was built from.

        It calls the same two halves as the movement's generate_airplane_at_time_step,
        so the Airplane is identical.

        :param step: The time step.
        :param deformationAngles_Wcsp_to_Wcs_ixyz: A list with one entry per Wing: a
            (num_wing_cross_sections, 3) ndarray of floats of the deformation angles
            that perturb each WingCrossSection's angles_Wcsp_to_Wcs_ixyz (degrees) for
            an aeroelastic Wing, or None for a standard Wing.
        :param build: Whether to build the Airplane. The array path records the step
            parameters without building it (its time step is built when it is first
            read). The default is True.
        :return: The Airplane, or None if it isn't built.
        """
        # noinspection PyProtectedMember
        airplane_parameters = (
            self._aeroelastic_movement._generate_airplane_parameters_at_time_step(
                0,
                step,
                deformationAngles_Wcsp_to_Wcs_ixyz=deformationAngles_Wcsp_to_Wcs_ixyz,
            )
        )
        self._record_airplane_step_parameters(step, airplane_parameters)
        if not build:
            return None
        # noinspection PyProtectedMember
        return self._aeroelastic_movement.airplane_movements[
            0
        ]._airplane_from_parameters(airplane_parameters)

    def _calculate_wing_deformation(
        self,
        solver: AeroelasticUnsteadyRingVortexLatticeMethodSolver,
        step: int,
    ) -> list[np.ndarray | None]:
        """Compute cumulative wing deformation for the current time step.

        Loops over every Wing in the current Airplane. For Wings backed by an
        AeroelasticWingMovement, orchestrates the aero moment extraction and spring ODE
        integration, records the per-wing structural state, and returns the deformation
        array. For Wings backed by a standard WingMovement, records null entries in the
        time series lists and returns None for that Wing.

        :param solver: The solver instance providing aerodynamic moment data
            (moments_GP1_Slep).
        :param step: The current time step index (0-indexed).
        :return: A list of length len(airplane.wings) where each element is either a
            (num_spanwise_panels + 1, 3) ndarray of cumulative deformation angles for an
            aeroelastic Wing or None for a non-aeroelastic Wing. Each row is a (3,)
            angle vector that perturbs the corresponding WingCrossSection's
            angles_Wcsp_to_Wcs_ixyz (angles describing the orientation of the wing cross
            section axes relative to the wing cross section parent axes using an
            intrinsic xy'z" sequence). The units are in radians.
        """
        wing_movements = self._aeroelastic_movement.airplane_movements[0].wing_movements

        # Changed for the arrays rewrite: the array path doesn't read the current time
        # step's Wings. Their counts, chords, and mirroring are fixed for the run, so it
        # reads them from the movements' base Wings, and it reads their Panels' areas
        # and strips' widths from the solver's geometry at the current time step. Since
        # step 7 it builds no Airplane at that time step, so the time step's
        # SteadyProblem is only read on the object path.
        use_arrays = solver.use_arrays
        if use_arrays:
            wings = [wing_movement.base_wing for wing_movement in wing_movements]
        else:
            curr_problem = self._steady_problems[-1]
            assert isinstance(curr_problem, SteadyProblem)
            wings = list(curr_problem.airplanes[0].wings)

        results: list[np.ndarray | None] = []
        panel_offset = 0

        for wing_idx, wing in enumerate(wings):
            wing_movement = wing_movements[wing_idx]
            num_chordwise_panels = wing.num_chordwise_panels
            num_spanwise_panels = wing.num_spanwise_panels
            assert num_spanwise_panels is not None
            num_panels = num_chordwise_panels * num_spanwise_panels

            if isinstance(
                wing_movement,
                aeroelastic_wing_movement_mod.AeroelasticWingMovement,
            ):
                strip_widths: np.ndarray | None = None
                if use_arrays:
                    assert solver._layout_plan is not None
                    assert solver._step_geometries is not None
                    panel_areas, strip_widths = (
                        _springs_arrays.wing_panel_areas_and_strip_widths(
                            solver._layout_plan,
                            solver._step_geometries[solver._current_step],
                            wing_idx,
                            wing.mirror_only,
                        )
                    )
                    mass_matrix = _springs_arrays.panel_mass_matrix(
                        panel_areas, self.wing_density
                    )
                else:
                    mass_matrix = self._calculate_mass_matrix(wing)

                aeroMoments_GP1_Slep = self._extract_aero_moments(
                    solver,
                    num_chordwise_panels,
                    num_spanwise_panels,
                    num_panels,
                    panel_offset,
                )

                # A mirror-meshed Wing's Panel grid runs tip to root spanwise, while the
                # structural solve and the WingCrossSectionMovements that consume its
                # output run root to tip, so flip the spanwise axis of the per-Panel
                # arrays to put them in root-to-tip strip order.
                if wing.mirror_only:
                    mass_matrix = mass_matrix[:, ::-1, :]
                    aeroMoments_GP1_Slep = aeroMoments_GP1_Slep[:, ::-1, :]

                (
                    newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz,
                    newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz,
                ) = self._calculate_spring_moments(
                    num_spanwise_panels=num_spanwise_panels,
                    wing=wing,
                    mass_matrix=mass_matrix,
                    aeroMoments_GP1_Slep=aeroMoments_GP1_Slep,
                    step=step,
                    wing_idx=wing_idx,
                    wing_movement=wing_movement,
                    strip_widths=strip_widths,
                )

                self._record_structural_state(
                    step=step,
                    newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz=(
                        newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz
                    ),
                    newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz=(
                        newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz
                    ),
                    wing_idx=wing_idx,
                )

                # Expand the newly recorded deformation angle y components into the
                # (num_spanwise_panels + 1, 3) deformation angle vectors that perturb
                # the WingCrossSections' angles_Wcsp_to_Wcs_ixyz, which the movement
                # chain consumes.
                results.append(
                    self._build_deformation_vector(
                        self.listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[wing_idx][-1],
                        num_spanwise_panels,
                    )
                )
            else:
                self._record_null_step_for_wing(wing_idx)
                results.append(None)

            panel_offset += num_panels

        return results

    @staticmethod
    def _extract_aero_moments(
        solver: AeroelasticUnsteadyRingVortexLatticeMethodSolver,
        num_chordwise_panels: int,
        num_spanwise_panels: int,
        num_panels: int,
        panel_offset: int,
    ) -> np.ndarray:
        """Extract the aerodynamic moments (in the first Airplane's geometry axes, each
        relative to its strip's leading edge point) from the solver output.

        Uses the strip leading edge points as the moments' reference points, consistent
        with the assumption of a torsional spring at the leading edge. Each strip's
        leading edge point is the leading edge point of its outboard bounding
        WingCrossSection, the same WingCrossSection that receives the strip's torsional
        deformation.

        :param solver: The solver instance with moments_GP1_Slep data.
        :param num_chordwise_panels: Number of chordwise panel rows.
        :param num_spanwise_panels: Number of spanwise panel rows.
        :param num_panels: Total number of panels (num_chordwise * num_spanwise).
        :param panel_offset: The flat panel index offset into solver.moments_GP1_Slep at
            which this Wing's data begins.
        :return: A (num_chordwise_panels, num_spanwise_panels, 3) ndarray of aerodynamic
            moments (in the first Airplane's geometry axes, each relative to its strip's
            leading edge point).
        """
        aeroMoments_GP1_Slep = np.array(
            solver.moments_GP1_Slep[panel_offset : panel_offset + num_panels]
        ).reshape(num_chordwise_panels, num_spanwise_panels, 3)
        return aeroMoments_GP1_Slep

    @staticmethod
    def _build_deformation_vector(
        deformationAnglesYRad_Wcsp_to_Wcs_ixyz: np.ndarray,
        num_spanwise_panels: int,
    ) -> np.ndarray:
        """Construct the deformation angle vectors from scalar torsional angles.

        Expands the stored torsional angle state (one scalar per WingCrossSection) into
        the full (num_spanwise_panels + 1, 3) array of deformation angle vectors that
        perturb the WingCrossSections' angles_Wcsp_to_Wcs_ixyz, using an intrinsic xy'z"
        sequence, which the movement chain consumes.

        :param deformationAnglesYRad_Wcsp_to_Wcs_ixyz: A (num_spanwise_panels + 1,)
            ndarray holding, for each WingCrossSection, the y component (radians) of the
            cumulative deformation angle vector that perturbs its
            angles_Wcsp_to_Wcs_ixyz, using an intrinsic xy'z" sequence.
        :param num_spanwise_panels: Number of spanwise panel rows.
        :return: A (num_spanwise_panels + 1, 3) ndarray of the deformation angle vectors
            (radians) that perturb the WingCrossSections' angles_Wcsp_to_Wcs_ixyz, with
            zero-valued x and z components and the given torsional angles as the y
            components.
        """
        deformationAnglesRad_Wcsp_to_Wcs_ixyz = np.array(
            [
                np.array(
                    [
                        0,
                        deformationAnglesYRad_Wcsp_to_Wcs_ixyz[i + 1],
                        0,
                    ]
                )
                for i in range(num_spanwise_panels)
            ]
        )
        deformationAnglesRad_Wcsp_to_Wcs_ixyz = np.insert(
            deformationAnglesRad_Wcsp_to_Wcs_ixyz, 0, np.array([0, 0, 0]), axis=0
        )
        return deformationAnglesRad_Wcsp_to_Wcs_ixyz

    def _record_structural_state(
        self,
        step: int,
        newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz: np.ndarray,
        newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz: np.ndarray,
        wing_idx: int,
    ) -> None:
        """Append one Wing's new structural state to its time series.

        The recorded state is the y components (radians) of the cumulative deformation
        angle vectors that perturb the Wing's WingCrossSections' angles_Wcsp_to_Wcs_ixyz
        (angles describing the orientation of each wing cross section's axes relative to
        its parent axes using an intrinsic xy'z" sequence), together with those y
        components' time derivatives (rad/s). Both are recorded together, and both are
        held at their previous state during the early unstable time steps.

        :param step: The current time step index.
        :param newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz: A (num_spanwise_panels + 1,)
            ndarray of this time step's new values (radians) of the y components of the
            deformation angle vectors that perturb the WingCrossSections'
            angles_Wcsp_to_Wcs_ixyz, with one element per WingCrossSection, in root-to-
            tip order.
        :param newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz: A
            (num_spanwise_panels + 1,) ndarray of the new time derivatives (rad/s) of
            the y components of the deformation angle vectors that perturb the
            WingCrossSections' angles_Wcsp_to_Wcs_ixyz, with one element per
            WingCrossSection, in root-to-tip order.
        :param wing_idx: Index of the Wing in airplane.wings (and the per-wing lists).
        :return: None
        """
        # Append the cumulative torsional angles and their time derivatives together,
        # holding both at their previous state during the first step_discards steps,
        # whose numerical startup effects cause large aerodynamic forces. The strips'
        # ODEs are re-seeded from the time series' last entries, so recording only one
        # component would seed a mixed state. Each recorded entry is a fresh array, so
        # no time series entry aliases a later one.
        deformationAnglesYRad_Wcsp_to_Wcs_ixyz = (
            self.listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[wing_idx]
        )
        deformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz = (
            self._listDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz[wing_idx]
        )
        if step > self.step_discards:
            deformationAnglesYRad_Wcsp_to_Wcs_ixyz.append(
                np.array(newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz, dtype=float)
            )
            deformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz.append(
                np.array(
                    newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz, dtype=float
                )
            )
        else:
            deformationAnglesYRad_Wcsp_to_Wcs_ixyz.append(
                deformationAnglesYRad_Wcsp_to_Wcs_ixyz[-1].copy()
            )
            deformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz.append(
                deformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz[-1].copy()
            )

    def _calculate_spring_moments(
        self,
        num_spanwise_panels: int,
        wing: geometry.wing.Wing,
        mass_matrix: np.ndarray,
        aeroMoments_GP1_Slep: np.ndarray,
        step: int,
        wing_idx: int,
        wing_movement: aeroelastic_wing_movement_mod.AeroelasticWingMovement,
        strip_widths: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve the torsional spring-damper ODE for each spanwise section.

        Solves the torsional spring-damper ODE independently for each spanwise section,
        accounting for aerodynamic moments, inertial moments, and structural properties.
        The state integrated for each strip is the y component (radians) of the
        cumulative deformation angle vector that perturbs its outboard bounding
        WingCrossSection's angles_Wcsp_to_Wcs_ixyz, using an intrinsic xy'z" sequence,
        together with that y component's time derivative (rad/s). Each strip's two
        rotational inertias (the torsional inertia in its ODE and the flapping-axis
        inertia that scales its prescribed-motion inertial forcing) come from
        _calculate_strip_inertias.

        The spanwise section index runs root to tip, matching the order of the Wing's
        wing_cross_sections, and the mass_matrix and aeroMoments_GP1_Slep arrays must be
        supplied with their spanwise axes in that same root-to-tip order (the caller
        flips them for mirror-meshed Wings, whose panel grids run tip to root).

        :param num_spanwise_panels: Number of spanwise panel rows in the Wing.
        :param wing: The Wing containing geometric and structural definitions.
        :param mass_matrix: A (num_chordwise_panels, num_spanwise_panels, 3) ndarray of
            panel masses, with the spanwise axis in root-to-tip order.
        :param aeroMoments_GP1_Slep: A (num_chordwise_panels, num_spanwise_panels, 3)
            ndarray of aerodynamic moments from the aerodynamic solver (in the first
            Airplane's geometry axes, each relative to its strip's leading edge point),
            with the spanwise axis in root-to-tip order.
        :param step: The current time step index.
        :param wing_idx: Index of the Wing in airplane.wings.
        :param wing_movement: The AeroelasticWingMovement providing the prescribed
            flapping parameters used for inertial moment generation.
        :param strip_widths: A (num_spanwise_panels,) ndarray of floats of the strips'
            span widths (meters), root to tip, which the array path supplies from its
            geometry, or None to read them from the Wing's Panels. The default is None.
        :return: A tuple of two (num_spanwise_panels + 1,) ndarrays: the new values
            (radians) of the y components of the deformation angle vectors that perturb
            the WingCrossSections' angles_Wcsp_to_Wcs_ixyz, and those y components' new
            time derivatives (rad/s), each with one element per WingCrossSection, in
            root-to-tip order.
        """
        newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz = np.zeros(
            num_spanwise_panels + 1, dtype=float
        )
        newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz = np.zeros(
            num_spanwise_panels + 1, dtype=float
        )
        # The current structural state is the last entry of each time series list. Both
        # reads happen before this step's entries are appended, so they see the state at
        # the end of the previous time step.
        lastDeformationAnglesYRad_Wcsp_to_Wcs_ixyz = (
            self.listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[wing_idx][-1]
        )
        lastDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz = (
            self._listDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz[wing_idx][-1]
        )
        dt = self.movement.delta_time
        # Changed for the arrays rewrite: the array path supplies the strips' widths
        # from its geometry and finds the inertias with _springs_arrays.strip_inertias,
        # the same formulas, rather than reading the Wing's Panels.
        if strip_widths is not None:
            torsional_inertias, flapping_axis_inertias = _springs_arrays.strip_inertias(
                mass_matrix,
                [
                    wing_cross_section.chord
                    for wing_cross_section in wing.wing_cross_sections
                ],
                strip_widths,
            )
        else:
            torsional_inertias, flapping_axis_inertias = self._calculate_strip_inertias(
                wing=wing,
                num_spanwise_panels=num_spanwise_panels,
                mass_matrix=mass_matrix,
            )

        # Changed for speed: with the analytical spring solver, all of the Wing's strips
        # are solved together by _solve_strips_analytically, which gives the same
        # results, bit for bit, as solving them one at a time in the loop below (see its
        # docstring). The loop remains for the numerical solver, whose solve_ivp calls
        # can't be batched.
        if self.use_analytical_spring_solver:
            (
                newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[1:],
                newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz[1:],
            ) = self._solve_strips_analytically(
                dt=dt,
                step=step,
                torsional_inertias=torsional_inertias,
                flapping_axis_inertias=flapping_axis_inertias,
                lastDeformationAnglesYRad_Wcsp_to_Wcs_ixyz=(
                    lastDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[1:]
                ),
                lastDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz=(
                    lastDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz[1:]
                ),
                aeroMoments_GP1_Slep=aeroMoments_GP1_Slep,
                wing_movement=wing_movement,
            )
            return (
                newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz,
                newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz,
            )

        for span_panel in range(num_spanwise_panels):
            aeroMomentY_GP1_Slep = np.sum(aeroMoments_GP1_Slep[:, span_panel, 1])
            # Re-seed the strip's ODE from its own state at the end of the previous time
            # step. The state arrays hold one entry per WingCrossSection, and a strip's
            # state lives at its outboard bounding WingCrossSection, index span_panel +
            # 1. The WingCrossSection at index span_panel bounds this strip on its
            # inboard side, and the root WingCrossSection (index 0) is clamped.
            (
                newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[span_panel + 1],
                newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz[span_panel + 1],
            ) = self._calculate_torsional_spring_moment(
                dt,
                torsional_inertia=torsional_inertias[span_panel],
                lastDeformationAngleYRad_Wcsp_to_Wcs_ixyz=(
                    lastDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[span_panel + 1]
                ),
                lastDeformationAngleDerivativeYRad_Wcsp_to_Wcs_ixyz=(
                    lastDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz[span_panel + 1]
                ),
                aeroMomentY_GP1_Slep=aeroMomentY_GP1_Slep,
                step=step,
                flapping_axis_inertia=flapping_axis_inertias[span_panel],
                wing_movement=wing_movement,
            )

        return (
            newDeformationAnglesYRad_Wcsp_to_Wcs_ixyz,
            newDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz,
        )

    def _solve_strips_analytically(
        self,
        dt: float,
        step: int,
        torsional_inertias: np.ndarray,
        flapping_axis_inertias: np.ndarray,
        lastDeformationAnglesYRad_Wcsp_to_Wcs_ixyz: np.ndarray,
        lastDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz: np.ndarray,
        aeroMoments_GP1_Slep: np.ndarray,
        wing_movement: aeroelastic_wing_movement_mod.AeroelasticWingMovement,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve the torsional spring-damper ODE exactly for all of a Wing's strips at
        once.

        This gives the same results, bit for bit, as calling
        _calculate_torsional_spring_moment (and through it _spring_analytical_ode) for
        each strip in turn, which is what _calculate_spring_moments did before. It is
        faster because it does two things once per Wing instead of once per strip:

        It samples the inertial forcing once per Wing. Every inertial moment function
        that _generate_inertial_moment_function returns is the strip's flapping-axis
        inertia I times a function of time g(t) that is the same for all of the Wing's
        strips, with I applied as a single multiplication (see that method's
        docstring). So asking for the function with I = 1.0 returns g(t) exactly, since
        multiplying by 1.0 is exact, and each strip's samples are formed as I * g, which
        equals the per strip g * I or I * g bit for bit, since floating point
        multiplication is commutative.

        It advances all strips across each piece of the time step together. Each strip
        keeps its own piece map (its own torsional inertia), and the maps are stacked
        and passed to _advance_spring_strips, the same stepping code
        _spring_analytical_ode uses for one strip. The sample times come from
        _spring_sample_times, which _spring_analytical_ode uses too.

        It has the same limits as the one strip solve: the forcing is linear between
        samples, and very light strips (near 1e-10 kg*m^2) lose accuracy in the piece
        maps' matrix exponentials (see _advance_spring_strips and _spring_piece_map).

        :param dt: The time step duration (seconds).
        :param step: The current time step index.
        :param torsional_inertias: A (S,) ndarray of floats of the strips' torsional
            inertias (kg*m^2), in root-to-tip order.
        :param flapping_axis_inertias: A (S,) ndarray of floats of the strips'
            flapping-axis inertias (kg*m^2), in root-to-tip order.
        :param lastDeformationAnglesYRad_Wcsp_to_Wcs_ixyz: A (S,) ndarray of floats of
            each strip's deformation angle y component (radians) at the end of the
            previous time step, in root-to-tip order (the outboard WingCrossSections'
            entries, without the clamped root).
        :param lastDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz: A (S,) ndarray of
            floats of those angles' time derivatives (rad/s), in the same order.
        :param aeroMoments_GP1_Slep: A (num_chordwise_panels, S, 3) ndarray of
            aerodynamic moments (in the first Airplane's geometry axes, each relative to
            its strip's leading edge point), with the spanwise axis in root-to-tip
            order.
        :param wing_movement: The AeroelasticWingMovement providing the prescribed
            flapping parameters used for inertial moment generation.
        :return: A tuple of two (S,) ndarrays of floats: each strip's new deformation
            angle y component (radians) and its new time derivative (rad/s), at the end
            of the time step, in root-to-tip order.
        """
        num_strips = torsional_inertias.shape[0]

        # The same time step bounds as _calculate_torsional_spring_moment (with its
        # default two time points), and the same sample times as _spring_analytical_ode.
        t = np.linspace(dt * (step - 1), dt * step, 2)
        sample_times, piece_duration = _spring_sample_times(t[0], t[-1])

        # Sample the strip independent part of the inertial forcing, g(t), once for the
        # whole Wing (see the docstring for why this is exact). With an inertia of 1.0,
        # the inertial moment function returns the Wing's flap angular acceleration
        # (rad/s^2): the prescribed motion's, or a FlapDrive's recorded one. This goes
        # through self, so a subclass's override (such as the FlapDrive's) applies,
        # exactly as in the per strip solve.
        flap_angular_acceleration_rad_func = self._generate_inertial_moment_function(
            1.0, wing_movement=wing_movement
        )
        flap_angular_accelerations_rad = np.array(
            [
                float(flap_angular_acceleration_rad_func(float(sample_time)))
                for sample_time in sample_times
            ],
            dtype=float,
        )

        # Each strip's total forcing at each sample: its constant aerodynamic moment
        # plus its inertial moment, its flapping-axis inertia times the flap angular
        # acceleration (I * g). The aerodynamic moment is summed per strip, exactly as
        # in the per strip solve, so its summation order is unchanged. Row s, column i
        # equals float(aero_moment + inertial_moment_func(sample_time)) in
        # _spring_analytical_ode for strip s and sample i.
        aero_moments = np.array(
            [np.sum(aeroMoments_GP1_Slep[:, strip, 1]) for strip in range(num_strips)],
            dtype=float,
        )
        moments = (
            aero_moments[:, np.newaxis]
            + flapping_axis_inertias[:, np.newaxis] * flap_angular_accelerations_rad
        )

        # Each strip's piece map (its own torsional inertia), stacked into (S, 2, 4).
        piece_maps = np.stack(
            [
                _spring_piece_map(
                    self.spring_constant_rad,
                    self.damping_constant_rad,
                    float(torsional_inertias[strip]),
                    piece_duration,
                )
                for strip in range(num_strips)
            ]
        )

        # Advance every strip across the time step together, with the same stepping code
        # _spring_analytical_ode uses for one strip.
        states = np.column_stack(
            (
                lastDeformationAnglesYRad_Wcsp_to_Wcs_ixyz,
                lastDeformationAnglesDerivativeYRad_Wcsp_to_Wcs_ixyz,
            )
        ).astype(float)
        new_states = _advance_spring_strips(piece_maps, moments, states)

        return new_states[:, 0].copy(), new_states[:, 1].copy()

    @staticmethod
    def _calculate_strip_inertias(
        wing: geometry.wing.Wing,
        num_spanwise_panels: int,
        mass_matrix: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calculate the two rotational inertias of each of a Wing's strips.

        The structural model uses two distinct inertias per strip. The torsional
        inertia, (1 / 2) * M * L^2, is the inertia paired with the strip's torsional
        deformation state: it divides the net moment in the strip's spring-damper ODE.
        The flapping-axis inertia, (1 / 12) * M * (L^2 + W^2) + M * d^2, is the inertia
        of the strip (modeled as a rectangular prism) about the flapping axis, with the
        M * d^2 term applying the parallel axis theorem: it never appears in the ODE
        directly, and instead scales the prescribed flapping acceleration into the ODE's
        inertial forcing moment. In both expressions, M is the strip's mass, L is its
        mean chord, W is its span width, and d is the distance from the flapping axis to
        its centroid, accumulated across strips in half-span-width increments.

        The strip index runs root to tip, matching the order of the Wing's
        wing_cross_sections, and the mass_matrix must be supplied with its spanwise axis
        in that same root-to-tip order (the panel geometry reads flip the index for
        mirror-meshed Wings, whose panel grids run tip to root).

        :param wing: The Wing containing geometric and structural definitions.
        :param num_spanwise_panels: Number of spanwise panel rows in the Wing.
        :param mass_matrix: A (num_chordwise_panels, num_spanwise_panels, 3) ndarray of
            panel masses, with the spanwise axis in root-to-tip order.
        :return: A tuple of two (num_spanwise_panels,) ndarrays of floats: the strips'
            torsional inertias and their flapping-axis inertias (both kg*m^2), in root-
            to-tip order.
        """
        torsional_inertias = np.zeros(num_spanwise_panels, dtype=float)
        flapping_axis_inertias = np.zeros(num_spanwise_panels, dtype=float)
        assert wing.panels is not None
        # This is the distance from the flapping axis to the strip's centroid,
        # accumulated in half-span-width increments.
        d = 0.0
        for span_panel in range(num_spanwise_panels):
            mass = mass_matrix[:, span_panel, :].sum()
            L = (
                wing.wing_cross_sections[span_panel].chord
                + wing.wing_cross_sections[span_panel + 1].chord
            ) / 2
            # The span_panel index runs root to tip, matching the wing_cross_sections
            # list, but a mirror-meshed Wing's Panel grid runs tip to root spanwise, so
            # map the index when reading Panel geometry.
            if wing.mirror_only:
                panel_span_index = num_spanwise_panels - 1 - span_panel
            else:
                panel_span_index = span_panel
            W: float = float(
                np.linalg.norm(wing.panels[0][panel_span_index].frontLeg_G)
            )
            d += W / 2
            torsional_inertias[span_panel] = 1 / 2 * mass * (L**2)
            flapping_axis_inertias[span_panel] = 1 / 12 * mass * (
                L**2 + W**2
            ) + mass * (d**2)
            d += W / 2
        return torsional_inertias, flapping_axis_inertias

    def _calculate_torsional_spring_moment(
        self,
        dt: float,
        torsional_inertia: float,
        lastDeformationAngleYRad_Wcsp_to_Wcs_ixyz: float,
        lastDeformationAngleDerivativeYRad_Wcsp_to_Wcs_ixyz: float,
        aeroMomentY_GP1_Slep: float,
        step: int,
        flapping_axis_inertia: float,
        wing_movement: aeroelastic_wing_movement_mod.AeroelasticWingMovement,
        num_steps: int = 2,
    ) -> tuple[float, float]:
        """Solve the torsional spring-damper ODE for a single strip.

        Integrates the forced torsional damped harmonic oscillator equation:
        I * d^2(theta)/dt^2 = M_aero + M_inertial - k * theta - c * d(theta)/dt, where
        I is the strip's torsional inertia and k and c are the problem's
        spring_constant_rad and damping_constant_rad.

        The state integrated is the y component (radians) of the cumulative deformation
        angle vector that perturbs the strip's outboard bounding WingCrossSection's
        angles_Wcsp_to_Wcs_ixyz, using an intrinsic xy'z" sequence, together with that
        y component's time derivative (rad/s). Returns their new values at the end of
        the time step.

        :param dt: The time step duration (seconds).
        :param torsional_inertia: The strip's torsional rotational inertia (kg*m^2),
            the I dividing the net moment in the ODE above.
        :param lastDeformationAngleYRad_Wcsp_to_Wcs_ixyz: The value (radians), at the
            end of the previous time step, of the y component of the deformation angle
            vector that perturbs the strip's outboard bounding WingCrossSection's
            angles_Wcsp_to_Wcs_ixyz. It seeds the integration.
        :param lastDeformationAngleDerivativeYRad_Wcsp_to_Wcs_ixyz: The time derivative
            (rad/s), at the end of the previous time step, of the y component of the
            deformation angle vector that perturbs the strip's outboard bounding
            WingCrossSection's angles_Wcsp_to_Wcs_ixyz. It seeds the integration.
        :param aeroMomentY_GP1_Slep: The strip's torsional aerodynamic forcing (N*m):
            the sum, over its chordwise Panels, of the y components of their
            aerodynamic moments (in the first Airplane's geometry axes, relative to the
            strip's leading edge point).
        :param step: The current time step index (used for inertial moment evaluation).
        :param flapping_axis_inertia: The strip's rotational inertia about the flapping
            axis (kg*m^2), including the parallel axis theorem term. It never divides
            the net moment in the ODE above; it only scales the prescribed flapping
            acceleration into the inertial forcing moment M_inertial.
        :param wing_movement: The AeroelasticWingMovement whose prescribed flapping
            parameters are used.
        :param num_steps: Number of time sub-steps for numerical integration. The
            default is 2.
        :return: A tuple of two floats: the new value (radians) of the y component of
            the deformation angle vector that perturbs the strip's outboard bounding
            WingCrossSection's angles_Wcsp_to_Wcs_ixyz, and that y component's new time
            derivative (rad/s), both at the end of the time step.
        """
        t = np.linspace(dt * (step - 1), dt * step, num_steps)

        # Solve the forced spring-damper ODE, either exactly (for any strip inertia) or
        # by numerical integration, as use_analytical_spring_solver chooses. Both take
        # the same arguments and return the same state.
        spring_solver = (
            self._spring_analytical_ode
            if self.use_analytical_spring_solver
            else self._spring_numerical_ode
        )
        return spring_solver(
            t,
            self.spring_constant_rad,
            self.damping_constant_rad,
            torsional_inertia,
            lastDeformationAngleYRad_Wcsp_to_Wcs_ixyz,
            lastDeformationAngleDerivativeYRad_Wcsp_to_Wcs_ixyz,
            aeroMomentY_GP1_Slep,
            self._generate_inertial_moment_function(
                flapping_axis_inertia, wing_movement=wing_movement
            ),
        )

    @staticmethod
    def _generate_inertial_moment_function(
        flapping_axis_inertia: float,
        wing_movement: aeroelastic_wing_movement_mod.AeroelasticWingMovement,
    ) -> Callable[[float], float]:
        """Generate the prescribed wing motion inertial moment function.

        Extracts the prescribed flapping motion from the wing_movement definition and
        creates a callable inertial moment function M_inertial = I *
        d^2(theta_prescribed)/dt^2, where I is the strip's flapping-axis inertia.
        Supports sinusoidal and custom spacing functions.

        The returned function must apply I as a single multiplication, first or last,
        to a function of time that doesn't depend on I, as every branch below does.
        _solve_strips_analytically relies on this: it asks for the function once per
        Wing with I = 1.0 and multiplies the samples by each strip's I, which is only
        bit for bit equal to calling each strip's own function if I enters this way.
        Overrides must keep it too.

        :param flapping_axis_inertia: The strip's rotational inertia about the
            flapping axis (kg*m^2).
        :param wing_movement: The AeroelasticWingMovement whose prescribed flapping
            parameters are used.
        :return: A callable function that accepts time and returns the inertial moment
            (N*m) due to the prescribed wing motion acceleration. For a zero flapping
            amplitude (no prescribed flapping), the returned function is identically
            zero regardless of the spacing. For sinusoidal spacing: M_inertial = -I * b^2 *
            sin(b * t + h) * A, where I = flapping_axis_inertia, b = 2 * pi / period,
            h = phase, A = amplitude. For custom spacing, uses the
            AeroelasticWingMovement's spacingAnglesSecondDerivative_Gs_to_Wn_ixyz, which
            its constructor guarantees is present whenever the spacing is a custom
            callable.
        """
        amp = wing_movement.ampAngles_Gs_to_Wn_ixyz[0]

        # A wing with no prescribed flapping applies no inertial moment. Return the zero
        # function before computing the flapping frequency, whose 2 * pi / period
        # expression is undefined for the zero period that a zero amplitude requires.
        if amp == 0.0:
            return lambda time: 0.0

        b_rad = 2 * np.pi / wing_movement.periodAngles_Gs_to_Wn_ixyz[0]
        h_rad = np.deg2rad(wing_movement.phaseAngles_Gs_to_Wn_ixyz[0])
        spacing = wing_movement.spacingAngles_Gs_to_Wn_ixyz[0]
        if spacing == "sine":
            # Since amp is in degrees (ampAngles_Gs_to_Wn_ixyz), convert to radians so
            # the inertial moment (N*m) is consistent with the SI spring-damper ODE.
            moment_func = (
                lambda time: -1
                * (b_rad**2)
                * np.sin(b_rad * time + h_rad)
                * np.deg2rad(amp)
                * flapping_axis_inertia
            )
        elif spacing == "uniform":
            raise ValueError(
                "Sawtooth function (uniform spacing) is not differentiable, "
                "cannot be used for inertial moment function."
            )
        elif callable(spacing):
            # The AeroelasticWingMovement's constructor guarantees a matching second
            # derivative whenever the spacing component is a custom callable.
            deriv = wing_movement.spacingAnglesSecondDerivative_Gs_to_Wn_ixyz[0]
            assert deriv is not None
            # deriv is the second derivative before amplitude scaling, and amp is in
            # degrees, so convert to radians to keep the moment in N*m.
            moment_func = (
                lambda time: np.deg2rad(amp) * deriv(time) * flapping_axis_inertia
            )

        return moment_func

    @staticmethod
    def _spring_numerical_ode(
        t: np.ndarray,
        spring_constant_rad: float,
        damping_constant_rad: float,
        torsional_inertia: float,
        theta0_rad: float,
        theta_derivative0_rad: float,
        aero_moment: float,
        inertial_moment_func: Callable[[float], float],
    ) -> tuple[float, float]:
        """Numerically integrate the torsional spring-damper ODE.

        Solves the second-order forced ODE: I * d^2(theta)/dt^2 = M_aero +
        M_inertial(t) - k * theta - c * d(theta)/dt

        using scipy.integrate.solve_ivp with tolerances a few orders of magnitude
        stricter than scipy's defaults. This integration is re-seeded from the previous
        state at every outer time step, so its local errors compound across a
        simulation rather than being controlled within a single integration. The
        stricter tolerances guard against that accumulation, and against the absolute
        tolerance floor swamping small torsional responses, at a cost that is small
        relative to the aerodynamic solve.

        :param t: A (N,) ndarray of time points for integration evaluation.
        :param spring_constant_rad: The spring constant (N*m/rad), the k in the ODE
            above.
        :param damping_constant_rad: The damping constant (N*m*s/rad), the c in the ODE
            above.
        :param torsional_inertia: The strip's torsional rotational inertia (kg*m^2),
            the I in the ODE above.
        :param theta0_rad: Initial angular displacement (radians).
        :param theta_derivative0_rad: The initial angular displacement's time
            derivative (rad/s).
        :param aero_moment: Constant aerodynamic moment acting on the section (N*m).
        :param inertial_moment_func: A callable function of time that returns the
            inertial moment from prescribed motion acceleration (N*m).
        :return: A tuple of two floats: the final angle (radians) and its time
            derivative (rad/s) at the last time point in t.
        """

        def external_moment(time: float) -> float:
            """Total external moment M_external (aerodynamic + inertial from prescribed
            motion)."""
            return float(aero_moment + inertial_moment_func(time))

        def ode(time: float, y: np.ndarray) -> np.ndarray:
            """ODE system: the state is (theta, d(theta)/dt), and d^2(theta)/dt^2 =
            (M_external - c * d(theta)/dt - k * theta) / I."""
            theta_rad, theta_derivative_rad = y
            return np.array(
                [
                    theta_derivative_rad,
                    (
                        external_moment(time)
                        - damping_constant_rad * theta_derivative_rad
                        - spring_constant_rad * theta_rad
                    )
                    / torsional_inertia,
                ]
            )

        sol = solve_ivp(
            ode,
            (t[0], t[-1]),
            np.array([theta0_rad, theta_derivative0_rad], dtype=float),
            t_eval=t,
            rtol=_SPRING_ODE_RELATIVE_TOLERANCE,
            atol=_SPRING_ODE_ABSOLUTE_TOLERANCE_RAD,
        )

        final_theta_rad = float(sol.y[0][-1])
        final_theta_derivative_rad = float(sol.y[1][-1])

        return final_theta_rad, final_theta_derivative_rad

    @staticmethod
    def _spring_analytical_ode(
        t: np.ndarray,
        spring_constant_rad: float,
        damping_constant_rad: float,
        torsional_inertia: float,
        theta0_rad: float,
        theta_derivative0_rad: float,
        aero_moment: float,
        inertial_moment_func: Callable[[float], float],
    ) -> tuple[float, float]:
        """Solve the torsional spring-damper ODE exactly over a time step.

        Solves the same second-order forced ODE as _spring_numerical_ode: I *
        d^2(theta)/dt^2 = M_aero + M_inertial(t) - k * theta - c * d(theta)/dt

        The ODE is linear with constant coefficients, so it has an exact solution. The
        inertial moment is sampled at _SPRING_FORCING_SAMPLES evenly spaced times across
        the time step and treated as linear between them, and over each of those pieces
        the solution is advanced exactly with a matrix exponential. Unlike numerical
        integration, this costs the same for any torsional inertia: a light strip, whose
        ODE is stiff (its fastest mode decays at about c / I), needs no smaller step. A
        FlapDrive's flap angular acceleration is linear between samples at the same
        times, so for it the solve is exact. For a smooth forcing, such as a prescribed
        sinusoidal flap, the linear pieces are the only approximation.

        :param t: A (N,) ndarray of time points. Only its first and last elements are
            used, as the start and end of the time step.
        :param spring_constant_rad: The spring constant (N*m/rad), the k in the ODE
            above.
        :param damping_constant_rad: The damping constant (N*m*s/rad), the c in the ODE
            above.
        :param torsional_inertia: The strip's torsional rotational inertia (kg*m^2),
            the I in the ODE above.
        :param theta0_rad: Initial angular displacement (radians).
        :param theta_derivative0_rad: The initial angular displacement's time
            derivative (rad/s).
        :param aero_moment: Constant aerodynamic moment acting on the section (N*m).
        :param inertial_moment_func: A callable function of time that returns the
            inertial moment from prescribed motion acceleration (N*m).
        :return: A tuple of two floats: the final angle (radians) and its time
            derivative (rad/s) at the last time point in t.
        """
        # Sample the total forcing (the constant aerodynamic moment plus the inertial
        # moment) at evenly spaced times across the time step.
        #
        # Changed for speed: the sample times and the piece stepping below are now
        # shared with _solve_strips_analytically, which solves all of a Wing's strips at
        # once, through _spring_sample_times and _advance_spring_strips, so the math
        # lives in one place. The results are the same bit for bit.
        # octowrap: off
        # sample_times = np.linspace(t[0], t[-1], _SPRING_FORCING_SAMPLES)
        # piece_duration = float(sample_times[1] - sample_times[0])
        # octowrap: on
        sample_times, piece_duration = _spring_sample_times(t[0], t[-1])
        moments = [
            float(aero_moment + inertial_moment_func(float(sample_time)))
            for sample_time in sample_times
        ]

        # Every piece has the same duration, so one piece map serves them all.
        piece_map = _spring_piece_map(
            spring_constant_rad,
            damping_constant_rad,
            torsional_inertia,
            piece_duration,
        )

        # Advance the state across each piece in turn (see _advance_spring_strips), as a
        # single strip.
        # octowrap: off
        # state = np.array([theta0_rad, theta_derivative0_rad], dtype=float)
        # for piece in range(_SPRING_FORCING_SAMPLES - 1):
        #     start_moment = moments[piece]
        #     moment_change = moments[piece + 1] - start_moment
        #     state = piece_map @ np.array(
        #         [state[0], state[1], start_moment, moment_change], dtype=float
        #     )
        # return float(state[0]), float(state[1])
        # octowrap: on
        new_state = _advance_spring_strips(
            piece_map[np.newaxis],
            np.array(moments, dtype=float)[np.newaxis],
            np.array([[theta0_rad, theta_derivative0_rad]], dtype=float),
        )[0]

        return float(new_state[0]), float(new_state[1])


class FreeFlightAeroelasticUnsteadyProblem(AeroelasticUnsteadyProblem):
    """A class used to contain problems with aeroelastic unsteady aerodynamics and rigid
    body dynamics."""

    __slots__ = (
        "_wing_density",
        "_spring_constant_rad",
        "_damping_constant_rad",
        "_I_BP1_CgP1",
        "_mass",
        "_external_loads_fn",
        "_external_loads_validated",
        "_k_max",
        "_mujoco_model",
        "_approximations",
        "_carried_relaxation_factor",
        "_run_checks",
        "run_check_angles_of_attack_deg",
        "run_check_largest_strengths",
        "run_check_strength_growths",
        "run_check_condition_numbers",
    )

    def __init__(
        self,
        movement: movements.free_flight_movement.FreeFlightAeroelasticMovement,
        wing_density: float,
        spring_constant_rad: float,
        damping_constant_rad: float,
        mass: float | int,
        I_BP1_CgP1: np.ndarray | Sequence[Sequence[float | int]],
        external_loads_fn: (
            Callable[
                [
                    operating_point_mod.OperatingPoint,
                    geometry.airplane.Airplane,
                ],
                tuple[np.ndarray, np.ndarray],
            ]
            | None
        ) = None,
        k_max: int = 20,
        integrator: str = "RK4",
        extra_xml: dict[str, str] | None = None,
        mujoco_assets: dict[str, bytes] | None = None,
        step_discards: int = 5,
        use_analytical_spring_solver: bool | np.bool = False,
        approximations: approximations_mod.Approximations | None = None,
        run_checks: run_checks_mod.RunChecks | None = None,
    ) -> None:
        """The initialization method.

        :param movement: The FreeFlightAeroelasticMovement that defines the prescribed
            Airplane geometry for this FreeFlightUnsteadyProblem. The initial Airplane
            and OperatingPoint are derived from the FreeFlightAeroelasticMovement at the
            first time step. The FreeFlightAeroelasticMovement must contain exactly one
            AirplaneMovement; multi-airplane free flight is not supported in this
            release.
        :param mass: A number (int or float) representing the mass of the Airplane. It
            must be greater than zero and will be converted internally to a float. The
            units are in kilograms. It must satisfy weight == mass * np.linalg.norm(g_E)
            within floating point tolerance, where weight is the Airplane's weight and
            g_E is the OperatingPoint's gravitational acceleration, which keeps the
            Airplane's weight, the supplied mass, and the gravitational field mutually
            consistent.
        :param I_BP1_CgP1: An array-like object of numbers (int or float) with shape
            (3,3) representing the inertia matrix of the Airplane (in the first
            Airplane's body axes, relative to the first Airplane's CG). It must be
            symmetric. Can be a tuple, list, or ndarray. Values are converted to floats
            internally. The units are in kilogram square meters.
        :param external_loads_fn: A callable that computes additional forces and moments
            to apply to the Airplane during the simulation. It takes an OperatingPoint
            and an Airplane and returns a tuple of two (3,) ndarrays of floats: the
            additional force (in wind axes, in Newtons) and the additional moment (in
            wind axes, relative to the first Airplane's CG, in Newton meters). The
            return value is validated on the callable's first invocation; a return that
            is not a pair of (3,) finite numeric vectors raises a descriptive error. The
            physical correctness of the forces and moments themselves is not checked.
            Setting this to None applies no additional loads. The default is None. This
            is the only mechanism for non-aerodynamic loads in free flight: the
            OperatingPoint's externalFX_W is never applied and must be zero.
        :param k_max: An int giving the maximum number of strongly coupled sub-
            iterations per free-flight time step. Each time step drives the aerodynamic
            loads and the rigid body state to mutual consistency with an Aitken-relaxed
            fixed-point sub-iteration; this caps the iterations spent before the step is
            accepted. A step that reaches the cap without converging is accepted anyway,
            with a warning. It must be greater than zero and will be converted
            internally to an int. Raising it trades more work per step for a tighter
            solve when convergence is slow, which can happen for a very light vehicle (a
            large added-mass ratio). The default is 20.
        :param integrator: A str naming the MuJoCo integrator used to advance the rigid
            body dynamics. It must be one of "Euler", "RK4", "implicit", or
            "implicitfast". The choice is baked into the generated MuJoCo model XML, so
            it survives saving and loading. "RK4" is accurate for smooth dynamics but
            handles contacts poorly, so runs with collision geometry (injected via
            extra_xml) should prefer "implicit" or "implicitfast". The default is "RK4".
        :param extra_xml: A dict mapping injection point names to XML fragment strings
            to inject into the MuJoCo model's XML. Supported keys are "default",
            "asset", "visual", "worldbody", and "body". Setting this to None injects no
            extra XML. The default is None. The argument is checked to be a dict (or
            None) whose keys are supported injection points and whose values are
            strings; the XML fragments themselves are not validated, which is left to
            MuJoCo, so this is an advanced-user parameter. Any file a fragment
            references (such as a mesh) must be supplied through mujoco_assets, and
            construction raises a ValueError if a fragment references an on-disk path
            instead.
        :param mujoco_assets: A dict mapping virtual filenames to their binary contents
            for the MuJoCo model. Setting this to None provides no extra assets. The
            default is None. Each key must be a bare filename with a nonempty extension
            (for example "body.stl"), with no path separators or drive prefixes, because
            MuJoCo selects its asset decoder from the extension and machine-specific
            paths must stay out of saved files. Supply a file by reading its bytes (for
            example Path("body.stl").read_bytes()) under the virtual filename that the
            extra_xml fragments reference. Whether a referenced asset is actually
            supplied is left to MuJoCo, so this is an advanced-user parameter. The
            assets are serialized into saved files, so a FreeFlightUnsteadyProblem built
            with mujoco_assets saves and loads without touching the filesystem.
        :param step_discards: The number of initial time steps to discard for numerical
            stability (there are inconsistent startup effects from the UVLM solver).
            During these time steps, the solver will run but the results will not be
            applied to the deformation of the Wings. It is passed to
            AeroelasticUnsteadyProblem. The default is 5.
        :param use_analytical_spring_solver: Determines whether each strip's torsional
            spring-damper ODE is solved exactly (True) or integrated numerically
            (False). It is passed to AeroelasticUnsteadyProblem, whose initialization
            method describes the two. Can be a bool or a numpy bool. The default is
            False.
        :param approximations: An Approximations holding the opt in approximations that
            make the strongly coupled sub-iteration faster in exchange for small,
            measured changes to the results (see the Approximations class), or None. If
            None, a default Approximations is used, which turns every approximation off,
            so the results are exactly the reference results. The default is None.
        :param run_checks: A RunChecks holding the thresholds at which the run warns
            that it is outside the UVLM's normal operating range and at which it stops
            because its solve has broken down (see the RunChecks class), or None. If
            None, a default RunChecks is used, with the measured thresholds. The default
            is None.
        :return: None
        """
        if not isinstance(movement, free_flight_movement.FreeFlightAeroelasticMovement):
            raise TypeError("movement must be a FreeFlightAeroelasticMovement.")

        if len(movement.airplane_movements) != 1:
            raise ValueError(
                "movement must have exactly one AirplaneMovement. "
                "Multi-airplane free flight is not supported in this release."
            )

        # Derive the initial Airplane and OperatingPoint from the
        # FreeFlightAeroelasticMovement's first time step. SteadyProblem mutates each
        # Panel's GP1_CgP1 attributes once, so the initial Airplane must be a fresh
        # object, which generate_airplane_at_time_step returns.
        initial_airplane_movement = movement.airplane_movements[0]
        initial_airplane = initial_airplane_movement.generate_airplane_at_time_step(
            step=0, delta_time=movement.delta_time
        )
        initial_operating_point = movement.operating_point_movement.operating_points[0]
        super().__init__(
            movement=movement,
            wing_density=wing_density,
            spring_constant_rad=spring_constant_rad,
            damping_constant_rad=damping_constant_rad,
            step_discards=step_discards,
            use_analytical_spring_solver=use_analytical_spring_solver,
            # initial_airplanes=[initial_airplane],
            # initial_operating_point=initial_operating_point,
        )

        I_BP1_CgP1 = _parameter_validation.m_by_n_number_arrayLike_return_float(
            I_BP1_CgP1, "I_BP1_CgP1", 3, 3
        )
        if not np.allclose(I_BP1_CgP1, I_BP1_CgP1.T):
            raise ValueError("I_BP1_CgP1 must be symmetric.")
        self._I_BP1_CgP1 = I_BP1_CgP1
        self._I_BP1_CgP1.flags.writeable = False

        self._mass = _parameter_validation.number_in_range_return_float(
            mass,
            "mass",
            min_val=0.0,
            min_inclusive=False,
        )

        # The Airplane's weight, the supplied mass, and the gravitational field must be
        # mutually consistent: weight == mass * |g_E|. The free-flight dynamics derive
        # the gravitational force as mass * g_E, while the Airplane's weight is used
        # elsewhere (for example by the trim functions), so a disagreement would be a
        # silent modeling error. g_E is constant across the run, so checking the initial
        # OperatingPoint suffices. A zero g_E (the default, no gravitational field)
        # consistently requires a zero weight.
        expected_weight = self._mass * float(
            np.linalg.norm(initial_operating_point.g_E)
        )
        if not np.isclose(initial_airplane.weight, expected_weight):
            raise ValueError(
                "The Airplane's weight must equal mass * |g_E| within floating point "
                f"tolerance: the Airplane's weight is {initial_airplane.weight} N, but "
                f"mass * |g_E| is {expected_weight} N. Set the Airplane's weight, the "
                "mass, and the OperatingPoint's g_E so they agree (for a zero-gravity "
                "simulation, leave both g_E and the weight at zero)."
            )

        # The free-flight dynamics never apply externalFX_W: Non-aerodynamic loads enter
        # free flight only through external_loads_fn, which is strictly more capable
        # (full force and moment, time varying). A nonzero value would be silently
        # ignored, so raise instead.
        if initial_operating_point.externalFX_W != 0.0:
            raise ValueError(
                "The OperatingPoint's externalFX_W must be zero for free flight. The "
                "free-flight dynamics never apply externalFX_W; use external_loads_fn "
                "to model thrust or other additional loads."
            )

        if external_loads_fn is not None and not callable(external_loads_fn):
            raise TypeError("external_loads_fn must be callable or None.")
        self._external_loads_fn = external_loads_fn

        # Tracks whether the external_loads_fn's return structure has been validated.
        # The return contract is static across time steps, so it is checked once, on the
        # function's first invocation in initialize_next_problem, rather than every
        # step.
        self._external_loads_validated = False

        # This is the cap on the strongly coupled sub-iteration count per free-flight
        # time step. The remaining sub-iteration tunables stay module constants by
        # design (they are universal dimensionless constants), so the cap is the only
        # one exposed.
        self._k_max = _parameter_validation.int_in_range_return_int(
            k_max,
            "k_max",
            min_val=0,
            min_inclusive=False,
        )

        # These are the opt in approximations of the strongly coupled sub-iteration (see
        # the Approximations class). None means every approximation is off. The run's
        # log says when any is on, since its results are then not the reference ones.
        self._approximations = _validate_approximations(approximations)
        if self._approximations.any_enabled:
            _logger.info(
                "Free flight approximations are on: %s.",
                self._approximations.describe(),
            )

        # This is the relaxation factor carried from one free flight time step to the
        # next when adaptive_relaxation is on. It is None until a time step has carried
        # one, and it stays None when adaptive_relaxation is off.
        self._carried_relaxation_factor: float | None = None

        # These are the run's operating range checks (see the RunChecks class), and the
        # histories the solver fills with each finished time step's checked values: the
        # angle of attack (deg), the largest bound ring vortex strength (m^2/s), the
        # strength growth over the largest of every earlier time step, and the bound
        # system's estimated condition number (None where not measured).
        self._run_checks = _validate_run_checks(run_checks)
        self.run_check_angles_of_attack_deg: list[float] = []
        self.run_check_largest_strengths: list[float] = []
        self.run_check_strength_growths: list[float | None] = []
        self.run_check_condition_numbers: list[float | None] = []

        # Validate the integrator name against the supported MuJoCo integrators. The
        # MuJoCoModel sets the validated name in the generated model XML's option
        # element, so the choice survives saving and loading.
        integrator = _parameter_validation.str_return_str(integrator, "integrator")
        if integrator not in _MUJOCO_INTEGRATORS:
            raise ValueError(
                f'integrator "{integrator}" is not a supported MuJoCo integrator; '
                f"expected one of {sorted(_MUJOCO_INTEGRATORS)}."
            )

        # Validate the extra_xml injection-point dict (it must be a dict, or None, whose
        # keys are permitted injection points and whose values are XML fragment strings)
        # and rebuild it from the validated values. Deeper XML correctness is left to
        # MuJoCo's own parser. The integrator, extra_xml, and mujoco_assets arguments
        # are the only raw user input forwarded to the MuJoCoModel, which performs no
        # validation of its own.
        if extra_xml is not None:
            if not isinstance(extra_xml, dict):
                raise TypeError("extra_xml must be a dict or None.")
            validated_extra_xml: dict[str, str] = {}
            for key, value in extra_xml.items():
                if key not in _EXTRA_XML_INJECTION_POINTS:
                    raise ValueError(
                        f'extra_xml key "{key}" is not a permitted injection point; '
                        f"expected one of {sorted(_EXTRA_XML_INJECTION_POINTS)}."
                    )
                validated_extra_xml[key] = _parameter_validation.str_return_str(
                    value, f'extra_xml["{key}"]'
                )
            extra_xml = validated_extra_xml

        # Validate the mujoco_assets dict (it must be a dict, or None, mapping str
        # filenames to bytes, where each filename is a bare basename with a nonempty
        # extension). Whether a referenced asset is actually supplied is left to
        # MuJoCo's own parser.
        if mujoco_assets is not None:
            if not isinstance(mujoco_assets, dict):
                raise TypeError("mujoco_assets must be a dict or None.")
            for filename, contents in mujoco_assets.items():
                if not isinstance(filename, str):
                    raise TypeError(
                        "mujoco_assets keys must be str filenames, not "
                        f"{type(filename).__name__}."
                    )

                # Windows path rules recognize both separator styles and drive prefixes,
                # so a single PureWindowsPath check rejects every path shape on all
                # platforms. The basename requirement keeps machine-specific paths out
                # of saved files.
                if PureWindowsPath(filename).name != filename:
                    raise ValueError(
                        f'mujoco_assets key "{filename}" must be a bare filename '
                        "with no path separators or drive prefixes."
                    )

                # MuJoCo selects its asset decoder from the extension, so an
                # extension-less virtual filename fails to compile even with an explicit
                # content_type attribute.
                stem, _, extension = filename.rpartition(".")
                if not stem or not extension:
                    raise ValueError(
                        f'mujoco_assets key "{filename}" must be a filename with a '
                        "nonempty extension."
                    )

                if not isinstance(contents, bytes):
                    raise TypeError(
                        f'mujoco_assets["{filename}"] must be bytes, not '
                        f"{type(contents).__name__}."
                    )

        self._mujoco_model = _mujoco_model.MuJoCoModel(
            name=initial_airplane.name,
            mass=self._mass,
            omegas_BP1__E=initial_operating_point.omegas_BP1__E,
            T_pas_BP1_CgP1_to_E_CgP1=initial_operating_point.T_pas_BP1_CgP1_to_E_CgP1,
            vCg_E__E=-1
            * _transformations.apply_T_to_vectors(
                initial_operating_point.T_pas_GP1_CgP1_to_E_CgP1,
                initial_operating_point.vInf_GP1__E,
                is_position=False,
            ),
            I_BP1_CgP1=self._I_BP1_CgP1,
            delta_time=movement.delta_time,
            integrator=integrator,
            CgP1_E_Eo=initial_operating_point.CgP1_E_Eo,
            extra_xml=extra_xml,
            mujoco_assets=mujoco_assets,
        )

        # A file reference that mujoco_assets does not cover was resolved from the local
        # filesystem when the model compiled, which ties the simulation to a
        # machine-specific path and would make it unsaveable. Reject it now, before an
        # expensive run, rather than surprising the user at save time. This check has to
        # run after the MuJoCoModel is constructed because the references live in the
        # generated model XML.
        uncovered_file_references = self._mujoco_model.uncovered_file_references()
        if uncovered_file_references:
            raise ValueError(
                "The MuJoCo model XML references files that mujoco_assets does not "
                f"cover: {uncovered_file_references}. Supply each referenced file's "
                "contents through mujoco_assets instead of referencing it by path, "
                "which would tie the simulation to files on this machine and make it "
                "unsaveable."
            )

    # --- Immutable: read only properties ---
    @property
    def I_BP1_CgP1(self) -> np.ndarray:
        return self._I_BP1_CgP1

    @property
    def mass(self) -> float:
        return self._mass

    @property
    def k_max(self) -> int:
        return self._k_max

    @property
    def approximations(self) -> approximations_mod.Approximations:
        return self._approximations

    @property
    def run_checks(self) -> run_checks_mod.RunChecks:
        return self._run_checks

    @property
    def external_loads_fn(
        self,
    ) -> (
        Callable[
            [
                operating_point_mod.OperatingPoint,
                geometry.airplane.Airplane,
            ],
            tuple[np.ndarray, np.ndarray],
        ]
        | None
    ):
        return self._external_loads_fn

    @property
    def _free_flight_movement(
        self,
    ) -> free_flight_movement.FreeFlightAeroelasticMovement:
        """Type narrowed view of the inherited _movement attribute.

        The parent stores _movement as a CoreMovement (widened to let subclasses pass
        their own variants). __init__ accepts only a FreeFlightAeroelasticMovement, so
        the cast here is safe.

        :return: The _movement narrowed to FreeFlightAeroelasticMovement.
        """
        return cast(free_flight_movement.FreeFlightAeroelasticMovement, self._movement)

    @staticmethod
    def _validate_external_loads_return(result: object) -> None:
        """Validates the structure of a value returned by the external_loads_fn.

        The external_loads_fn must return a (force, moment) pair, where each is a (3,)
        array-like of finite numbers (the force in wind axes in Newtons, the moment in
        wind axes relative to the first Airplane's CG in Newton meters). This checks
        only the shape and finiteness of the return value, not the physical correctness
        of the forces and moments, which cannot be validated in general. It is called
        once, on the external_loads_fn's first invocation, because the return contract
        is static across time steps.

        :param result: The object returned by a call to the external_loads_fn.
        :return: None
        """
        if not isinstance(result, (tuple, list, np.ndarray)):
            raise TypeError(
                "external_loads_fn must return a (force, moment) pair as a tuple, "
                f"list, or ndarray, but got {type(result).__name__}."
            )
        if len(result) != 2:
            raise ValueError(
                "external_loads_fn must return a (force, moment) pair, but its return "
                f"value had {len(result)} items."
            )

        # Each component must be a (3,) vector of finite numbers. Defer the shape,
        # finiteness, and numeric-type checks to the package's standard validator.
        _parameter_validation.threeD_number_vectorLike_return_float(
            result[0], "external_loads_fn's returned force"
        )
        _parameter_validation.threeD_number_vectorLike_return_float(
            result[1], "external_loads_fn's returned moment"
        )

    def _assemble_interval_loads(
        self,
        operating_point: operating_point_mod.OperatingPoint,
        airplane: geometry.airplane.Airplane | None,
        step: int,
        loads: _loads_arrays.StepLoads | None = None,
        airplane_step: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Assembles the Earth-axes interval load to apply over the next time step.

        In the free flight phase, returns the total force and moment (in Earth axes,
        relative to the first Airplane's CG) to apply to the MuJoCo model: the
        aerodynamic loads plus any external loads, transformed from wind axes to Earth
        axes, with the weight added. In the prescribed phase, returns None so the loads
        are withheld and the body coasts at its initial trimmed condition (MuJoCo's
        internal gravity is off and weight is applied through the loads, so withholding
        them leaves zero net force and the body keeps its initial velocity and
        orientation), letting the wake develop at a steady operating condition before
        the rigid body dynamics are released. The external_loads_fn is still invoked
        once, on the first step, so its return structure is validated fail-fast rather
        than only when the free flight phase begins.

        :param operating_point: The OperatingPoint at which the loads are evaluated.
        :param airplane: The first Airplane, carrying the aerodynamic loads the solver
            calculated at this operating point, or None on the array path, which builds
            no Airplanes during the run.
        :param step: The current time step index (zero indexed).
        :param loads: The solver's StepLoads at this operating point, from which the
            array path reads the aerodynamic loads (the same values the Airplane
            carries), or None to read them from the Airplane. The default is None.
        :param airplane_step: On the array path (airplane is None), the time step whose
            geometry the Airplane passed to the external_loads_fn has, which is built
            from its step parameters only if there is an external_loads_fn. The default
            is None.
        :return: A tuple of two (3,) ndarrays of floats representing the total force and
            moment (in Earth axes, relative to the first Airplane's CG) to apply, in
            Newtons and Newton meters, or None to withhold the loads in the prescribed
            phase.
        """
        in_free_phase = step >= self._free_flight_movement.prescribed_num_steps

        # Changed for the arrays rewrite (step 7): the array path passes no Airplane, so
        # the external_loads_fn gets one built from the step parameters, with the loads
        # written onto it, as the object path's Airplane carries them. It is built only
        # if there is an external_loads_fn.
        if airplane is None and self._external_loads_fn is not None:
            assert airplane_step is not None
            airplane = self._build_loaded_airplane(airplane_step, loads)

        if not in_free_phase:
            # In the prescribed phase the loads are withheld, but the external_loads_fn
            # is still invoked once, on the first step, so its return structure is
            # validated fail-fast rather than only when the free flight phase begins.
            if (
                step == 0
                and self._external_loads_fn is not None
                and not self._external_loads_validated
            ):
                # On the array path, the Airplane was built above.
                assert airplane is not None
                self._validate_external_loads_return(
                    self._external_loads_fn(operating_point, airplane)
                )
                self._external_loads_validated = True
            return None

        # Changed for the arrays rewrite: the array path reads the aerodynamic loads
        # from the solver's StepLoads, which hold the same values it writes onto the
        # Airplane.
        if loads is not None:
            aeroForces_W = loads.stackAirplaneForces_W[0]
            aeroMoments_W_CgP1 = loads.stackAirplaneMoments_W_CgP1[0]
        else:
            assert airplane is not None
            _aeroForces_W = airplane.forces_W
            assert _aeroForces_W is not None
            _aeroMoments_W_CgP1 = airplane.moments_W_CgP1
            assert _aeroMoments_W_CgP1 is not None
            aeroForces_W = _aeroForces_W
            aeroMoments_W_CgP1 = _aeroMoments_W_CgP1

        # Start from the aerodynamic loads and add any external loads from the
        # external_loads_fn.
        if self._external_loads_fn is not None:
            # On the array path, the Airplane was built above.
            assert airplane is not None
            external_result = self._external_loads_fn(operating_point, airplane)
            # Validate the return structure once, on the first invocation.
            if not self._external_loads_validated:
                self._validate_external_loads_return(external_result)
                self._external_loads_validated = True
            externalForces_W, externalMoments_W_CgP1 = external_result
            totalForces_W = aeroForces_W + externalForces_W
            totalMoments_W_CgP1 = aeroMoments_W_CgP1 + externalMoments_W_CgP1
        else:
            totalForces_W = aeroForces_W
            totalMoments_W_CgP1 = aeroMoments_W_CgP1

        # Transform loads from wind axes to Earth axes.
        T_pas_W_CgP1_to_E_CgP1 = operating_point.T_pas_W_CgP1_to_E_CgP1
        totalForces_E = _transformations.apply_T_to_vectors(
            T_pas_W_CgP1_to_E_CgP1, totalForces_W, is_position=False
        )
        totalMoments_E_CgP1 = _transformations.apply_T_to_vectors(
            T_pas_W_CgP1_to_E_CgP1, totalMoments_W_CgP1, is_position=False
        )

        # Add the weight force in Earth axes. The gravitational force is mass * g_E,
        # which is zero when g_E is zero (no gravitational field).
        totalForces_E = totalForces_E + self._mass * operating_point.g_E

        return totalForces_E, totalMoments_E_CgP1

    def _advance_body(
        self, interval_loads_E: tuple[np.ndarray, np.ndarray] | None
    ) -> _mujoco_model.MuJoCoState:
        """Applies the interval load (if any) and steps the dynamics, returning the new
        state.

        Applies the given Earth-axes force and moment to the MuJoCo model, steps the
        rigid body dynamics forward by one time step, and returns the new state. When
        the load is None (the prescribed phase) no load is applied and the body coasts.
        The MuJoCo model is stepped from its current state; restoring it to a frozen
        snapshot, when re-stepping within a strongly coupled sub-iteration, is the
        caller's responsibility.

        :param interval_loads_E: A tuple of two (3,) ndarrays of floats representing the
            force and moment (in Earth axes, relative to the first Airplane's CG) to
            apply over the interval, in Newtons and Newton meters, or None to apply no
            load.
        :return: The MuJoCo model's state after the step, as returned by
            MuJoCoModel.get_state.
        """
        if interval_loads_E is not None:
            forces_E, moments_E_CgP1 = interval_loads_E
            self._mujoco_model.apply_loads(forces_E, moments_E_CgP1)
        self._mujoco_model.step()

        return self._mujoco_model.get_state()

    # --- The body hooks the strongly coupled sub-iteration calls ---
    # They exist so a subclass with another body model (the multibody robot model,
    # FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem) reuses the sub-iteration
    # unchanged. Here each is the call the sub-iteration made directly before they
    # existed, so this class's results are unchanged.
    def _save_body(self) -> object:
        """Returns the body model's state, for _restore_body.

        :return: The MuJoCoModel's saved state.
        """
        return self._mujoco_model.save_state()

    def _restore_body(self, snapshot: object) -> None:
        """Puts back a state _save_body returned.

        :param snapshot: The state _save_body returned.
        :return: None
        """
        self._mujoco_model.restore_state(cast(np.ndarray, snapshot))

    def _body_state(self) -> _mujoco_model.MuJoCoState:
        """Returns the body's current state, as MuJoCoModel.get_state gives it.

        :return: The state.
        """
        return self._mujoco_model.get_state()

    def _advance_body_under_loads(
        self,
        operating_point: operating_point_mod.OperatingPoint,
        airplane: geometry.airplane.Airplane | None,
        step: int,
        loads: _loads_arrays.StepLoads | None = None,
        airplane_step: int | None = None,
    ) -> _mujoco_model.MuJoCoState:
        """Advances the body over one time step under the loads at an operating point,
        and returns its new state.

        :param operating_point: See _assemble_interval_loads.
        :param airplane: See _assemble_interval_loads.
        :param step: See _assemble_interval_loads.
        :param loads: See _assemble_interval_loads. The default is None.
        :param airplane_step: The time step whose geometry the loads were found on (the
            current one for the sub-iteration's seed and the prescribed phase, the next
            one for its trials). See _assemble_interval_loads. The default is None.
        :return: The body's state after the step, as MuJoCoModel.get_state gives it.
        """
        return self._advance_body(
            self._assemble_interval_loads(
                operating_point,
                airplane,
                step,
                loads=loads,
                airplane_step=airplane_step,
            )
        )

    def _operating_point_from_state(
        self,
        state: _mujoco_model.MuJoCoState,
        reference_operating_point: operating_point_mod.OperatingPoint,
    ) -> operating_point_mod.OperatingPoint:
        """Builds the next OperatingPoint from a MuJoCo state.

        Derives the speed, angle of attack, sideslip angle, and Earth-to-body Euler
        angles from the rigid body state, and carries the environmental quantities
        (fluid density, surface geometry, external force, kinematic viscosity, and
        gravity) across from the reference OperatingPoint unchanged.

        :param state: A MuJoCo state, as returned by MuJoCoModel.get_state.
        :param reference_operating_point: The current OperatingPoint, whose
            environmental quantities are carried across to the new OperatingPoint.
        :return: The OperatingPoint describing the new rigid body state.
        """
        angles_E_to_BP1_izyx = _transformations.R_to_angles_izyx(
            state["R_pas_E_to_BP1"]
        )

        return self._build_next_operating_point(
            position_E_Eo=state["position_E_Eo"],
            angles_E_to_BP1_izyx=angles_E_to_BP1_izyx,
            velocity_E__E=state["velocity_E__E"],
            omegas_BP1__E=state["omegas_BP1__E"],
            reference_operating_point=reference_operating_point,
        )

    def _operating_point_from_vector(
        self,
        x: np.ndarray,
        reference_operating_point: operating_point_mod.OperatingPoint,
        R_reference_pas_E_to_BP1: np.ndarray,
    ) -> operating_point_mod.OperatingPoint:
        """Builds the next OperatingPoint from a rigid body state 12-vector.

        The 12-vector is a relaxed trial state of the sub-iteration, expressed in Earth
        axes with angular quantities in radians (see _state_to_vector). Unlike a MuJoCo
        state, a relaxed trial state need not correspond to any state MuJoCo produced,
        so the OperatingPoint is built from the 12-vector directly. The attitude is
        turned back from its rotation vector into a rotation matrix and then into the
        Euler angles the OperatingPoint expects (which reproduce the matrix at any
        attitude, the pitch pole included), and the angular rate is rotated from Earth
        axes back into the first Airplane's body axes and converted to degrees per
        second.

        :param x: A (12,) ndarray of floats representing the rigid body state 12-vector,
            as produced by _state_to_vector.
        :param reference_operating_point: The current OperatingPoint, whose
            environmental quantities are carried across to the new OperatingPoint.
        :param R_reference_pas_E_to_BP1: A (3,3) ndarray of floats representing the
            reference attitude the 12-vector's attitude block is measured from (see
            _state_to_vector).
        :return: The OperatingPoint describing the trial rigid body state.
        """
        position_E_Eo = x[0:3]
        velocity_E__E = x[6:9]
        omegasRad_E__E = x[9:12]

        # Changed for attitudes past a pitch of 90 degrees: the attitude block was the
        # intrinsic zyx Euler angles in radians, converted to degrees here. It is now a
        # rotation vector from the reference attitude (see _attitude_increment). The old
        # lines were:
        # anglesRad_E_to_BP1_izyx = x[3:6]
        # angles_E_to_BP1_izyx = np.rad2deg(anglesRad_E_to_BP1_izyx)
        R_pas_E_to_BP1 = _attitude_from_increment(x[3:6], R_reference_pas_E_to_BP1)
        angles_E_to_BP1_izyx = _transformations.R_to_angles_izyx(R_pas_E_to_BP1)

        # Rotate the angular rate from Earth axes back into the first Airplane's body
        # axes (v_BP1 = R_pas_E_to_BP1 @ v_E) and convert to degrees per second for the
        # OperatingPoint.
        omegas_BP1__E = np.rad2deg(R_pas_E_to_BP1 @ omegasRad_E__E)

        return self._build_next_operating_point(
            position_E_Eo=position_E_Eo,
            angles_E_to_BP1_izyx=angles_E_to_BP1_izyx,
            velocity_E__E=velocity_E__E,
            omegas_BP1__E=omegas_BP1__E,
            reference_operating_point=reference_operating_point,
        )

    @staticmethod
    def _build_next_operating_point(
        position_E_Eo: np.ndarray,
        angles_E_to_BP1_izyx: np.ndarray,
        velocity_E__E: np.ndarray,
        omegas_BP1__E: np.ndarray,
        reference_operating_point: operating_point_mod.OperatingPoint,
    ) -> operating_point_mod.OperatingPoint:
        """Builds the next OperatingPoint from already-extracted rigid body components.

        Derives the speed, angle of attack, and sideslip angle from the velocity and
        attitude, and carries the environmental quantities (fluid density, surface
        geometry, external force, kinematic viscosity, and gravity) across from the
        reference OperatingPoint unchanged. The attitude and angular rate are supplied
        in the form the OperatingPoint expects: the intrinsic zyx Euler angles from
        Earth axes to the first Airplane's body axes in degrees, and the body angular
        rate in the first Airplane's body axes in degrees per second.

        :param position_E_Eo: A (3,) ndarray of floats representing the first Airplane's
            CG position (in Earth axes, relative to the Earth origin) in meters.
        :param angles_E_to_BP1_izyx: A (3,) ndarray of floats representing the intrinsic
            zyx Euler angles from Earth axes to the first Airplane's body axes, in
            degrees.
        :param velocity_E__E: A (3,) ndarray of floats representing the first Airplane's
            CG velocity (in Earth axes, observed from the Earth frame) in meters per
            second.
        :param omegas_BP1__E: A (3,) ndarray of floats representing the body angular
            rate (in the first Airplane's body axes, observed from the Earth frame) in
            degrees per second.
        :param reference_operating_point: The current OperatingPoint, whose
            environmental quantities are carried across to the new OperatingPoint.
        :return: The OperatingPoint describing the new rigid body state.
        """
        vCg__E = float(np.linalg.norm(velocity_E__E))
        T_pas_E_CgP1_to_BP1_CgP1 = _transformations.generate_rot_T(
            angles=angles_E_to_BP1_izyx,
            passive=True,
            intrinsic=True,
            order="zyx",
        )
        vInf_E__E = -velocity_E__E
        vInf_BP1__E = _transformations.apply_T_to_vectors(
            T_pas_E_CgP1_to_BP1_CgP1, vInf_E__E, is_position=False
        )
        alpha, beta = _transformations.alpha_and_beta_from_vInf_BP1(vInf_BP1__E, vCg__E)

        return operating_point_mod.OperatingPoint(
            rho=reference_operating_point.rho,
            vCg__E=vCg__E,
            alpha=alpha,
            beta=beta,
            angles_E_to_BP1_izyx=angles_E_to_BP1_izyx,
            CgP1_E_Eo=position_E_Eo,
            surfaceNormal_E=reference_operating_point.surfaceNormal_E,
            surfacePoint_E_Eo=reference_operating_point.surfacePoint_E_Eo,
            externalFX_W=reference_operating_point.externalFX_W,
            nu=reference_operating_point.nu,
            g_E=reference_operating_point.g_E,
            omegas_BP1__E=omegas_BP1__E,
        )

    @staticmethod
    def _state_to_vector(
        state: _mujoco_model.MuJoCoState, R_reference_pas_E_to_BP1: np.ndarray
    ) -> np.ndarray:
        """Converts a MuJoCo state to the rigid body state 12-vector.

        The 12-vector concatenates the four blocks of the rigid body state, all
        expressed in Earth axes with angular quantities in radians, so the sub-
        iteration's residuals and updates are plain vector arithmetic: the CG position
        (relative to the Earth origin, in meters), the attitude's turn from the
        reference attitude as a rotation vector (in radians, see _attitude_increment),
        the CG velocity (observed from the Earth frame, in meters per second), and the
        body angular rate (observed from the Earth frame, in radians per second). The
        sub-iteration's reference attitude is its time step's snapshot, so the attitude
        block stays small and is well defined at any attitude, a pitch past 90 degrees
        included. The MuJoCo state carries the angular rate in the first Airplane's body
        axes in degrees per second, so this method rotates it into Earth axes and
        converts it to radians per second.

        :param state: A MuJoCo state, as returned by MuJoCoModel.get_state.
        :param R_reference_pas_E_to_BP1: A (3,3) ndarray of floats representing the
            reference attitude, the passive rotation matrix from Earth axes to the first
            Airplane's body axes.
        :return: A (12,) ndarray of floats representing the rigid body state 12-vector.
        """
        R_pas_E_to_BP1 = state["R_pas_E_to_BP1"]

        position_E_Eo = state["position_E_Eo"]
        # Changed for attitudes past a pitch of 90 degrees: the attitude block was the
        # intrinsic zyx Euler angles, which are singular at the pitch pole and jump
        # branches past it (see _attitude_increment). The old lines were:
        # anglesRad_E_to_BP1_izyx = np.deg2rad(
        #     _transformations.R_to_angles_izyx(R_pas_E_to_BP1)
        # )
        attitudeIncrement = _attitude_increment(
            R_pas_E_to_BP1, R_reference_pas_E_to_BP1
        )
        velocity_E__E = state["velocity_E__E"]
        # Rotate the angular rate from the first Airplane's body axes into Earth axes
        # (v_E = R_pas_E_to_BP1.T @ v_BP1, a proper rotation that preserves the
        # axial-vector sign) and convert to radians per second.
        omegasRad_E__E = R_pas_E_to_BP1.T @ np.deg2rad(state["omegas_BP1__E"])

        return np.concatenate(
            [position_E_Eo, attitudeIncrement, velocity_E__E, omegasRad_E__E]
        )

    def _step_airplane_movement(self) -> _core.CoreAirplaneMovement:
        return self._free_flight_movement.airplane_movements[0]

    def _build_relaxation_weights(self) -> np.ndarray:
        """Builds the diagonal of the sub-iteration weighting matrix D.

        D nondimensionalizes the rigid body state 12-vector so the convergence test and
        the Aitken inner products combine its four blocks (position, attitude, velocity,
        and angular rate) on a common scale despite their differing units and their
        differing powers of the time step under a load perturbation. It is diagonal and
        block constant, ordered like the state as (position, attitude, velocity, angular
        rate):

            D = diag( (1 / L_ref) I3, (1 / theta_ref) I3,
                      (delta_time / L_ref) I3, (delta_time / theta_ref) I3 )

        The reference length L_ref is the first Airplane's reference chord. The reference
        angle theta_ref is mass * L_ref**2 / I_bar, with I_bar the mean of the body
        inertia's principal moments (one third of its trace), a rotation invariant chosen
        so D stays constant as the body reorients. The delta_time factors on the velocity
        and angular-rate blocks convert a rate into the increment it produces over one
        step, lifting those blocks to match the configuration blocks. All inputs are
        fixed for a run, so D is constant.

        :return: A (12,) ndarray of floats representing the diagonal of the weighting
            matrix D.
        """
        # Changed for the arrays rewrite: the reference chord is read from the base
        # Airplane, since the movement no longer builds every time step's Airplane up
        # front. Every time step's Airplane inherits the base Airplane's reference
        # dimensions, so the value is the same. The old line was:
        # airplane = self._free_flight_movement.airplanes[0][0]
        airplane = self._free_flight_movement.airplane_movements[0].base_airplane
        L_ref = airplane.c_ref
        assert L_ref is not None

        mean_inertia = float(np.trace(self._I_BP1_CgP1)) / 3.0
        theta_ref = self._mass * L_ref**2 / mean_inertia

        delta_time = self.delta_time

        return np.concatenate(
            [
                np.full(3, 1.0 / L_ref),
                np.full(3, 1.0 / theta_ref),
                np.full(3, delta_time / L_ref),
                np.full(3, delta_time / theta_ref),
            ]
        )

    def _commit_next_problem(
        self,
        next_operating_point: operating_point_mod.OperatingPoint,
        next_airplane: geometry.airplane.Airplane | None,
        step: int,
    ) -> None:
        """Commits the next time step's OperatingPoint and SteadyProblem.

        Appends the new OperatingPoint to the operating point movement's history and
        appends the next SteadyProblem (the prescribed Airplane geometry for the next
        step paired with the new OperatingPoint) to the problem's steady problems. These
        are the once-per-time-step side effects of advancing to the next step.

        :param next_operating_point: The OperatingPoint for the next time step.
        :param next_airplane: next airplane from the aeroelastic model, or None on the
            array path, which appends an _ArrayStep instead, built into the
            SteadyProblem when it is first read.
        :param step: The current time step index (zero indexed).
        :return: None
        """
        self._free_flight_movement.operating_point_movement.operating_points.append(
            next_operating_point
        )

        # Changed for the arrays rewrite (step 7): the array path builds no Airplane.
        if next_airplane is None:
            self._append_array_step(next_operating_point)
            return

        next_steady_problem = SteadyProblem(
            airplanes=[next_airplane],
            operating_point=next_operating_point,
        )
        self._steady_problems.append(next_steady_problem)

    def _advance_strongly_coupled(
        self,
        solver: FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver,
        current_airplane: geometry.airplane.Airplane | None,
        next_airplane: geometry.airplane.Airplane | None,
        current_operating_point: operating_point_mod.OperatingPoint,
        step: int,
    ) -> None:
        """Advances the body to the next step by the strongly coupled sub-iteration.

        Within one free flight time step, drives the aerodynamic loads and the rigid
        body state to mutual consistency by an Aitken-relaxed fixed-point iteration on
        the rigid body state 12-vector. The snapshot MuJoCo state and the solver's
        frozen step data are saved once. Each iteration evaluates the aerodynamic loads
        at the current trial state, integrates the body from the snapshot under those
        loads, and relaxes the trial state toward the dynamics-propagated state until
        the weighted residual passes the convergence test or the iteration cap is
        reached. The accepted state is the final dynamics-propagated state (a genuine
        MuJoCo trajectory output), and its OperatingPoint is committed as the next
        step's. The solver's current-step state is then restored for the inherited run
        loop's official wake build.

        :param solver: The FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver
            providing the aerodynamic evaluation at each trial state.
        :param current_airplane: The first Airplane at the current step, carrying the
            current step's solved aerodynamic loads, used to seed the iteration.
        :param next_airplane: The next airplane from the aeroelastic model
        :param current_operating_point: The current step's OperatingPoint, the reference
            for the environmental quantities carried into each trial OperatingPoint.
        :param step: The current time step index (zero indexed).
        :return: None
        """
        # Freeze: while the model is still at it, snapshot the MuJoCo state and the
        # current step's state 12-vector, the solver's frozen step data, and the
        # weighting. Build the transient next-step SteadyProblem over a scratch copy of
        # the prescribed next-step Airplane, so the trials evaluate aerodynamics on the
        # copy and the canonical Airplane's set-once Panel coordinates are reserved for
        # the official SteadyProblem committed once the solve accepts. Its
        # OperatingPoint is a placeholder. The trial OperatingPoint is supplied to each
        # trial.
        snapshot = self._save_body()
        # The snapshot's attitude, which the 12-vectors' attitude blocks are measured
        # from (see _state_to_vector).
        snapshot_state = self._body_state()
        R_snapshot_pas_E_to_BP1 = np.array(
            snapshot_state["R_pas_E_to_BP1"], dtype=float
        )
        snapshot_x = self._state_to_vector(snapshot_state, R_snapshot_pas_E_to_BP1)
        # Changed for the arrays rewrite (step 7): the array path's trials mesh the next
        # time step's recorded step parameters, so it builds no transient SteadyProblem
        # and copies no Airplane (and next_airplane is None).
        transient_next_steady_problem: SteadyProblem | None = None
        if next_airplane is not None:
            transient_next_steady_problem = SteadyProblem(
                airplanes=[copy.deepcopy(next_airplane)],
                operating_point=current_operating_point,
            )
        solver.freeze_substep(transient_next_steady_problem)
        weights = self._build_relaxation_weights()

        # Seed the iteration with the loose step, S(x_n, l_n), evaluated from the
        # snapshot.
        trial_x = self._state_to_vector(
            _advance_or_stop(
                lambda: self._advance_body_under_loads(
                    current_operating_point,
                    current_airplane,
                    step,
                    loads=solver._current_step_loads if solver.use_arrays else None,
                    airplane_step=step,
                ),
                solver,
                step,
                0,
                current_operating_point,
            ),
            R_snapshot_pas_E_to_BP1,
        )

        # Changed for speed (opt in): the first update's relaxation factor used to
        # always be _SUBITERATION_INITIAL_RELAXATION_FACTOR (the commented out line
        # below). It still is, unless the Approximations has adaptive_relaxation and a
        # factor was carried from the previous free flight time step (see
        # _first_relaxation_factor). The same factor is the Aitken fallback below, as in
        # the measured prototype. last_aitken_factor records the last Aitken factor this
        # time step computes, for _relaxation_factor_to_carry after the loop.
        # relaxation_factor = _SUBITERATION_INITIAL_RELAXATION_FACTOR
        first_relaxation_factor = _first_relaxation_factor(
            self._approximations, self._carried_relaxation_factor
        )
        relaxation_factor = first_relaxation_factor
        last_aitken_factor: float | None = None
        previous_residual: np.ndarray | None = None
        residual_norm = 0.0
        converged = False

        for iteration in range(self.k_max + 1):
            # Aerodynamic loads at the trial state: build the trial OperatingPoint,
            # evaluate the aerodynamics at it, and assemble the Earth-axes interval
            # load.
            trial_operating_point = self._operating_point_from_vector(
                trial_x, current_operating_point, R_snapshot_pas_E_to_BP1
            )
            trial_airplane = solver.evaluate_trial_aero_loads(
                trial_operating_point, step
            )
            # Integrate the body from the snapshot under the trial load.
            self._restore_body(snapshot)
            propagated_x = self._state_to_vector(
                _advance_or_stop(
                    lambda: self._advance_body_under_loads(
                        trial_operating_point,
                        trial_airplane,
                        step,
                        loads=solver._current_step_loads if solver.use_arrays else None,
                        airplane_step=step + 1,
                    ),
                    solver,
                    step,
                    iteration + 1,
                    trial_operating_point,
                ),
                R_snapshot_pas_E_to_BP1,
            )

            residual = propagated_x - trial_x
            increment = trial_x - snapshot_x
            residual_norm = _fixed_point_relaxation.weighted_norm(weights, residual)

            # The relaxation factor applied this iteration: the initial factor on the
            # first iteration, the Aitken factor thereafter.
            if iteration > 0:
                assert previous_residual is not None
                # Changed for speed (opt in): the fallback factor was
                # _SUBITERATION_INITIAL_RELAXATION_FACTOR. It is now this time step's
                # first factor, which is the same value unless adaptive_relaxation
                # carried one.
                relaxation_factor = _fixed_point_relaxation.aitken_relaxation_factor(
                    weights,
                    residual,
                    previous_residual,
                    relaxation_factor,
                    first_relaxation_factor,
                    _SUBITERATION_DIVERGENCE_TOLERANCE,
                )
                last_aitken_factor = relaxation_factor

            _logger.debug(
                _logging.indent()
                + "Free flight step %d, sub-iteration %d: weighted residual norm "
                "%#.3G, relaxation factor %#.3G",
                step,
                iteration,
                residual_norm,
                relaxation_factor,
            )

            # Changed for speed (opt in): the relative tolerance was always
            # _SUBITERATION_RELATIVE_TOLERANCE. It is now the Approximations'
            # coupling_relative_tolerance, which is the same 1e-6 by default.
            if _fixed_point_relaxation.is_converged(
                weights,
                residual,
                increment,
                self._approximations.coupling_relative_tolerance,
                _SUBITERATION_ABSOLUTE_TOLERANCE,
            ):
                converged = True
                break

            if iteration == self.k_max:
                break

            trial_x = trial_x + relaxation_factor * residual
            previous_residual = residual

        # With adaptive_relaxation, carry this time step's last Aitken factor to the
        # next free flight time step's first update if it is within the bounds, and
        # otherwise restart the next time step at
        # _SUBITERATION_INITIAL_RELAXATION_FACTOR (see _relaxation_factor_to_carry).
        # Without it, nothing is carried.
        self._carried_relaxation_factor = _relaxation_factor_to_carry(
            self._approximations, last_aitken_factor, self._carried_relaxation_factor
        )

        # Changed for speed (opt in): with reuse_final_trial, keep the final trial's
        # solution, which the solver still holds, so the next time step's official solve
        # can reuse it instead of solving again (see the solver's
        # _evaluate_step_aerodynamics). Only after a converged coupling: a capped
        # coupling's final trial can be far from the accepted state, so the next time
        # step is then solved as usual. This must come before restore_substep, which
        # puts the current time step's state back on the solver.
        if converged and self._approximations.reuse_final_trial:
            solver.keep_final_trial()

        if not converged:
            _logger.warning(
                _logging.indent()
                + "Free flight sub-iteration at step %d reached the %d-iteration "
                "cap without converging",
                step,
                self.k_max,
            )
            _logger.warning(
                _logging.indent()
                + "Accepting the capped iterate with weighted residual norm %#.3G",
                residual_norm,
            )

        # Accept: The final dynamics-propagated state, at which the model now sits, is
        # the next step's state. Commit its OperatingPoint, then restore the solver's
        # current-step state for the official wake build in the inherited run loop.
        accepted_operating_point = self._operating_point_from_state(
            self._body_state(), current_operating_point
        )
        self._commit_next_problem(accepted_operating_point, next_airplane, step)
        solver.restore_substep(step)

    def initialize_next_problem(
        self,
        solver: CoupledUnsteadyRingVortexLatticeMethodSolver,
        step: int,
    ) -> None:
        """Initializes the next time step's SteadyProblem from rigid body dynamics.

        On every step except the last one, advances the MuJoCo dynamics and creates the
        next SteadyProblem with the new OperatingPoint and the prescribed Airplane
        geometry for the next step. During the prescribed phase, the loads are withheld
        so the body coasts at its initial trimmed condition while the wake develops, and
        the body advances once. During the free flight phase (once the step index
        reaches the movement's prescribed_num_steps), the aerodynamic loads and the
        rigid body state are driven to mutual consistency by the strongly coupled sub-
        iteration before the next step is committed.

        :param solver: The solver driving this problem, which provides the aerodynamic
            data from the current time step.
        :param step: The current time step index (zero indexed).
        :return: None
        """
        # Changed for the arrays rewrite (step 7): the array path doesn't read the
        # solver's current Airplanes. The old code was:
        # current_airplane = solver.current_airplanes[0]
        current_airplane: geometry.airplane.Airplane | None = (
            None if solver.use_arrays else solver.current_airplanes[0]
        )
        # The solver invokes this on every step. Aeroelasticity only builds the next
        # step's deformed geometry, so there is nothing to do on the final step.
        if step >= self.num_steps - 1:
            return

        aeroelastic_solver = cast(
            "AeroelasticUnsteadyRingVortexLatticeMethodSolver", solver
        )

        next_step = len(self._steady_problems)

        # _calculate_wing_deformation returns a per-wing list: Each element is either
        # the deformation ndarray for an aeroelastic Wing or None for a standard Wing.
        deformationAnglesRad_Wcsp_to_Wcs_ixyz = self._calculate_wing_deformation(
            aeroelastic_solver, next_step
        )
        # The structural model works in radians. The geometry API expects degrees.
        deformationAngles_Wcsp_to_Wcs_ixyz = [
            np.rad2deg(arr) if arr is not None else None
            for arr in deformationAnglesRad_Wcsp_to_Wcs_ixyz
        ]

        # Generate the deformed Airplane at this step which is our next airplane.
        # Changed for the arrays rewrite: it is built from its step parameters, which
        # are recorded for the array path, through the same two halves
        # generate_airplane_at_time_step calls, so it is identical. The old code was:
        # octowrap: off
        # next_airplane = self._aeroelastic_movement.generate_airplane_at_time_step(
        #     airplane_movement_index=0,
        #     step=next_step,
        #     deformationAngles_Wcsp_to_Wcs_ixyz=deformationAngles_Wcsp_to_Wcs_ixyz,
        # )
        # octowrap: on
        # Changed for the arrays rewrite (step 7): the array path records the step
        # parameters without building the Airplane (next_airplane is None).
        next_airplane = self._build_recorded_airplane(
            next_step,
            deformationAngles_Wcsp_to_Wcs_ixyz,
            build=not solver.use_arrays,
        )

        current_operating_point = solver.current_operating_point

        if step < self.num_steps - 1:
            if step >= self._free_flight_movement.prescribed_num_steps:
                # Free flight phase: drive the loads and the body state to mutual
                # consistency before committing the next step.
                self._advance_strongly_coupled(
                    cast(
                        "FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver",
                        solver,
                    ),
                    current_airplane,
                    next_airplane,
                    current_operating_point,
                    step,
                )
            else:
                # Prescribed phase: The loads are withheld, so the body coasts at its
                # trimmed condition while the wake develops. Advance once and commit the
                # next step's SteadyProblem from the new state.
                new_state = self._advance_body_under_loads(
                    current_operating_point,
                    current_airplane,
                    step,
                    loads=solver._current_step_loads if solver.use_arrays else None,
                    airplane_step=step,
                )
                next_operating_point = self._operating_point_from_state(
                    new_state, current_operating_point
                )
                self._commit_next_problem(next_operating_point, next_airplane, step)


def _get_mujoco_model(
    problem: FreeFlightUnsteadyProblem,
) -> _mujoco_model.MuJoCoModel:
    """Returns a FreeFlightUnsteadyProblem's MuJoCoModel.

    Defined here so the read of the FreeFlightUnsteadyProblem's private slot stays
    inside the module that owns it. Registering it with _private_access at import time
    lets the rendering layer reach the MuJoCoModel without any cross-module private
    access.

    :param problem: The FreeFlightUnsteadyProblem whose MuJoCoModel will be returned.
    :return: The FreeFlightUnsteadyProblem's MuJoCoModel.
    """
    return problem._mujoco_model


# Register the getter at import time so the rendering layer can look up a
# FreeFlightUnsteadyProblem's MuJoCoModel through _private_access.
_private_access.register_mujoco_model_getter(_get_mujoco_model)
