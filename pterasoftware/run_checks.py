"""Contains the RunChecks class, which sets when a free flight run warns that it is
outside the UVLM's normal operating range and when it stops because its solve has broken
down, and the errors and warning those checks raise.

**Contains the following classes:**

RunChecks: A class used to contain the thresholds of a free flight run's operating range
checks.

RunStoppedError: The base class of the errors that stop a free flight run.

BoundSystemBreakdownError: Raised when a free flight run's bound ring vortex system
breaks down.

AngleOfAttackLimitError: Raised when a free flight run's angle of attack passes its stop
limit.

CouplingDivergedError: Raised when a free flight time step's coupling diverges.

OperatingRangeWarning: The warning a free flight run gives when it leaves the UVLM's
normal operating range.

**Contains the following functions:**

None
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable

import numpy as np

from . import _logging, _parameter_validation

_logger = _logging.get_logger("run_checks")

# The defaults, measured on the FAAV's free flights on its robot model. In healthy time
# steps the bound system's condition number was about 1e2 to 5e3 and the largest bound
# ring vortex strength changed by less than 2 times from one time step to the next. In
# two breakdowns, while the vehicle tumbled at angles of attack of 72 to 85 deg, the
# largest strength jumped 37 and 51 times within one time step, at condition numbers of
# 3e4 to 1.7e7.
_DEFAULT_WARN_ANGLE_OF_ATTACK_DEG = 25.0
_DEFAULT_WARN_CONDITION_NUMBER = 1e4
_DEFAULT_WARN_STRENGTH_GROWTH = 3.0
_DEFAULT_STOP_CONDITION_NUMBER = 1e6
_DEFAULT_STOP_STRENGTH_GROWTH = 10.0


class RunStoppedError(RuntimeError):
    """The base class of the errors that stop a free flight run.

    A run stopped by one keeps what it finished: the OperatingPoints and histories of
    the time steps before the one it stopped at, and on the array path their loads,
    which are written onto their objects before the error is raised.
    """


class BoundSystemBreakdownError(RunStoppedError):
    """Raised when a free flight run's bound ring vortex system breaks down: its
    condition number passes RunChecks' stop_condition_number, its largest strength grows
    past stop_strength_growth times the largest of every earlier time step, or its
    strengths aren't finite.

    It exists so such a run stops at the time step where it breaks down, with a message
    naming that step and the flight state, rather than carrying meaningless loads into
    the dynamics until something else fails far from the cause. It has happened when a
    vehicle tumbled to angles of attack past about 70 deg, where the flow is separated
    and an attached flow UVLM doesn't apply, and with very narrow panels, whose systems
    are poorly conditioned.
    """


class AngleOfAttackLimitError(RunStoppedError):
    """Raised when a free flight run's angle of attack passes RunChecks'
    stop_angle_of_attack_deg, which is off by default.

    It exists for runs that should end where the UVLM stops being valid (the flow on the
    wings separates at high angles of attack, which an attached flow UVLM doesn't
    model), rather than continuing with loads that aren't physical.
    """


class CouplingDivergedError(RunStoppedError):
    """Raised when a free flight time step's strongly coupled sub-iteration diverges: a
    trial's body dynamics fail or give a state that isn't finite.

    It exists because a coupling's trials can pass through wild states in a healthy run
    (an overshooting relaxation, which the next trials correct), so a trial's loads
    alone don't show a breakdown, but a trial whose dynamics fail does: on the FAAV, a
    breakdown's loads sent the next trial to a freestream of 130 m/s and the robot's
    motor velocity to NaN. Its message names the time step, the sub-iteration, the
    trial's flight state, and the time step's largest bound system condition number so
    far, and the original error is its cause.
    """


class OperatingRangeWarning(UserWarning):
    """The warning a free flight run gives the first time it leaves the UVLM's normal
    operating range (see RunChecks), and in its end of run summary.

    It is its own class so a script can filter, catch, or raise it.
    """


class RunChecks:
    """A class used to contain the thresholds of a free flight run's operating range
    checks.

    Each time step, the solver checks three quantities: the first Airplane's angle of
    attack, the bound ring vortex system's condition number (in the 1-norm, estimated
    from its LU factors, the largest over the time step's solves, its coupling trials
    included), and the strength growth (the time step's accepted solve's largest bound
    ring vortex strength over the largest of every earlier time step). Each has a
    warning threshold and a stop threshold, and None turns either off.

    The strength growth is checked from the first free flight time step: the held
    phase's strengths set its scale (at the first time steps a wing starting level at no
    angle of attack has tiny strengths, which grew 44 times by the next time step on the
    FAAV), and the breakdowns it is for happen in free flight. It is checked on the
    accepted solves only, because a coupling's trials can pass through wild states in a
    healthy run: in a test of a rigid wing at 10 m/s, an overshooting trial's body rates
    gave strengths 77 times the accepted ones from a well conditioned system (condition
    number 52), and the next trials converged. The condition number depends only on the
    geometry, so it is checked on every solve. A coupling whose trial dynamics fail
    stops the run with a CouplingDivergedError, whatever the thresholds.

    Warning: the first time step past a warning threshold gives an OperatingRangeWarning
    naming the time step and the value, and the end of the run gives one summary of how
    many time steps were past each threshold and the worst value. The run continues. The
    defaults are 25 deg (the flow on the wings is likely to be separating, which an
    attached flow UVLM doesn't model), 1e4, and 3 times.

    Stop: a solve or time step past a stop threshold stops the run with a
    BoundSystemBreakdownError (the condition number or the strength growth) or an
    AngleOfAttackLimitError. The defaults are 1e6, 10 times, and None (the angle of
    attack doesn't stop a run).

    Every time step's values are kept on the problem as histories
    (run_check_angles_of_attack_deg, run_check_largest_strengths,
    run_check_strength_growths, and run_check_condition_numbers), None where a value
    wasn't measured (the held phase has no strength growth), which np.array(history,
    dtype=float) turns into NaN.

    **Measured on the FAAV's free flights on its robot model:** in healthy time steps
    the condition number was about 1e2 to 5e3 and the largest strength changed by less
    than 2 times from one time step to the next. In two breakdowns, while the vehicle
    tumbled at angles of attack of 72 to 85 deg, the largest strength jumped 37 and 51
    times within one time step, at condition numbers of 3e4 to 1.7e7, and the loads that
    gave sent the coupling's next trial to a freestream of 130 m/s.

    Only the free flight problems have RunChecks, since only their solvers factor the
    bound system (the other unsteady solvers use np.linalg.solve).
    """

    __slots__ = (
        "_warn_angle_of_attack_deg",
        "_warn_condition_number",
        "_warn_strength_growth",
        "_stop_angle_of_attack_deg",
        "_stop_condition_number",
        "_stop_strength_growth",
    )

    def __init__(
        self,
        warn_angle_of_attack_deg: (
            float | int | None
        ) = _DEFAULT_WARN_ANGLE_OF_ATTACK_DEG,
        warn_condition_number: float | int | None = _DEFAULT_WARN_CONDITION_NUMBER,
        warn_strength_growth: float | int | None = _DEFAULT_WARN_STRENGTH_GROWTH,
        stop_angle_of_attack_deg: float | int | None = None,
        stop_condition_number: float | int | None = _DEFAULT_STOP_CONDITION_NUMBER,
        stop_strength_growth: float | int | None = _DEFAULT_STOP_STRENGTH_GROWTH,
    ) -> None:
        """The initialization method.

        :param warn_angle_of_attack_deg: The absolute angle of attack past which a time
            step warns, or None for no warning. It must be a number in the range (0.0,
            180.0] and will be converted internally to a float. Its units are in
            degrees. The default is 25.0.
        :param warn_condition_number: The bound system's condition number past which a
            time step warns, or None for no warning. It must be a number greater than
            1.0 and will be converted internally to a float. It is dimensionless. The
            default is 1e4.
        :param warn_strength_growth: The strength growth past which a time step warns,
            or None for no warning. It must be a number greater than 1.0 and will be
            converted internally to a float. It is dimensionless. The default is 3.0.
        :param stop_angle_of_attack_deg: The absolute angle of attack past which the run
            stops, or None for no stop. As warn_angle_of_attack_deg, and at least it
            when both are given. The default is None.
        :param stop_condition_number: The bound system's condition number past which the
            run stops, or None for no stop. As warn_condition_number, and at least it
            when both are given. The default is 1e6.
        :param stop_strength_growth: The strength growth past which the run stops, or
            None for no stop. As warn_strength_growth, and at least it when both are
            given. The default is 10.0.
        :return: None
        """
        self._warn_angle_of_attack_deg = _angle_or_none(
            warn_angle_of_attack_deg, "warn_angle_of_attack_deg"
        )
        self._warn_condition_number = _ratio_or_none(
            warn_condition_number, "warn_condition_number"
        )
        self._warn_strength_growth = _ratio_or_none(
            warn_strength_growth, "warn_strength_growth"
        )
        self._stop_angle_of_attack_deg = _angle_or_none(
            stop_angle_of_attack_deg, "stop_angle_of_attack_deg"
        )
        self._stop_condition_number = _ratio_or_none(
            stop_condition_number, "stop_condition_number"
        )
        self._stop_strength_growth = _ratio_or_none(
            stop_strength_growth, "stop_strength_growth"
        )
        # A stop threshold below its warning threshold would stop a run without warning
        # first, which is almost certainly a mistake.
        for warn, stop, name in (
            (self._warn_angle_of_attack_deg, self._stop_angle_of_attack_deg, "angle"),
            (self._warn_condition_number, self._stop_condition_number, "condition"),
            (self._warn_strength_growth, self._stop_strength_growth, "growth"),
        ):
            if warn is not None and stop is not None and stop < warn:
                raise ValueError(
                    f"The {name} check's stop threshold ({stop:g}) must be at least its "
                    f"warning threshold ({warn:g})."
                )

    # --- Immutable: read only properties ---
    @property
    def warn_angle_of_attack_deg(self) -> float | None:
        return self._warn_angle_of_attack_deg

    @property
    def warn_condition_number(self) -> float | None:
        return self._warn_condition_number

    @property
    def warn_strength_growth(self) -> float | None:
        return self._warn_strength_growth

    @property
    def stop_angle_of_attack_deg(self) -> float | None:
        return self._stop_angle_of_attack_deg

    @property
    def stop_condition_number(self) -> float | None:
        return self._stop_condition_number

    @property
    def stop_strength_growth(self) -> float | None:
        return self._stop_strength_growth


def _angle_or_none(value: object, name: str) -> float | None:
    """Returns a RunChecks angle threshold as a float in (0, 180], or None."""
    if value is None:
        return None
    return _parameter_validation.number_in_range_return_float(
        value,
        name,
        min_val=0.0,
        min_inclusive=False,
        max_val=180.0,
        max_inclusive=True,
    )


def _ratio_or_none(value: object, name: str) -> float | None:
    """Returns a RunChecks condition number or growth threshold as a finite float
    greater than 1, or None."""
    if value is None:
        return None
    number = _parameter_validation.number_in_range_return_float(
        value, name, min_val=1.0, min_inclusive=False
    )
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def flight_state_text(
    speed: float,
    angle_of_attack_deg: float,
    sideslip_deg: float,
    angles_izyx_deg: np.ndarray,
    rates_deg_per_s: np.ndarray,
) -> str:
    """Returns a one line description of a flight state, for the checks' messages.

    :param speed: The speed, in meters per second.
    :param angle_of_attack_deg: The angle of attack, in degrees.
    :param sideslip_deg: The sideslip angle, in degrees.
    :param angles_izyx_deg: The attitude's intrinsic zyx angles, in degrees.
    :param rates_deg_per_s: The body rates, in degrees per second.
    :return: The description.
    """
    return (
        f"a speed of {speed:.3g} m/s, an angle of attack of {angle_of_attack_deg:.1f} "
        f"deg, a sideslip of {sideslip_deg:.1f} deg, attitude angles (intrinsic zyx) "
        f"of {np.round(angles_izyx_deg, 1).tolist()} deg, and body rates of "
        f"{np.round(rates_deg_per_s, 0).tolist()} deg/s"
    )


class _RunCheckMonitor:
    """Applies a RunChecks during one run: stops it past a stop threshold, records each
    time step's values, warns the first time each warning threshold is passed, and
    summarizes at the end.

    It exists so the solver only reports values, and the thresholds' logic (and its
    tests) lives in one place.
    """

    __slots__ = ("_checks", "_histories", "_counts", "_worst", "_warned")

    _QUANTITIES = ("angle of attack", "condition number", "strength growth")

    def __init__(
        self, checks: RunChecks, histories: dict[str, list[float | None]]
    ) -> None:
        """The initialization method.

        :param checks: The run's RunChecks.
        :param histories: The problem's history lists, by name
            ("run_check_angles_of_attack_deg", "run_check_largest_strengths",
            "run_check_strength_growths", and "run_check_condition_numbers"), which this
            appends each time step's values to.
        :return: None
        """
        self._checks = checks
        self._histories = histories
        self._counts = {quantity: 0 for quantity in self._QUANTITIES}
        self._worst = {quantity: float("nan") for quantity in self._QUANTITIES}
        self._warned = {quantity: False for quantity in self._QUANTITIES}

    def check_solve(
        self,
        step: int,
        condition_number: float | None,
        strength_growth: float | None,
        strengths_finite: bool,
        state: Callable[[], str],
    ) -> None:
        """Stops the run if a solve broke down.

        :param step: The time step being solved.
        :param condition_number: The solve's estimated condition number, or None if it
            wasn't estimated (a solve refined from an earlier factorization).
        :param strength_growth: The solve's strength growth, or None if there is no
            earlier time step to compare to.
        :param strengths_finite: Whether every solved strength is finite.
        :param state: Returns the flight state being solved, for the message.
        :return: None
        """
        checks = self._checks
        reason = None
        if not strengths_finite:
            reason = "its strengths aren't finite"
        elif (
            condition_number is not None
            and checks.stop_condition_number is not None
            and condition_number > checks.stop_condition_number
        ):
            reason = (
                f"its condition number is about {condition_number:.3g}, past "
                f"stop_condition_number ({checks.stop_condition_number:.3g})"
            )
        elif (
            strength_growth is not None
            and checks.stop_strength_growth is not None
            and strength_growth > checks.stop_strength_growth
        ):
            reason = (
                f"its largest strength grew {strength_growth:.3g} times past the "
                "largest of every earlier time step, past stop_strength_growth "
                f"({checks.stop_strength_growth:.3g})"
            )
        if reason is None:
            return
        raise BoundSystemBreakdownError(
            f"The bound ring vortex system at time step {step} broke down ({reason}), "
            "so its strengths and loads can't be trusted, and the run stopped there. "
            f"The flight state being solved: {state()}. Past about 70 deg of angle of "
            "attack the flow is separated, which the UVLM doesn't represent, and very "
            "narrow panels also make the system poorly conditioned (see RunChecks)."
        )

    def check_angle_of_attack(
        self, step: int, angle_of_attack_deg: float, state: Callable[[], str]
    ) -> None:
        """Stops the run if a time step's angle of attack passes the stop limit.

        :param step: The time step.
        :param angle_of_attack_deg: Its angle of attack, in degrees.
        :param state: Returns the flight state, for the message.
        :return: None
        """
        limit = self._checks.stop_angle_of_attack_deg
        if limit is not None and abs(angle_of_attack_deg) > limit:
            raise AngleOfAttackLimitError(
                f"The angle of attack at time step {step} is "
                f"{angle_of_attack_deg:.1f} deg, past stop_angle_of_attack_deg "
                f"({limit:g} deg), so the run stopped there. The flight state: "
                f"{state()}."
            )

    def record_step(
        self,
        step: int,
        angle_of_attack_deg: float,
        largest_strength: float,
        strength_growth: float | None,
        condition_number: float | None,
    ) -> None:
        """Records a finished time step's values, and warns the first time each passes
        its warning threshold.

        :param step: The time step.
        :param angle_of_attack_deg: Its angle of attack, in degrees.
        :param largest_strength: Its largest bound ring vortex strength (the official
            solve's), in square meters per second.
        :param strength_growth: Its largest strength growth over its solves, or None.
        :param condition_number: Its largest estimated condition number over its solves,
            or None.
        :return: None
        """
        nan = float("nan")
        values = {
            "angle of attack": abs(angle_of_attack_deg),
            "condition number": nan if condition_number is None else condition_number,
            "strength growth": nan if strength_growth is None else strength_growth,
        }
        self._histories["run_check_angles_of_attack_deg"].append(angle_of_attack_deg)
        self._histories["run_check_largest_strengths"].append(largest_strength)
        # A value that wasn't measured is kept as None, which a saved run's JSON can
        # hold (it can't hold NaN).
        self._histories["run_check_strength_growths"].append(strength_growth)
        self._histories["run_check_condition_numbers"].append(condition_number)
        thresholds = {
            "angle of attack": self._checks.warn_angle_of_attack_deg,
            "condition number": self._checks.warn_condition_number,
            "strength growth": self._checks.warn_strength_growth,
        }
        for quantity, value in values.items():
            threshold = thresholds[quantity]
            if threshold is None or not value > threshold:
                continue
            self._counts[quantity] += 1
            worst = self._worst[quantity]
            if math.isnan(worst) or value > worst:
                self._worst[quantity] = value
            if not self._warned[quantity]:
                self._warned[quantity] = True
                message = (
                    f"Time step {step} is outside the UVLM's normal operating range: "
                    f"its {_described(quantity, value)}, past the warning threshold "
                    f"({_described(quantity, threshold, short=True)}). The run "
                    "continues; this warns once, and the end of the run summarizes."
                )
                _logger.warning(message)
                warnings.warn(message, OperatingRangeWarning, stacklevel=2)

    def summarize(self, num_steps: int) -> None:
        """Gives the end of run summary: an OperatingRangeWarning if any time step
        passed a warning threshold, and an info log line otherwise.

        :param num_steps: How many time steps the run finished.
        :return: None
        """
        crossed = [quantity for quantity in self._QUANTITIES if self._counts[quantity]]
        if not crossed:
            _logger.info(
                "Every one of the %d time steps stayed within the UVLM's normal "
                "operating range.",
                num_steps,
            )
            return
        parts = [
            f"the {quantity} at {self._counts[quantity]} (worst: "
            f"{_described(quantity, self._worst[quantity], short=True)})"
            for quantity in crossed
        ]
        message = (
            f"Of the run's {num_steps} time steps, these were outside the UVLM's normal "
            f"operating range: {'; '.join(parts)}. Their loads may not be physical (see "
            "the problem's run_check histories)."
        )
        if _logger.isEnabledFor(logging.WARNING):
            _logger.warning(message)
        warnings.warn(message, OperatingRangeWarning, stacklevel=2)


def _described(quantity: str, value: float, short: bool = False) -> str:
    """Returns a checked value with its units, for the checks' messages."""
    if quantity == "angle of attack":
        text = f"{value:.1f} deg"
        return text if short else f"absolute angle of attack is {text}"
    if quantity == "condition number":
        text = f"{value:.3g}"
        return text if short else f"bound system's condition number is about {text}"
    text = f"{value:.3g} times"
    return (
        text
        if short
        else f"largest strength grew {text} the largest of every earlier time step"
    )
