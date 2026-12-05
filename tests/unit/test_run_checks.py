"""This module contains classes to test the RunChecks class and the checks it sets."""

import unittest
import warnings
from typing import Any

import numpy as np

import pterasoftware as ps
from pterasoftware import problems, run_checks
from tests.unit.fixtures import problem_fixtures


def _histories() -> dict[str, list[Any]]:
    """Returns empty run check histories, as a problem holds them."""
    return {
        "run_check_angles_of_attack_deg": [],
        "run_check_largest_strengths": [],
        "run_check_strength_growths": [],
        "run_check_condition_numbers": [],
    }


def _state() -> str:
    """Returns a stand in flight state description."""
    return "a stand in flight state"


class TestRunChecks(unittest.TestCase):
    """This is a class with functions to test the RunChecks class."""

    def test_defaults(self) -> None:
        """Test that the defaults are the measured thresholds, with no angle of attack
        stop."""
        checks = run_checks.RunChecks()
        self.assertEqual(checks.warn_angle_of_attack_deg, 25.0)
        self.assertEqual(checks.warn_condition_number, 1e4)
        self.assertEqual(checks.warn_strength_growth, 3.0)
        self.assertIsNone(checks.stop_angle_of_attack_deg)
        self.assertEqual(checks.stop_condition_number, 1e6)
        self.assertEqual(checks.stop_strength_growth, 10.0)

    def test_every_threshold_can_be_off(self) -> None:
        """Test that None turns every threshold off."""
        checks = run_checks.RunChecks(
            warn_angle_of_attack_deg=None,
            warn_condition_number=None,
            warn_strength_growth=None,
            stop_condition_number=None,
            stop_strength_growth=None,
        )
        self.assertIsNone(checks.warn_condition_number)
        self.assertIsNone(checks.stop_strength_growth)

    def test_bad_thresholds_raise(self) -> None:
        """Test that out of range thresholds, and a stop below its warning, raise."""
        for kwargs in (
            {"warn_angle_of_attack_deg": 0.0},
            {"warn_angle_of_attack_deg": 181.0},
            {"warn_condition_number": 1.0},
            {"warn_strength_growth": 0.5},
            {"stop_condition_number": float("inf")},
            {"warn_condition_number": 1e5, "stop_condition_number": 1e4},
            {"warn_strength_growth": 5.0, "stop_strength_growth": 4.0},
            {"warn_angle_of_attack_deg": 60.0, "stop_angle_of_attack_deg": 30.0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((ValueError, TypeError)):
                    run_checks.RunChecks(**kwargs)

    def test_thresholds_are_read_only(self) -> None:
        """Test that the thresholds can't be set."""
        checks = run_checks.RunChecks()
        with self.assertRaises(AttributeError):
            setattr(checks, "stop_condition_number", 1e3)


class TestRunCheckMonitor(unittest.TestCase):
    """This is a class with functions to test the checks' monitor: its warnings, its
    summary, its histories, and its stops."""

    def test_warns_once_per_quantity_and_keeps_every_value(self) -> None:
        """Test that each quantity warns the first time it is out of range only, and
        that every time step's values are kept, None where not measured."""
        histories = _histories()
        monitor = run_checks._RunCheckMonitor(run_checks.RunChecks(), histories)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            monitor.record_step(0, 5.0, 1.0, None, 100.0)
            monitor.record_step(1, 30.0, 1.1, 1.1, 100.0)
            monitor.record_step(2, -40.0, 1.2, 4.0, 2e4)
            monitor.record_step(3, 35.0, 1.3, 5.0, 3e4)
        messages = [
            str(w.message)
            for w in caught
            if issubclass(w.category, run_checks.OperatingRangeWarning)
        ]
        self.assertEqual(len(messages), 3)
        self.assertIn("Time step 1", messages[0])
        self.assertIn("angle of attack is 30.0 deg", messages[0])
        self.assertTrue(any("condition number is about 2e+04" in m for m in messages))
        self.assertTrue(any("grew 4 times" in m for m in messages))
        self.assertEqual(
            histories["run_check_angles_of_attack_deg"], [5.0, 30.0, -40.0, 35.0]
        )
        self.assertEqual(histories["run_check_strength_growths"], [None, 1.1, 4.0, 5.0])
        self.assertEqual(
            histories["run_check_condition_numbers"], [100.0, 100.0, 2e4, 3e4]
        )
        np.testing.assert_array_equal(
            np.array(histories["run_check_strength_growths"], dtype=float)[0], np.nan
        )

    def test_summary_counts_and_worst(self) -> None:
        """Test that the summary gives each out of range quantity's count and worst
        value, and that a run within range gives no warning."""
        monitor = run_checks._RunCheckMonitor(run_checks.RunChecks(), _histories())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            monitor.record_step(0, 30.0, 1.0, None, None)
            monitor.record_step(1, -50.0, 1.0, 1.0, None)
            caught.clear()
            monitor.summarize(2)
        self.assertEqual(len(caught), 1)
        summary = str(caught[0].message)
        self.assertIn("the angle of attack at 2", summary)
        self.assertIn("50.0 deg", summary)

        quiet = run_checks._RunCheckMonitor(run_checks.RunChecks(), _histories())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            quiet.record_step(0, 5.0, 1.0, None, 100.0)
            quiet.summarize(1)
        self.assertEqual(len(caught), 0)

    def test_solve_stops(self) -> None:
        """Test that a solve past the condition number or strength growth stop, or with
        strengths that aren't finite, raises a BoundSystemBreakdownError, and that one
        within them doesn't."""
        monitor = run_checks._RunCheckMonitor(run_checks.RunChecks(), _histories())
        monitor.check_solve(3, 5e5, 9.0, True, _state)
        for condition_number, growth, finite, text in (
            (2e6, None, True, "condition number"),
            (None, 12.0, True, "grew 12"),
            (None, None, False, "aren't finite"),
        ):
            with self.subTest(text=text):
                with self.assertRaises(run_checks.BoundSystemBreakdownError) as caught:
                    monitor.check_solve(3, condition_number, growth, finite, _state)
                self.assertIn("time step 3", str(caught.exception))
                self.assertIn(text, str(caught.exception))
                self.assertIn("a stand in flight state", str(caught.exception))

    def test_angle_of_attack_stop(self) -> None:
        """Test that the angle of attack stops a run only when its stop is set, and then
        past it either way."""
        off = run_checks._RunCheckMonitor(run_checks.RunChecks(), _histories())
        off.check_angle_of_attack(4, 170.0, _state)
        on = run_checks._RunCheckMonitor(
            run_checks.RunChecks(stop_angle_of_attack_deg=60.0), _histories()
        )
        on.check_angle_of_attack(4, 59.0, _state)
        for angle in (61.0, -61.0):
            with self.subTest(angle=angle):
                with self.assertRaises(run_checks.AngleOfAttackLimitError):
                    on.check_angle_of_attack(4, angle, _state)

    def test_errors_are_run_stopped_errors(self) -> None:
        """Test that every stop is a RunStoppedError, which the solver catches."""
        for error in (
            run_checks.BoundSystemBreakdownError,
            run_checks.AngleOfAttackLimitError,
            run_checks.CouplingDivergedError,
        ):
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, run_checks.RunStoppedError))


class TestCouplingDivergence(unittest.TestCase):
    """This is a class with functions to test that a coupling whose body dynamics fail
    stops the run with a CouplingDivergedError."""

    def setUp(self) -> None:
        """Make a reference OperatingPoint for the messages."""
        self.point = (
            problem_fixtures.make_basic_free_flight_unsteady_problem_fixture()
            .steady_problems[0]
            .operating_point
        )

    @staticmethod
    def _state(position: float = 0.0) -> Any:
        """Returns a MuJoCo state with a position component."""
        return {
            "position_E_Eo": np.array([position, 0.0, 0.0]),
            "R_pas_E_to_BP1": np.eye(3),
            "velocity_E__E": np.zeros(3),
            "omegas_BP1__E": np.zeros(3),
            "time": 0.0,
        }

    def test_a_finite_state_passes(self) -> None:
        """Test that a finite state is returned as it is."""
        state = self._state(1.0)
        self.assertIs(
            problems._advance_or_stop(lambda: state, object(), 2, 1, self.point), state
        )

    def test_failing_or_non_finite_dynamics_stop(self) -> None:
        """Test that dynamics that raise, or give a state that isn't finite, raise a
        CouplingDivergedError naming the time step and the sub-iteration, with the
        original error as its cause."""

        def failing() -> Any:
            raise ValueError("motor_velocity can't be nan, inf, or -inf.")

        with self.assertRaises(run_checks.CouplingDivergedError) as caught:
            problems._advance_or_stop(failing, object(), 7, 3, self.point)
        self.assertIn("time step 8", str(caught.exception))
        self.assertIn("sub-iteration 3", str(caught.exception))
        self.assertIsInstance(caught.exception.__cause__, ValueError)

        with self.assertRaises(run_checks.CouplingDivergedError) as caught:
            problems._advance_or_stop(
                lambda: self._state(float("nan")), object(), 7, 1, self.point
            )
        self.assertIn("isn't finite", str(caught.exception))

    def test_a_run_stop_passes_through(self) -> None:
        """Test that a RunStoppedError from the dynamics is raised as it is."""

        def stopping() -> Any:
            raise run_checks.AngleOfAttackLimitError("stopped")

        with self.assertRaises(run_checks.AngleOfAttackLimitError):
            problems._advance_or_stop(stopping, object(), 1, 1, self.point)


class TestProblemsRunChecks(unittest.TestCase):
    """This is a class with functions to test the free flight problems' run_checks."""

    def test_default_and_type_check(self) -> None:
        """Test that a free flight problem gets the default RunChecks, and that a
        run_checks that isn't one raises a TypeError."""
        problem = problem_fixtures.make_basic_free_flight_unsteady_problem_fixture()
        self.assertIsInstance(problem.run_checks, ps.run_checks.RunChecks)
        self.assertEqual(problem.run_check_condition_numbers, [])
        with self.assertRaises(TypeError):
            problems._validate_run_checks(1e6)

    def test_a_run_fills_the_histories(self) -> None:
        """Test that a free flight run records every time step's values, with no
        strength growth in the held phase."""
        problem = problem_fixtures.make_basic_free_flight_unsteady_problem_fixture()
        solver = ps.free_flight_unsteady_ring_vortex_lattice_method.FreeFlightUnsteadyRingVortexLatticeMethodSolver(
            problem
        )
        solver.run(calculate_streamlines=False, show_progress=False, use_arrays=True)
        num_steps = problem.num_steps
        for name in (
            "run_check_angles_of_attack_deg",
            "run_check_largest_strengths",
            "run_check_strength_growths",
            "run_check_condition_numbers",
        ):
            with self.subTest(history=name):
                self.assertEqual(len(getattr(problem, name)), num_steps)
        # The strength growth is measured from the first free flight time step.
        movement = problem.movement
        assert isinstance(
            movement, ps.movements.free_flight_movement.FreeFlightMovement
        )
        first_free = movement.prescribed_num_steps
        self.assertGreater(first_free, 0)
        self.assertTrue(
            all(g is None for g in problem.run_check_strength_growths[:first_free])
        )
        self.assertTrue(
            all(g is not None for g in problem.run_check_strength_growths[first_free:])
        )
        self.assertTrue(
            all(c is not None and c > 1.0 for c in problem.run_check_condition_numbers)
        )


if __name__ == "__main__":
    unittest.main()
