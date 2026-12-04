"""Integration tests for flap driven runs of the
FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver.

The regression tests check that a flap driven free flight run reproduces stored results:
its flap angles, actuator forces, Wing deformations, lift, and the body's speed, angle
of attack, and pitch rate at every time step. The stored values were computed with the
default analytical torsional spring solver, so a run with it must reproduce them to near
machine precision. A run with the numerical torsional spring solver (which integrates
each strip with solve_ivp's RK45 to a relative tolerance of 1e-6) must agree with them,
through the coupling with the rigid body, to 1e-5 of each history's largest value. They
agree to about 3e-6.

Another test checks that the body holds its initial state through the prescribed time
steps and then moves in free flight.
"""

import unittest
from typing import Any
from unittest.mock import patch

import numpy as np

import pterasoftware as ps
from tests.integration.fixtures import array_path_fixtures, flap_drive_fixtures

# These are the stored results of the fixture run, computed with the default analytical
# spring solver, one entry per time step. The deformations are the y components
# (radians) of the deformation angles of the main Wing's middle and tip
# WingCrossSections (its root WingCrossSection is clamped).
#
# Changed for attitudes past a pitch of 90 degrees: the stored results were regenerated
# on 2026-12-03, when the free flight sub-iteration's attitude block became a rotation
# vector from each time step's snapshot attitude instead of Euler angles (see
# docs/STRONG_COUPLING.md, Section 10, item 3). The held time steps were unchanged to
# round off, and the free flight ones moved by less than 1e-6 relative, the coupling's
# convergence tolerance: the relaxation's path to each time step's fixed point changed,
# not the fixed point.
_FREE_FLIGHT_FLAP_ANGLES_RAD = np.array(
    [
        0.0499536781762,
        -0.0319053058959,
        -0.110641186371,
        -0.178546753844,
        -0.228974925068,
        -0.256989430884,
        -0.259848016064,
        -0.237270857692,
        -0.191467994401,
        -0.126922907396,
        -0.0499537163012,
        0.031905294891,
        0.110641190725,
        0.178546760286,
        0.22897492814,
        0.256989430983,
    ]
)
_FREE_FLIGHT_ACTUATOR_FORCES = np.array(
    [
        -1.69728880539,
        1.08405508073,
        3.75929314962,
        -6.84315815841,
        -3.66725233062,
        0.485348277836,
        14.5063396581,
        15.4715639325,
        11.213241407,
        7.15831296887,
        5.04345070901,
        3.86592347004,
        2.56271438237,
        1.04113621836,
        -0.290135404346,
        -1.22280685554,
    ]
)
_FREE_FLIGHT_MIDDLE_DEFORMATION_RAD = np.array(
    [
        0,
        0,
        0,
        -0.0047448031792,
        -0.0165868296374,
        -0.0313751379775,
        -0.0389660414645,
        -0.0292075499782,
        -0.00359566063258,
        0.0278500663587,
        0.0551321907793,
        0.0718155165331,
        0.0745402182802,
        0.0621986656113,
        0.0359851090749,
        -0.000420232141995,
    ]
)
_FREE_FLIGHT_TIP_DEFORMATION_RAD = np.array(
    [
        0,
        0,
        0,
        0.00381797524548,
        0.0180424465189,
        0.0419939594123,
        0.0734327097228,
        0.112644170321,
        0.151221654078,
        0.168534182757,
        0.149420351369,
        0.0946141333157,
        0.0183026250903,
        -0.0610490736491,
        -0.128504061477,
        -0.175437681286,
    ]
)
_FREE_FLIGHT_LIFTS = np.array(
    [
        0.117936263824,
        27.605189874,
        23.7076395928,
        20.7452750499,
        14.6301553474,
        -15.5770130539,
        -17.1626681525,
        -11.0142292193,
        -7.8850848866,
        -9.2034842,
        -11.5558839836,
        -12.4855259266,
        -11.9742149769,
        -10.8876790811,
        -9.57415205259,
        -7.93443556649,
    ]
)
_FREE_FLIGHT_SPEEDS = np.array(
    [
        10,
        10,
        10,
        10,
        10,
        9.75682725429,
        9.68026197536,
        9.66813150197,
        9.66808159117,
        9.66901013398,
        9.67687314439,
        9.69774419379,
        9.72472321531,
        9.74649690969,
        9.7551734812,
        9.74838789997,
    ]
)
_FREE_FLIGHT_ALPHAS = np.array(
    [
        0,
        -0,
        -0,
        -0,
        -0,
        1.42944783155,
        0.896045662808,
        0.0901845818013,
        -0.408056770403,
        -0.557716501044,
        -0.39156210947,
        0.108160365287,
        0.949687470958,
        2.05385622924,
        3.24930871226,
        4.34023435071,
    ]
)
_FREE_FLIGHT_PITCH_RATES = np.array(
    [
        0,
        0,
        0,
        0,
        0,
        -121.501939545,
        -101.665919151,
        -61.0234584191,
        -52.3897570709,
        -62.7247431084,
        -67.6640283073,
        -60.3013725,
        -47.6151639769,
        -36.5818841939,
        -28.2116902641,
        -21.3809829565,
    ]
)

# This is the allowed difference between a history and its stored values, as a fraction
# of the stored history's largest magnitude, when the run uses a different spring solver
# from the one that produced the stored values. That comparison only covers the held
# time steps and the first free flight time step (see
# test_numerical_spring_solver_matches_stored_solution), where the two solvers differ by
# about 2e-8.
_SOLVER_TOLERANCE = 1e-5

# This is the allowed difference when the run uses the same spring solver that produced
# the stored values, as a fraction of the stored history's largest magnitude.
_REPRODUCTION_TOLERANCE = 1e-9


def _solve(problem: ps.problems.FreeFlightAeroelasticUnsteadyProblem) -> None:
    """Solves a FreeFlightAeroelasticUnsteadyProblem with a free wake.

    :param problem: The problem to solve.
    :return: None
    """
    solver = ps.free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver(
        problem
    )
    solver.run(prescribed_wake=False, show_progress=False)


def _histories(
    problem: ps.free_flight_flap_driven_aeroelastic_unsteady_problem.FreeFlightFlapDrivenAeroelasticUnsteadyProblem,
) -> dict[str, np.ndarray]:
    """Returns the histories that the tests compare.

    :param problem: The solved problem.
    :return: A dict mapping each history's name to a (num_steps,) ndarray of floats.
    """
    deformations = np.array(
        problem.listDeformationAnglesYRad_Wcsp_to_Wcs_ixyz[0], dtype=float
    )
    lifts = []
    for steady_problem in problem.steady_problems:
        forces_W = steady_problem.airplanes[0].forces_W
        assert forces_W is not None
        lifts.append(-float(forces_W[2]))
    movement = problem.movement
    assert isinstance(
        movement, ps.movements.free_flight_movement.FreeFlightAeroelasticMovement
    )
    operating_points = movement.operating_point_movement.operating_points
    return {
        "flap angles": np.array(problem.flap_angles_rad[0], dtype=float),
        "actuator forces": np.array(problem.flap_actuator_forces[0], dtype=float),
        "middle deformations": deformations[:, 1],
        "tip deformations": deformations[:, 2],
        "lifts": np.array(lifts, dtype=float),
        "speeds": np.array(
            [operating_point.vCg__E for operating_point in operating_points],
            dtype=float,
        ),
        "angles of attack": np.array(
            [operating_point.alpha for operating_point in operating_points],
            dtype=float,
        ),
        "pitch rates": np.array(
            [operating_point.omegas_BP1__E[1] for operating_point in operating_points],
            dtype=float,
        ),
    }


class TestFreeFlightFlapDrivenAeroelasticUnsteadyRingVortexLatticeMethod(
    unittest.TestCase
):
    """This is a class with functions to test flap driven runs of the
    FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver."""

    problem: (
        ps.free_flight_flap_driven_aeroelastic_unsteady_problem.FreeFlightFlapDrivenAeroelasticUnsteadyProblem
    )

    @classmethod
    def setUpClass(cls) -> None:
        """Solves the default free flight flap driven problem fixture once for the tests
        that only read it."""
        cls.problem = flap_drive_fixtures.make_free_flight_flap_driven_problem()
        _solve(cls.problem)

    def _assert_matches_stored(
        self,
        problem: ps.free_flight_flap_driven_aeroelastic_unsteady_problem.FreeFlightFlapDrivenAeroelasticUnsteadyProblem,
        tolerance: float,
        num_steps: int | None = None,
    ) -> None:
        """Asserts that every stored history of a solved problem matches its stored
        values.

        :param problem: The solved problem.
        :param tolerance: The allowed difference as a fraction of each stored history's
            largest magnitude.
        :param num_steps: None to compare every time step, or the number of time steps,
            from the first, to compare. The default is None.
        :return: None
        """
        expected_histories = {
            "flap angles": _FREE_FLIGHT_FLAP_ANGLES_RAD,
            "actuator forces": _FREE_FLIGHT_ACTUATOR_FORCES,
            "middle deformations": _FREE_FLIGHT_MIDDLE_DEFORMATION_RAD,
            "tip deformations": _FREE_FLIGHT_TIP_DEFORMATION_RAD,
            "lifts": _FREE_FLIGHT_LIFTS,
            "speeds": _FREE_FLIGHT_SPEEDS,
            "angles of attack": _FREE_FLIGHT_ALPHAS,
            "pitch rates": _FREE_FLIGHT_PITCH_RATES,
        }
        for name, actual in _histories(problem).items():
            expected = expected_histories[name]
            with self.subTest(history=name):
                self.assertEqual(actual.shape, expected.shape)
                if num_steps is not None:
                    actual = actual[:num_steps]
                    expected = expected[:num_steps]
                self.assertLessEqual(
                    float(np.max(np.abs(actual - expected))),
                    tolerance * float(np.max(np.abs(expected))),
                )

    def test_runs_to_completion(self) -> None:
        """Test that the run fills every history with one finite entry per time step and
        that the Wings deform."""
        for name, history in _histories(self.problem).items():
            with self.subTest(history=name):
                self.assertEqual(history.size, self.problem.num_steps)
                self.assertTrue(np.all(np.isfinite(history)))
        self.assertGreater(
            float(np.max(np.abs(_histories(self.problem)["tip deformations"]))), 0.0
        )

    def test_body_holds_then_moves(self) -> None:
        """Test that the body holds its initial state through the prescribed time steps
        and then moves in free flight."""
        movement = self.problem.movement
        assert isinstance(
            movement, ps.movements.free_flight_movement.FreeFlightAeroelasticMovement
        )
        prescribed = movement.prescribed_num_steps
        histories = _histories(self.problem)
        for name in ("speeds", "angles of attack", "pitch rates"):
            with self.subTest(history=name):
                history = histories[name]
                np.testing.assert_allclose(history[: prescribed + 1], history[0])
                self.assertGreater(float(np.ptp(history[prescribed:])), 0.0)

    def test_analytical_spring_solver_reproduces_stored_solution(self) -> None:
        """Test that the default (analytical) spring solver, which produced the stored
        results, still reproduces them."""
        self.assertTrue(self.problem.use_analytical_spring_solver)
        self._assert_matches_stored(self.problem, _REPRODUCTION_TOLERANCE)

    def test_numerical_spring_solver_matches_stored_solution(self) -> None:
        """Test that the numerical spring solver agrees with the results stored from the
        analytical spring solver over the held time steps and the first free flight time
        step.

        Later time steps aren't compared: in free flight, the two solvers' small
        difference changes the loads, which change the body's motion, which changes the
        loads again, so it grows with every time step. That growth comes from the free
        flight's sensitivity, not from the solvers, and it changes by a factor of a few
        with any round off level change elsewhere. Over the compared time steps the two
        solvers differ by about 2e-8 of each history's largest magnitude.
        """
        problem = flap_drive_fixtures.make_free_flight_flap_driven_problem(
            use_analytical_spring_solver=False
        )
        _solve(problem)
        movement = problem.movement
        assert isinstance(
            movement, ps.movements.free_flight_movement.FreeFlightAeroelasticMovement
        )
        self._assert_matches_stored(
            problem, _SOLVER_TOLERANCE, num_steps=movement.prescribed_num_steps + 1
        )

    def test_reuse_final_trial_matches_stored_solution(self) -> None:
        """Test that a run with the reuse_final_trial approximation reuses the final
        coupling trial on every coupled time step, reproduces the stored results through
        the held time steps and the first free flight time step (which follows a held
        time step and so is solved in full), and agrees with them closely over the next
        free flight time steps.

        The later time steps aren't compared, for the same reason as in
        test_numerical_spring_solver_matches_stored_solution. Over the compared time
        steps the reuse run differs from the stored results by at most about 6e-6 of
        each history's largest magnitude.
        """
        problem = flap_drive_fixtures.make_free_flight_flap_driven_problem(
            approximations=ps.approximations.Approximations(reuse_final_trial=True)
        )
        solver_class = (
            ps.free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver
        )
        with patch.object(
            solver_class,
            "keep_final_trial",
            autospec=True,
            side_effect=solver_class.keep_final_trial,
        ) as counted_keep:
            _solve(problem)
        movement = problem.movement
        assert isinstance(
            movement, ps.movements.free_flight_movement.FreeFlightAeroelasticMovement
        )
        prescribed = movement.prescribed_num_steps

        # Every free flight time step except the last one couples the next time step,
        # and each of those couplings converges and keeps its final trial.
        self.assertEqual(counted_keep.call_count, problem.num_steps - 1 - prescribed)
        self._assert_matches_stored(
            problem, _REPRODUCTION_TOLERANCE, num_steps=prescribed + 1
        )
        self._assert_matches_stored(
            problem, _SOLVER_TOLERANCE * 10, num_steps=prescribed + 4
        )


class TestFreeFlightFlapDrivenAeroelasticArrayPath(unittest.TestCase):
    """Verifies that the array path gives the object path's loads on a free flight flap
    driven problem."""

    def test_matches_the_object_path(self) -> None:
        """Running the solver with use_arrays=True gives the object path's loads to
        round off through the last prescribed time step, and to within the problem's
        sensitivity over the whole run (see
        FREE_FLIGHT_FLAP_DRIVEN_HELD_RELATIVE_TOLERANCE and
        FREE_FLIGHT_FLAP_DRIVEN_RELATIVE_TOLERANCE).

        :return: None
        """
        object_solver, array_solver = (
            array_path_fixtures.make_solvers_run_on_both_paths(
                lambda: ps.free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver(
                    flap_drive_fixtures.make_free_flight_flap_driven_problem()
                ),
                prescribed_wake=False,
            )
        )
        movement: Any = object_solver.unsteady_problem.movement
        # The loads at the last prescribed time step are found before the body is
        # released, so they still agree to round off.
        array_path_fixtures.assert_airplane_loads_match(
            self,
            object_solver,
            array_solver,
            range(movement.prescribed_num_steps + 1),
            array_path_fixtures.FREE_FLIGHT_FLAP_DRIVEN_HELD_RELATIVE_TOLERANCE,
        )
        array_path_fixtures.assert_loads_match(
            self,
            object_solver,
            array_solver,
            array_path_fixtures.FREE_FLIGHT_FLAP_DRIVEN_RELATIVE_TOLERANCE,
        )
