"""This module contains a class to test whole free flight runs with the GPU's mixed
precision ring vortex kernel (Approximations(kernel_precision="mixed")) against the same
runs with the CPU's float64 kernel.

The mixed precision kernel's velocities differ from float64's by about 1e-6 of each
call's peak velocity, so over these short runs the loads and the flight path differ by a
small multiple of that. These tests need CuPy and a CUDA GPU, and are skipped without
them (as in CI).
"""

import unittest
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numpy as np

import pterasoftware as ps

# noinspection PyProtectedMember
from pterasoftware import _gpu, _gpu_kernels
from tests.integration.fixtures import flap_drive_fixtures, solver_fixtures

# The largest difference accepted between a mixed precision run's and a float64 run's
# per time step loads, relative to the run's peak load, and between their final
# positions and velocities, relative to their magnitude.
_LOADS_TOLERANCE = 1e-4
_STATE_TOLERANCE = 1e-5


def _loads(solver: Any) -> np.ndarray:
    """Returns every time step's first Airplane forces and moments (in wind axes).

    :param solver: A solver that has run.
    :return: A (num_steps, 6) ndarray of the forces (N) and moments (N*m).
    """
    return np.array(
        [
            np.concatenate(
                [problem.airplanes[0].forces_W, problem.airplanes[0].moments_W_CgP1]
            )
            for problem in solver.steady_problems
        ]
    )


def _final_state(solver: Any) -> np.ndarray:
    """Returns the last OperatingPoint's CG position and speed.

    :param solver: A free flight solver that has run.
    :return: A (4,) ndarray of the CG position (m) and the speed (m/s).
    """
    final_point = solver.steady_problems[-1].operating_point
    return np.concatenate([final_point.CgP1_E_Eo, [final_point.vCg__E]])


@unittest.skipUnless(_gpu.available(), "needs CuPy, numba-cuda, and a CUDA GPU")
class TestMixedPrecisionKernels(unittest.TestCase):
    """Verifies that free flight runs with the mixed precision kernel give the float64
    runs' loads and flight path to within the kernel's own error, on both paths, and
    that the runs really used the GPU kernel."""

    def _assert_close(
        self,
        make_solver: Callable[[ps.approximations.Approximations | None], Any],
        use_arrays: bool,
    ) -> None:
        """Runs a problem in float64 and in mixed precision and compares them.

        :param make_solver: A function that makes a new solver of the problem, given its
            Approximations.
        :param use_arrays: Whether to run on the array path.
        :return: None
        """
        exact = make_solver(None)
        exact.run(prescribed_wake=False, show_progress=False, use_arrays=use_arrays)

        calls = [0]
        mixed_kernel = _gpu_kernels.collapsed_velocities_from_ring_vortices_mixed

        def counted(**kwargs: Any) -> np.ndarray:
            calls[0] += 1
            return mixed_kernel(**kwargs)

        mixed = make_solver(ps.approximations.Approximations(kernel_precision="mixed"))
        with patch.object(
            _gpu_kernels, "collapsed_velocities_from_ring_vortices_mixed", counted
        ):
            mixed.run(prescribed_wake=False, show_progress=False, use_arrays=use_arrays)

        self.assertGreater(calls[0], exact.num_steps)
        exact_loads = _loads(exact)
        mixed_loads = _loads(mixed)
        peak = np.abs(exact_loads).max()
        self.assertGreater(peak, 0.0)
        self.assertLess(
            np.abs(mixed_loads - exact_loads).max() / peak, _LOADS_TOLERANCE
        )
        # The runs differ, so the kernel really changed the evaluation.
        self.assertFalse(np.array_equal(mixed_loads, exact_loads))
        exact_state = _final_state(exact)
        np.testing.assert_allclose(
            _final_state(mixed),
            exact_state,
            rtol=0.0,
            atol=_STATE_TOLERANCE * np.abs(exact_state).max(),
        )

    def test_flapping_free_flight(self) -> None:
        """A flapping free flight problem with a free wake, on both paths."""
        for use_arrays in (True, False):
            with self.subTest(use_arrays=use_arrays):
                self._assert_close(
                    lambda approximations: solver_fixtures.make_flapping_free_flight_solver(
                        approximations=approximations
                    ),
                    use_arrays,
                )

    def test_free_flight_flap_driven(self) -> None:
        """A free flight flap driven aeroelastic problem with a free wake, on the array
        path."""
        self._assert_close(
            lambda approximations: ps.free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver(
                flap_drive_fixtures.make_free_flight_flap_driven_problem(
                    approximations=approximations
                )
            ),
            True,
        )


if __name__ == "__main__":
    unittest.main()
