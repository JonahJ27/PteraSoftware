"""This module contains classes to test the GPU's mixed precision ring vortex kernel and
its near distance law."""

import unittest

import numpy as np

# noinspection PyProtectedMember
from pterasoftware import _aerodynamics_functions, _gpu, _gpu_kernels
from tests.unit.fixtures import gpu_kernels_fixtures, solver_fixtures

# The largest error accepted for the mixed precision kernel, relative to the call's peak
# velocity. The kernel's measured errors are at most about 5e-6 (median about 7e-7); a
# float32 evaluation without the near distance law errs by 1e-3 or more on these
# geometries.
_MIXED_TOLERANCE = 2e-5

# A group of ring vortices' back right, front right, front left, and back left vertices.
_Rings = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _rings(fixture: dict[str, np.ndarray], prefix: str) -> _Rings:
    """Returns a fixture's ring vortex vertices.

    :param fixture: A dict from gpu_kernels_fixtures.
    :param prefix: The keys' prefix ("bound_", "wake_", or "" for the cluster).
    :return: The back right, front right, front left, and back left vertices.
    """
    return (
        fixture[f"{prefix}br"],
        fixture[f"{prefix}fr"],
        fixture[f"{prefix}fl"],
        fixture[f"{prefix}bl"],
    )


def _copy(rings: _Rings) -> _Rings:
    """Returns copies of the ring vortex vertices, to modify.

    :param rings: The vertices.
    :return: Copies of them.
    """
    return (rings[0].copy(), rings[1].copy(), rings[2].copy(), rings[3].copy())


def _cpu(
    points: np.ndarray,
    rings: _Rings,
    strengths: np.ndarray,
    r_c0s: np.ndarray,
    ages: np.ndarray | None,
    nu: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the CPU kernel's velocities and singularity counts.

    :param points: The (N,3) points.
    :param rings: The back right, front right, front left, and back left vertices.
    :param strengths: The (M,) strengths.
    :param r_c0s: The (M,4) initial core radii.
    :param ages: The (M,) ages, or None.
    :param nu: The kinematic viscosity.
    :return: The (N,3) velocities and the (3,) singularity counts.
    """
    counts = np.zeros(3, dtype=np.int64)
    velocities = _aerodynamics_functions.collapsed_velocities_from_ring_vortices(
        points,
        rings[0],
        rings[1],
        rings[2],
        rings[3],
        strengths,
        r_c0s,
        counts,
        ages=ages,
        nu=nu,
    )
    return velocities, counts


def _mixed(
    points: np.ndarray,
    rings: _Rings,
    strengths: np.ndarray,
    r_c0s: np.ndarray,
    ages: np.ndarray | None,
    nu: float = 0.0,
    tolerance: float = _gpu_kernels._MIXED_PRECISION_TOLERANCE,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the mixed precision kernel's velocities and singularity counts.

    :param points: The (N,3) points.
    :param rings: The back right, front right, front left, and back left vertices.
    :param strengths: The (M,) strengths.
    :param r_c0s: The (M,4) initial core radii.
    :param ages: The (M,) ages, or None.
    :param nu: The kinematic viscosity.
    :param tolerance: The near distance law's tolerance.
    :return: The (N,3) velocities and the (3,) singularity counts.
    """
    counts = np.zeros(3, dtype=np.int64)
    velocities = _gpu_kernels.collapsed_velocities_from_ring_vortices_mixed(
        points,
        rings[0],
        rings[1],
        rings[2],
        rings[3],
        strengths,
        r_c0s,
        counts,
        ages=ages,
        nu=nu,
        tolerance=tolerance,
    )
    return velocities, counts


def _relative_error(result: np.ndarray, reference: np.ndarray) -> float:
    """Returns the largest difference between two velocity arrays, relative to the
    reference's peak velocity.

    :param result: The (N,3) velocities to check.
    :param reference: The (N,3) reference velocities.
    :return: The relative error.
    """
    return float(np.abs(result - reference).max() / np.abs(reference).max())


class TestNearDistance(unittest.TestCase):
    """This is a class with functions to test near_distance, the near distance law."""

    def test_law(self) -> None:
        """Test that the near distance is float32's unit roundoff times the extent over
        the tolerance."""
        unit_roundoff = 2.0**-24
        self.assertEqual(_gpu_kernels._FLOAT32_UNIT_ROUNDOFF, unit_roundoff)
        for extent, tolerance in ((1.7, 1e-5), (10.0, 1e-6), (0.05, 1e-3)):
            with self.subTest(extent=extent, tolerance=tolerance):
                self.assertAlmostEqual(
                    _gpu_kernels.near_distance(extent, tolerance),
                    unit_roundoff * extent / tolerance,
                    delta=1e-15,
                )

    def test_default_is_about_six_thousandths_of_the_extent(self) -> None:
        """Test that the default tolerance (1e-5) gives a near distance of about 0.006
        times the extent, about 1 cm for the FAAV's 1.7 m extent."""
        self.assertEqual(_gpu_kernels._MIXED_PRECISION_TOLERANCE, 1e-5)
        self.assertAlmostEqual(_gpu_kernels.near_distance(1.0), 0.00596, delta=0.00001)
        self.assertAlmostEqual(_gpu_kernels.near_distance(1.7), 0.0101, delta=0.0001)

    def test_scales_with_the_extent_and_inversely_with_the_tolerance(self) -> None:
        """Test that doubling the extent doubles the near distance, that a ten times
        smaller tolerance gives a ten times larger one, and that a zero extent gives
        zero."""
        base = _gpu_kernels.near_distance(1.0, 1e-5)
        self.assertAlmostEqual(_gpu_kernels.near_distance(2.0, 1e-5), 2.0 * base)
        self.assertAlmostEqual(_gpu_kernels.near_distance(1.0, 1e-6), 10.0 * base)
        self.assertEqual(_gpu_kernels.near_distance(0.0), 0.0)


class TestPackInputs(unittest.TestCase):
    """This is a class with functions to test _pack_inputs, which runs on the CPU, so
    these tests run on any machine."""

    def setUp(self) -> None:
        """Pack the wing and wake fixture's wake, evaluated at its own corner points."""
        self.fixture = gpu_kernels_fixtures.make_wing_and_wake_fixture()
        self.points = self.fixture["wake_points"]
        self.rings = _rings(self.fixture, "wake_")
        self.n = self.points.shape[0]
        self.m = self.rings[0].shape[0]
        count = 3 * self.n + 21 * self.m
        self.doubles = np.full(count, np.nan)
        self.singles = np.full(count, np.nan, dtype=np.float32)
        self.counts = np.zeros(3, dtype=np.int64)
        self.near_sq = _gpu_kernels._pack_inputs(
            self.points,
            self.rings[0],
            self.rings[1],
            self.rings[2],
            self.rings[3],
            self.fixture["wake_strengths"],
            self.fixture["wake_r_c0s"],
            self.counts,
            self.fixture["wake_ages"],
            1.5e-5,
            1e-5,
            self.doubles,
            self.singles,
        )

    def test_fills_every_value(self) -> None:
        """Test that every float64 and float32 value is written."""
        self.assertFalse(np.isnan(self.doubles).any())
        self.assertFalse(np.isnan(self.singles).any())

    def test_layout_and_terms(self) -> None:
        """Test the points, the vertices, and each ring vortex's and leg's terms against
        their formulas, in the layout the CUDA source reads."""
        n, m = self.n, self.m
        np.testing.assert_array_equal(self.doubles[: 3 * n], self.points.T.ravel())
        vertices = self.doubles[3 * n : 3 * n + 12 * m].reshape(12, m)
        for axis in range(3):
            for vertex in range(4):
                np.testing.assert_array_equal(
                    vertices[4 * axis + vertex], self.rings[vertex][:, axis]
                )
        c1s = self.doubles[3 * n + 12 * m : 3 * n + 13 * m]
        np.testing.assert_allclose(
            c1s, self.fixture["wake_strengths"] / (4.0 * np.pi), rtol=1e-15
        )
        c2s = self.doubles[3 * n + 13 * m : 3 * n + 17 * m].reshape(4, m)
        valid = self.doubles[3 * n + 17 * m : 3 * n + 21 * m].reshape(4, m)
        strengths = self.fixture["wake_strengths"]
        for leg in range(4):
            r0 = np.linalg.norm(self.rings[(leg + 1) % 4] - self.rings[leg], axis=1)
            r_c0 = np.maximum(
                self.fixture["wake_r_c0s"][:, leg],
                _aerodynamics_functions._CORE_FRACTION * r0,
            )
            r_c_sq = (
                r_c0**2
                + _aerodynamics_functions._FOUR_LAMB
                * (1.5e-5 + _aerodynamics_functions._SQUIRE * np.abs(strengths))
                * self.fixture["wake_ages"]
            )
            np.testing.assert_allclose(c2s[leg], r0**2 * r_c_sq, rtol=1e-13)
            np.testing.assert_array_equal(valid[leg], np.ones(m))

    def test_float32_values_are_relative_to_the_points_centroid(self) -> None:
        """Test that the float32 points and vertices are the float64 ones less the
        points' centroid, rounded to float32, and that the float32 terms are the float64
        ones rounded."""
        n, m = self.n, self.m
        origin = self.points.mean(axis=0)
        np.testing.assert_allclose(
            self.singles[: 3 * n].reshape(3, n),
            (self.points - origin).T.astype(np.float32),
            atol=1e-7,
        )
        W = self.singles[3 * n : 3 * n + 12 * m].reshape(12, m)
        for vertex in range(4):
            np.testing.assert_allclose(
                W[vertex], (self.rings[vertex][:, 0] - origin[0]), atol=1e-7
            )
        F = self.singles[3 * n + 12 * m :].reshape(9, m)
        c1s = self.doubles[3 * n + 12 * m : 3 * n + 13 * m]
        np.testing.assert_array_equal(F[0], c1s.astype(np.float32))

    def test_near_distance_follows_the_law(self) -> None:
        """Test that the returned near distance squared is the law's for the extent, the
        largest distance of any point or vertex from the points' centroid."""
        origin = self.points.mean(axis=0)
        extent = max(
            np.linalg.norm(self.points - origin, axis=1).max(),
            max(np.linalg.norm(r - origin, axis=1).max() for r in self.rings),
        )
        self.assertAlmostEqual(
            float(np.sqrt(self.near_sq)),
            _gpu_kernels.near_distance(extent),
            delta=1e-12,
        )

    def test_bounding_spheres_hold_every_vertex_and_the_near_distance(self) -> None:
        """Test that each ring vortex's bounding sphere, less the near distance, still
        holds all four of its vertices."""
        n, m = self.n, self.m
        origin = self.points.mean(axis=0)
        F = self.singles[3 * n + 12 * m :].reshape(9, m).astype(float)
        near = float(np.sqrt(self.near_sq))
        for vertex in range(4):
            distances = np.linalg.norm(self.rings[vertex] - origin - F[5:8].T, axis=1)
            self.assertTrue(np.all(distances + near <= F[8]))

    def test_degenerate_legs_are_counted_as_the_cpu_kernel_counts_them(self) -> None:
        """Test that legs whose vertices coincide get a zero c2 and valid flag and are
        counted, as the CPU kernel counts them."""
        rings = _copy(self.rings)
        rings[1][:5] = rings[0][:5]
        strengths = self.fixture["wake_strengths"]
        r_c0s = self.fixture["wake_r_c0s"]
        ages = self.fixture["wake_ages"]
        count = 3 * self.n + 21 * self.m
        doubles = np.empty(count)
        counts = np.zeros(3, dtype=np.int64)
        _gpu_kernels._pack_inputs(
            self.points,
            rings[0],
            rings[1],
            rings[2],
            rings[3],
            strengths,
            r_c0s,
            counts,
            ages,
            0.0,
            1e-5,
            doubles,
            np.empty(count, dtype=np.float32),
        )
        _, cpu_counts = _cpu(self.points, rings, strengths, r_c0s, ages)
        self.assertEqual(counts[0], 5)
        self.assertEqual(counts[0], cpu_counts[0])
        valid = doubles[3 * self.n + 17 * self.m :].reshape(4, self.m)
        np.testing.assert_array_equal(valid[0, :5], np.zeros(5))
        self.assertEqual(self.counts[0], 0)


class TestNumSlices(unittest.TestCase):
    """This is a class with functions to test _num_slices."""

    def test_fills_the_gpu_with_slices_when_points_are_few(self) -> None:
        """Test that few points get about 8 blocks per multiprocessor of slices, never
        slices shorter than 32 ring vortices, and at least 1 slice."""
        self.assertEqual(_gpu_kernels._num_slices(300, 100_000, 70), 186)
        self.assertEqual(_gpu_kernels._num_slices(300, 640, 70), 20)
        self.assertEqual(_gpu_kernels._num_slices(300, 10, 70), 1)
        self.assertEqual(_gpu_kernels._num_slices(100_000, 100_000, 70), 1)


@unittest.skipUnless(_gpu.available(), "needs CuPy, numba-cuda, and a CUDA GPU")
class TestCollapsedVelocitiesFromRingVorticesMixed(unittest.TestCase):
    """This is a class with functions to test the mixed precision kernel against the CPU
    kernel it replaces, on a machine with a CUDA GPU."""

    fixture: dict[str, np.ndarray]
    bound: _Rings
    wake: _Rings

    @classmethod
    def setUpClass(cls) -> None:
        """Make the wing and wake fixture."""
        cls.fixture = gpu_kernels_fixtures.make_wing_and_wake_fixture()
        cls.bound = _rings(cls.fixture, "bound_")
        cls.wake = _rings(cls.fixture, "wake_")

    def _wake_at(
        self, points: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Returns the CPU and mixed kernels' results for the wake at the points.

        :param points: The (N,3) points.
        :return: The CPU and the mixed precision (velocities, counts).
        """
        arguments = (
            points,
            self.wake,
            self.fixture["wake_strengths"],
            self.fixture["wake_r_c0s"],
            self.fixture["wake_ages"],
            1.5e-5,
        )
        return _cpu(*arguments), _mixed(*arguments)

    def test_wake_on_the_wing_matches_the_cpu_kernel(self) -> None:
        """Test the wake's velocity at the collocation points (the wake on Wing
        influences) against the CPU kernel."""
        (cpu, cpu_counts), (mixed, mixed_counts) = self._wake_at(
            self.fixture["collocation_points"]
        )
        self.assertLess(_relative_error(mixed, cpu), _MIXED_TOLERANCE)
        np.testing.assert_array_equal(mixed_counts, cpu_counts)

    def test_bound_ring_vortices_without_ages_match_the_cpu_kernel(self) -> None:
        """Test the bound ring vortices (no ages, zero core radii) at the collocation
        points, where every point is within a Panel of its own ring vortex's legs."""
        arguments = (
            self.fixture["collocation_points"],
            self.bound,
            self.fixture["bound_strengths"],
            self.fixture["bound_r_c0s"],
            None,
        )
        cpu, cpu_counts = _cpu(*arguments)
        mixed, mixed_counts = _mixed(*arguments)
        self.assertLess(_relative_error(mixed, cpu), _MIXED_TOLERANCE)
        np.testing.assert_array_equal(mixed_counts, cpu_counts)

    def test_wake_on_its_own_corners_matches_the_cpu_kernel(self) -> None:
        """Test the wake at its own corner points (the free wake's convection), where
        every point is exactly on several vertices, so the vertex hits must match the
        CPU kernel's and the near legs carry the result."""
        (cpu, cpu_counts), (mixed, mixed_counts) = self._wake_at(
            self.fixture["wake_points"]
        )
        self.assertLess(_relative_error(mixed, cpu), _MIXED_TOLERANCE)
        self.assertGreater(cpu_counts[1], 0)
        self.assertGreater(cpu_counts[2], 0)
        np.testing.assert_array_equal(mixed_counts, cpu_counts)

    def test_every_leg_in_float64_matches_the_cpu_kernel_to_round_off(self) -> None:
        """Test leg64 directly against the CPU kernel: with a tolerance so tight that
        every pair is near, every leg is evaluated by leg64 (the CPU kernel's float64
        formulas), so the result must match the CPU kernel's to float64 round off, not
        just to the mixed precision tolerance.

        It covers wake legs with ages, nu, and points on their vertices, bound legs, and
        degenerate legs, and, since every point's near list overflows, pass_b's search
        of the slice.
        """
        degenerate = _copy(self.wake)
        degenerate[1][:7] = degenerate[0][:7]
        cases = {
            "wake at its corners": (
                self.fixture["wake_points"],
                self.wake,
                self.fixture["wake_strengths"],
                self.fixture["wake_r_c0s"],
                self.fixture["wake_ages"],
                1.5e-5,
            ),
            "bound at the collocation points": (
                self.fixture["collocation_points"],
                self.bound,
                self.fixture["bound_strengths"],
                self.fixture["bound_r_c0s"],
                None,
                0.0,
            ),
            "wake with degenerate legs": (
                self.fixture["wake_points"],
                degenerate,
                self.fixture["wake_strengths"],
                self.fixture["wake_r_c0s"],
                self.fixture["wake_ages"],
                1.5e-5,
            ),
        }
        for name, arguments in cases.items():
            with self.subTest(case=name):
                cpu, cpu_counts = _cpu(*arguments)
                float64, float64_counts = _mixed(*arguments, tolerance=1e-30)
                # Each point's error relative to its own largest component, so points
                # with small velocities are checked as strictly as the rest.
                scale = np.abs(cpu).max(axis=1, keepdims=True)
                self.assertLess(float((np.abs(float64 - cpu) / scale).max()), 1e-12)
                np.testing.assert_array_equal(float64_counts, cpu_counts)

    def test_every_leg_in_float32_errs_only_by_float32_rounding(self) -> None:
        """Test leg32 directly against the CPU kernel: single ring vortices (so no long
        float32 sum) at single points, every pair in float32 (a tolerance so loose that.

        nothing is near), each error within 10 times the near distance law's absolute
        error scale for a pair at distance d, (|strength| / 4 pi) * u * R / d^2, which
        float32 rounding of the coordinates forces on any float32 evaluation (u
        float32's unit roundoff, R the extent from the rounding origin).

        The rings span 1 mm to 10 cm, the points 0.03 to 300 ring sizes away, with
        random cores and ages, which covers both of leg32's branches (c_3 >= 0 and < 0).
        Measured (experimental/m6/leg32_bound.py), leg32's largest error is about 2.5
        times the scale, the same as a NumPy float32 evaluation of the CPU kernel's
        exact formulas, so leg32's choices for speed cost no accuracy.
        """
        generator = np.random.default_rng(7)
        unit_roundoff = _gpu_kernels._FLOAT32_UNIT_ROUNDOFF
        offsets = np.array(
            [[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0]]
        )
        largest = 0.0
        for _ in range(200):
            center = generator.uniform(-1.0, 1.0, 3)
            size = 10.0 ** generator.uniform(-3.0, -1.0)
            corners = (
                center + size * offsets + generator.normal(0.0, 0.1 * size, (4, 3))
            )
            rings: _Rings = (
                corners[0:1].copy(),
                corners[1:2].copy(),
                corners[2:3].copy(),
                corners[3:4].copy(),
            )
            direction = generator.normal(size=3)
            direction /= np.linalg.norm(direction)
            point = center + size * 10.0 ** generator.uniform(-1.5, 2.5) * direction
            # A second, far point moves the rounding origin away, so R is large.
            points = np.vstack([point, point + generator.uniform(-2.0, 2.0, 3)])
            strength = generator.uniform(0.5, 2.0)
            arguments = (
                points,
                rings,
                np.array([strength]),
                np.full((1, 4), 0.03 * size * generator.uniform(0.0, 1.0)),
                np.array([generator.uniform(0.0, 0.05)]),
                1.5e-5,
            )
            cpu, _ = _cpu(*arguments)
            float32, _ = _mixed(*arguments, tolerance=1e3)
            origin = points.mean(axis=0)
            extent = max(
                np.linalg.norm(points - origin, axis=1).max(),
                np.linalg.norm(corners - origin, axis=1).max(),
            )
            for index in range(2):
                distance = min(
                    float(
                        np.linalg.norm(
                            points[index]
                            - (
                                start
                                + np.clip(
                                    np.dot(points[index] - start, end - start)
                                    / np.dot(end - start, end - start),
                                    0.0,
                                    1.0,
                                )
                                * (end - start)
                            )
                        )
                    )
                    for start, end in zip(corners, np.roll(corners, -1, axis=0))
                )
                scale = strength / (4.0 * np.pi) * unit_roundoff * extent / distance**2
                error = float(np.linalg.norm(float32[index] - cpu[index]))
                largest = max(largest, error / scale)
        self.assertLess(largest, 10.0)

    def test_near_pairs_need_the_near_distance_law(self) -> None:
        """Test that a point a hair (0.2 mm) off a bound leg's middle matches the CPU
        kernel with the law's tolerance, and that with a tolerance so loose that no pair
        is near (all float32), it errs by far more, so the law's float64 pairs matter.

        It uses a bound leg, whose core is only the kernels' numerical floor: a wake
        leg's core (here 6 mm) already keeps float32 accurate at that distance, which
        the law ignores (so the law is conservative there).
        """
        midpoint = 0.5 * (self.bound[1][17] + self.bound[2][17])
        points = np.vstack(
            [midpoint + np.array([0.0, 0.0, 2e-4]), self.fixture["collocation_points"]]
        )
        arguments = (
            points,
            self.bound,
            self.fixture["bound_strengths"],
            self.fixture["bound_r_c0s"],
            None,
        )
        cpu, _ = _cpu(*arguments)
        mixed, _ = _mixed(*arguments)
        all_float32, _ = _mixed(*arguments, tolerance=1e3)
        error = np.abs(mixed[0] - cpu[0]).max() / np.abs(cpu[0]).max()
        float32_error = np.abs(all_float32[0] - cpu[0]).max() / np.abs(cpu[0]).max()
        self.assertLess(error, _MIXED_TOLERANCE)
        self.assertGreater(float32_error, 10.0 * error)

    def test_a_full_near_list_searches_the_slice_again(self) -> None:
        """Test a point with more near legs in one slice than its near list holds, which
        makes the second pass search the slice again, against the CPU kernel."""
        cluster = gpu_kernels_fixtures.make_cluster_fixture()
        rings = _rings(cluster, "")
        arguments = (
            cluster["points"],
            rings,
            cluster["strengths"],
            cluster["r_c0s"],
            None,
        )
        cpu, cpu_counts = _cpu(*arguments)
        mixed, mixed_counts = _mixed(*arguments)
        np.testing.assert_allclose(
            mixed, cpu, rtol=1e-12, atol=1e-12 * np.abs(cpu).max()
        )
        np.testing.assert_array_equal(mixed_counts, cpu_counts)

    def test_degenerate_legs_match_the_cpu_kernel(self) -> None:
        """Test ring vortices with coincident vertices: the same velocities and the same
        counts as the CPU kernel."""
        wake = _copy(self.wake)
        wake[1][:7] = wake[0][:7]
        arguments = (
            self.fixture["wake_points"],
            wake,
            self.fixture["wake_strengths"],
            self.fixture["wake_r_c0s"],
            self.fixture["wake_ages"],
        )
        cpu, cpu_counts = _cpu(*arguments)
        mixed, mixed_counts = _mixed(*arguments)
        self.assertEqual(cpu_counts[0], 7)
        self.assertLess(_relative_error(mixed, cpu), _MIXED_TOLERANCE)
        np.testing.assert_array_equal(mixed_counts, cpu_counts)

    def test_deterministic(self) -> None:
        """Test that the same inputs give the same bits."""
        _, (first, _) = self._wake_at(self.fixture["wake_points"])
        _, (second, _) = self._wake_at(self.fixture["wake_points"])
        np.testing.assert_array_equal(first, second)

    def test_counts_accumulate(self) -> None:
        """Test that the singularity counts are added to, not overwritten."""
        counts = np.array([100, 200, 300], dtype=np.int64)
        _gpu_kernels.collapsed_velocities_from_ring_vortices_mixed(
            self.fixture["wake_points"],
            self.wake[0],
            self.wake[1],
            self.wake[2],
            self.wake[3],
            self.fixture["wake_strengths"],
            self.fixture["wake_r_c0s"],
            counts,
            ages=self.fixture["wake_ages"],
        )
        (_, cpu_counts), _ = self._wake_at(self.fixture["wake_points"])
        np.testing.assert_array_equal(counts, cpu_counts + [100, 200, 300])

    def test_no_points_or_no_ring_vortices(self) -> None:
        """Test that no points give a (0,3) result, that no ring vortices give zeros,
        and that the degenerate legs are still counted with no points, as on the CPU."""
        wake = _copy(self.wake)
        wake[1][:3] = wake[0][:3]
        arguments = (
            np.zeros((0, 3)),
            wake,
            self.fixture["wake_strengths"],
            self.fixture["wake_r_c0s"],
            self.fixture["wake_ages"],
        )
        mixed, mixed_counts = _mixed(*arguments)
        _, cpu_counts = _cpu(*arguments)
        self.assertEqual(mixed.shape, (0, 3))
        np.testing.assert_array_equal(mixed_counts, cpu_counts)
        empty = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
        mixed, mixed_counts = _mixed(
            self.fixture["wake_points"], empty, np.zeros(0), np.zeros((0, 4)), None
        )
        np.testing.assert_array_equal(
            mixed, np.zeros((self.fixture["wake_points"].shape[0], 3))
        )
        np.testing.assert_array_equal(mixed_counts, np.zeros(3, dtype=np.int64))

    def test_a_larger_call_grows_the_workspace(self) -> None:
        """Test that a call larger than the workspace's buffers grows them, clears the
        call plans made on the old buffers, and still matches the CPU kernel, and that a
        smaller call after it reuses the grown buffers."""
        _gpu_kernels._workspace = None
        self._wake_at(self.fixture["collocation_points"])
        workspace = _gpu_kernels._workspace
        assert workspace is not None
        assert workspace.host_inputs is not None
        small_size = workspace.host_inputs.size
        small_device = workspace.device_inputs
        (cpu, _), (mixed, _) = self._wake_at(self.fixture["wake_points"])
        assert workspace.host_inputs is not None
        self.assertGreater(workspace.host_inputs.size, small_size)
        self.assertIsNot(workspace.device_inputs, small_device)
        self.assertEqual(len(workspace.plans), 1)
        self.assertLess(_relative_error(mixed, cpu), _MIXED_TOLERANCE)
        large_host = workspace.host_inputs
        large_device = workspace.device_inputs
        large_work = workspace.device_work
        self._wake_at(self.fixture["collocation_points"])
        self.assertIs(workspace.host_inputs, large_host)
        self.assertIs(workspace.device_inputs, large_device)
        self.assertIs(workspace.device_work, large_work)

    def test_returned_arrays_are_not_overwritten_by_later_calls(self) -> None:
        """Test that each call returns its own array, not a view of the reused pinned
        result buffer: a later call of the same shape, with other strengths, leaves an
        earlier result unchanged, and reuses the same call plan."""
        points = self.fixture["collocation_points"]
        strengths = self.fixture["wake_strengths"]
        first, _ = _mixed(
            points,
            self.wake,
            strengths,
            self.fixture["wake_r_c0s"],
            self.fixture["wake_ages"],
        )
        kept = first.copy()
        workspace = _gpu_kernels._workspace
        assert workspace is not None
        plan = workspace.plans[(points.shape[0], strengths.shape[0])]
        second, _ = _mixed(
            points,
            self.wake,
            2.0 * strengths,
            self.fixture["wake_r_c0s"],
            self.fixture["wake_ages"],
        )
        np.testing.assert_array_equal(first, kept)
        self.assertFalse(np.array_equal(second, first))
        self.assertIs(workspace.plans[(points.shape[0], strengths.shape[0])], plan)

    def test_interleaved_call_shapes_give_the_same_results(self) -> None:
        """Test that calls of different shapes in turn (as a run makes them) each give
        the same bits as the first call of their shape, so no call plan's views are
        disturbed by another's."""
        shapes = [
            (self.fixture["collocation_points"], self.wake),
            (self.fixture["wake_points"], self.wake),
            (self.fixture["collocation_points"], self.bound),
        ]

        def run(index: int) -> np.ndarray:
            points, rings = shapes[index]
            prefix = "wake" if rings is self.wake else "bound"
            velocities, _ = _mixed(
                points,
                rings,
                self.fixture[f"{prefix}_strengths"],
                self.fixture[f"{prefix}_r_c0s"],
                self.fixture["wake_ages"] if prefix == "wake" else None,
            )
            return velocities

        firsts = [run(index) for index in range(len(shapes))]
        for index in (2, 0, 1, 1, 0, 2):
            np.testing.assert_array_equal(run(index), firsts[index])


@unittest.skipUnless(_gpu.available(), "needs CuPy, numba-cuda, and a CUDA GPU")
class TestWingWingInfluenceColumns(unittest.TestCase):
    """This is a class with functions to test the GPU's float64 Wing Wing influence
    kernel against the CPU calculation it replaces (the expanded kernel, then the dot
    products with the normals), which it must match bit for bit, on a machine with a
    CUDA GPU."""

    fixture: dict[str, np.ndarray]
    bound: _Rings
    normals: np.ndarray

    @classmethod
    def setUpClass(cls) -> None:
        """Make the wing fixture and random unit normals at its collocation points."""
        cls.fixture = gpu_kernels_fixtures.make_wing_and_wake_fixture()
        cls.bound = _rings(cls.fixture, "bound_")
        generator = np.random.default_rng(3)
        normals = generator.normal(size=(cls.fixture["collocation_points"].shape[0], 3))
        cls.normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)

    @staticmethod
    def _both(
        points: np.ndarray,
        normals: np.ndarray,
        rings: _Rings,
        strengths: np.ndarray,
        r_c0s: np.ndarray,
        nu: float,
        columns: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns the CPU's and the GPU's influences and singularity counts.

        :param points: The (N,3) points.
        :param normals: The (N,3) unit normals.
        :param rings: The back right, front right, front left, and back left vertices.
        :param strengths: The (M,) strengths.
        :param r_c0s: The (M,4) initial core radii.
        :param nu: The kinematic viscosity.
        :param columns: The ring vortices whose columns to find, or None for all.
        :return: The CPU and GPU influences, then the CPU and GPU counts.
        """
        indices = np.arange(strengths.shape[0]) if columns is None else columns
        cpu_counts = np.zeros(3, dtype=np.int64)
        velocities = _aerodynamics_functions.expanded_velocities_from_ring_vortices(
            points,
            rings[0][indices],
            rings[1][indices],
            rings[2][indices],
            rings[3][indices],
            strengths[indices],
            r_c0s[indices],
            cpu_counts,
            ages=None,
            nu=nu,
        )
        cpu = np.einsum("...k,...k->...", velocities, np.expand_dims(normals, axis=1))
        gpu_counts = np.zeros(3, dtype=np.int64)
        gpu = _gpu_kernels.wing_wing_influence_columns(
            points,
            normals,
            rings[0],
            rings[1],
            rings[2],
            rings[3],
            strengths,
            r_c0s,
            gpu_counts,
            nu=nu,
            columns=columns,
        )
        return cpu, gpu, cpu_counts, gpu_counts

    def _assert_bit_for_bit(
        self,
        cpu: np.ndarray,
        gpu: np.ndarray,
        cpu_counts: np.ndarray,
        gpu_counts: np.ndarray,
    ) -> None:
        """Asserts the influences are bit for bit equal (as unsigned integers, so even
        -0.0 and 0.0 differ) and the counts are equal.

        :param cpu: The CPU influences.
        :param gpu: The GPU influences.
        :param cpu_counts: The CPU counts.
        :param gpu_counts: The GPU counts.
        :return: None
        """
        self.assertEqual(gpu.shape, cpu.shape)
        np.testing.assert_array_equal(gpu.view(np.uint64), cpu.view(np.uint64))
        np.testing.assert_array_equal(gpu_counts, cpu_counts)

    def test_every_column_on_the_wing(self) -> None:
        """Test the full matrix on the fixture's wing, with zero cores (the numerical
        floor) and with nonzero cores and nu, bit for bit."""
        m = self.bound[0].shape[0]
        for r_c0, nu in ((0.0, 0.0), (0.006, 1.5e-5)):
            with self.subTest(r_c0=r_c0, nu=nu):
                self._assert_bit_for_bit(
                    *self._both(
                        self.fixture["collocation_points"],
                        self.normals,
                        self.bound,
                        np.ones(m),
                        np.full((m, 4), r_c0),
                        nu,
                        None,
                    )
                )

    def test_a_subset_of_columns_in_any_order(self) -> None:
        """Test a subset of the columns, out of order and with a repeat, as the solver's
        changed columns, bit for bit: column c is ring vortex columns[c]'s."""
        m = self.bound[0].shape[0]
        self._assert_bit_for_bit(
            *self._both(
                self.fixture["collocation_points"],
                self.normals,
                self.bound,
                np.ones(m),
                np.zeros((m, 4)),
                0.0,
                np.array([40, 3, 17, 3, 5]),
            )
        )

    def test_a_solver_s_real_geometry(self) -> None:
        """Test the full matrix on a solved problem's real collocation points, unit
        normals, and bound ring vortices (with its trailing edge core radii), bit for
        bit.

        It is the case that showed the dot product's order mattered: NumPy's einsum adds
        the three terms as (x + z) + y.
        """
        solver = solver_fixtures.make_unsteady_ring_solver_fixture()
        solver.run(prescribed_wake=True, show_progress=False)
        rings: _Rings = (
            solver.stackBrbrvp_GP1_CgP1,
            solver.stackFrbrvp_GP1_CgP1,
            solver.stackFlbrvp_GP1_CgP1,
            solver.stackBlbrvp_GP1_CgP1,
        )
        m = rings[0].shape[0]
        r_c0s = np.zeros((m, 4))
        r_c0s[: m // 2, 3] = 0.003
        self._assert_bit_for_bit(
            *self._both(
                solver.stackCpp_GP1_CgP1,
                solver.stackUnitNormals_GP1,
                rings,
                np.ones(m),
                r_c0s,
                1.5e-5,
                None,
            )
        )

    def test_degenerate_legs_and_points_on_vertices(self) -> None:
        """Test degenerate legs and points exactly on vertices: the same influences and
        the same counts (degenerate legs, start vertex hits, end vertex hits)."""
        rings = _copy(self.bound)
        rings[1][:3] = rings[0][:3]
        points = np.vstack(
            [self.fixture["collocation_points"], rings[0][:5], rings[2][7:9]]
        )
        generator = np.random.default_rng(5)
        normals = generator.normal(size=(points.shape[0], 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        m = rings[0].shape[0]
        cpu, gpu, cpu_counts, gpu_counts = self._both(
            points, normals, rings, np.ones(m), np.zeros((m, 4)), 0.0, None
        )
        self.assertEqual(cpu_counts[0], 3)
        self.assertGreater(cpu_counts[1], 0)
        self.assertGreater(cpu_counts[2], 0)
        self._assert_bit_for_bit(cpu, gpu, cpu_counts, gpu_counts)

    def test_no_points_or_no_columns(self) -> None:
        """Test that no points or no columns give an empty result of the right shape,
        and that the degenerate legs are still counted with no points, as on the CPU."""
        rings = _copy(self.bound)
        rings[1][:2] = rings[0][:2]
        m = rings[0].shape[0]
        cpu, gpu, cpu_counts, gpu_counts = self._both(
            np.zeros((0, 3)),
            np.zeros((0, 3)),
            rings,
            np.ones(m),
            np.zeros((m, 4)),
            0.0,
            None,
        )
        self.assertEqual(gpu.shape, (0, m))
        np.testing.assert_array_equal(gpu_counts, cpu_counts)
        _, gpu, _, _ = self._both(
            self.fixture["collocation_points"],
            self.normals,
            rings,
            np.ones(m),
            np.zeros((m, 4)),
            0.0,
            np.zeros(0, dtype=np.int64),
        )
        self.assertEqual(gpu.shape, (self.fixture["collocation_points"].shape[0], 0))


if __name__ == "__main__":
    unittest.main()
