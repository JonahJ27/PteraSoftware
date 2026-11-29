"""Contains the GPU version of the collapsed ring vortex kernel, in mixed precision, and
the near distance law that decides which of its pairs need float64.

**What it computes.** The same thing as the CPU's
_aerodynamics_functions.collapsed_velocities_from_ring_vortices: the total velocity that
M ring vortices induce at each of N points. Each ring vortex has four straight legs
(right, front, left, back), and each leg induces a velocity at each point by the
Biot-Savart law with a vortex core. So the work is N * M * 4 leg evaluations, summed per
point. In a free flight run that is about 6 billion leg evaluations, about half of the
run's time on the CPU.

**Why mixed precision.** A consumer GPU runs float64 at about 1/64 of its float32 speed
(the RTX 5070 Ti: 0.58 against 19.5 TFLOPS), so a float64 GPU kernel is slower than the
CPU kernel. float32 is accurate enough for almost every leg, but not for legs very close
to the point, where the induced velocity changes quickly with position and float32's
rounding of the coordinates matters. So this kernel evaluates every point and leg pair
in float32, except the pairs closer than the near distance (see near_distance), which it
evaluates in float64 with exactly the CPU kernel's formulas. On the FAAV about 0.03% to
0.14% of the pairs are near.

**How a call runs** (collapsed_velocities_from_ring_vortices_mixed):

1. On the CPU, _pack_inputs computes each ring vortex's and leg's terms with the CPU
   kernel's own formulas (its c1, c2, and valid flags, and the degenerate leg count),
   moves the coordinates to an origin at the points' centroid, rounds them to float32,
   finds each ring vortex's bounding sphere, and writes all of it into one pinned
   buffer, which is copied to the GPU in one copy.
2. On the GPU, pass_a evaluates every leg in float32 and sums them per point, but leaves
   out the near legs, whose indices it records in a short list per point.
3. On the GPU, pass_b evaluates each point's listed near legs in float64 (the CPU
   kernel's formulas on the float64 coordinates) and adds them, counting the vertex hits
   as the CPU kernel does.
4. On the GPU, reduce_slices adds each point's partial sums (the ring vortices are split
   into slices so that a call with few points still fills the GPU), writing the result
   straight into pinned host memory, so nothing is copied back.

**How it mimics the CPU kernel.** The CUDA source uses the CPU kernel's names
(_aerodynamics_functions._ring_vortex_leg): r1 and r2 are the vectors from the point to
a leg's start and end vertices and r1 and r2 also their lengths, r0 the vector along the
leg, r3 = r1 x r0, c_3 = r1 . r2, and c_4 the factor that multiplies r3 to give the
leg's velocity. The float64 leg function (leg64) evaluates these in the CPU kernel's
order, so a near leg's velocity equals the CPU's to round off. The float32 leg function
(leg32) uses the same formulas, with the numerator's division folded into the
denominator, so it divides once instead of twice. A leg is never on the CPU's float64
path in one kernel and dropped in the other: exactly the legs the CPU sums are summed
here, each in one precision.

Nothing here imports CuPy at module import time: the kernels are compiled the first time
they're used, through _gpu.require, so this module can be imported on machines without
the GPU libraries.
"""

from __future__ import annotations

import importlib.resources
import math
from typing import Any, NamedTuple

import numpy as np
from numba import njit

from . import _gpu
from ._aerodynamics_functions import (
    _CORE_FRACTION,
    _EPS,
    _FOUR_LAMB,
    _FOUR_PI,
    _SQUIRE,
)

# float32's unit roundoff, the largest relative error of rounding one number to float32
# (half of float32's machine epsilon, so 2^-24, about 5.96e-8).
_FLOAT32_UNIT_ROUNDOFF = float(np.finfo(np.float32).eps) / 2.0

# The near distance law's tolerance: the largest estimated relative error of one point
# and leg pair's float32 evaluation that is accepted. See near_distance for the law and
# its measurements. A tighter tolerance widens the float64 zone and slows the kernel
# with little gain: at 1e-6 the zone is 10 times wider (about 10 cm on the FAAV), the
# kernel 2.8 times slower, the median error 7 times smaller, but the largest error only
# 1.8 times smaller, since the float32 sums of the far legs set a floor near 1e-6 of the
# peak velocity (experimental/m6/tolerance_sweep.py).
_MIXED_PRECISION_TOLERANCE = 1e-5

# The relative and absolute (in multiples of float32's unit roundoff times the extent)
# margins added to each ring vortex's bounding sphere, so that the float32 rounding of
# the sphere test itself can't call a ring vortex far when one of its legs is within the
# near distance. They only affect speed (a larger sphere sends a few more ring vortices
# to the per leg test), never which legs are near.
_SPHERE_RELATIVE_MARGIN = 1e-4
_SPHERE_ROUNDOFF_MARGIN = 16.0

# The number of threads per block, and the number of ring vortices each block loads into
# shared memory at a time (a tile). _kernels passes it to the CUDA source as THREADS.
_THREADS = 128

# The number of near legs each point records per slice of ring vortices in pass_a. A
# point with more (rare: the unit tests make one on purpose) makes pass_b search its
# slice again. _kernels passes it to the CUDA source as LIST.
_NEAR_LIST_LENGTH = 32

# The number of blocks per multiprocessor the launch aims for, by splitting the ring
# vortices into slices when there are too few points to fill the GPU.
_BLOCKS_PER_MULTIPROCESSOR = 8

# The fewest ring vortices per slice. Fewer would spend more time on each slice's fixed
# work (loading the points, writing the partial sums) than on its ring vortices.
_MIN_SLICE_LENGTH = 32

# The name of the file holding the CUDA source of the kernel's three passes, next to
# this module. It is CUDA C++ (C++ with GPU extensions), which _kernels reads and
# compiles at run time. Its header comment explains the CUDA keywords, the arrays the
# kernels read, and their thread layout, and each function's comment explains it and how
# it differs from the CPU kernel.
_CUDA_SOURCE_FILE = "_gpu_kernels.cu"

# The compiled CUDA module's kernels (pass_a, pass_b, reduce_slices) and the GPU's
# multiprocessor count, once compiled, and None until then.
_compiled: tuple[Any, Any, Any, int] | None = None


def _kernels() -> tuple[Any, Any, Any, int]:
    """Returns the compiled kernels and the GPU's multiprocessor count, compiling them
    the first time.

    It exists so the kernels are compiled once per process, and only when the GPU is
    used.

    It reads _gpu_kernels.cu (the CUDA source, next to this module), and cupy.RawModule
    compiles it with NVRTC, defining THREADS and LIST from _THREADS and
    _NEAR_LIST_LENGTH. Then module.get_function returns a Python callable for one of its
    __global__ functions. Calling it launches that kernel: kernel(grid, block,
    arguments), where grid is the number of blocks along x (and y), block the number of
    threads per block, and arguments a tuple matching the kernel's C parameters in
    order. CuPy arrays are passed as pointers to their GPU memory, and scalars must have
    the C parameter's exact type (np.int32 for int, np.float32 for float), since a plain
    Python number would be passed as a 64 bit value. The launch returns at once; the GPU
    runs the kernel in the background, in launch order, and a copy back to the CPU waits
    for it.

    --use_fast_math makes the float32 square roots and divisions the GPU's fast
    approximate ones, and flushes float32 values below about 1e-38 to zero. It doesn't
    change any float64 operation, or the near and bounding sphere tests, which use round
    to nearest intrinsics.

    :return: A tuple of the pass_a, pass_b, and reduce_slices kernels, and the GPU's
        multiprocessor count.
    """
    global _compiled
    if _compiled is None:
        cupy, _ = _gpu.require()
        source = (
            importlib.resources.files("pterasoftware")
            .joinpath(_CUDA_SOURCE_FILE)
            .read_text(encoding="utf-8")
        )
        module = cupy.RawModule(
            code=source,
            options=(
                "--use_fast_math",
                f"-DTHREADS={_THREADS}",
                f"-DLIST={_NEAR_LIST_LENGTH}",
            ),
        )
        multiprocessors = int(
            cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)[
                "multiProcessorCount"
            ]
        )
        _compiled = (
            module.get_function("pass_a"),
            module.get_function("pass_b"),
            module.get_function("reduce_slices"),
            multiprocessors,
        )
    return _compiled


# Compiled with Numba so that _pack_inputs (also compiled) can call it: compiled code
# can only call compiled functions. Python code calls it the usual way.
@njit(cache=True)
def near_distance(
    extent: float, tolerance: float = _MIXED_PRECISION_TOLERANCE
) -> float:
    """Returns the near distance: the distance from a leg within which the mixed
    precision kernel evaluates that leg in float64.

    It exists to give the mixed precision kernel one rule, derived from float32's
    rounding error, that holds for any geometry and scale, instead of a fixed distance
    tuned to one vehicle. It is the only place the law is written: _pack_inputs calls it
    on each call's extent.

    **The law.** The kernel rounds the points' and the vertices' coordinates to float32
    relative to an origin (the points' centroid), so each coordinate is off by up to
    float32's unit roundoff (u, about 5.96e-8) times its distance from the origin, at
    most u times the extent R. A leg's induced velocity at a point a distance d from the
    leg varies over a length of about d, so a position error of u * R changes it by a
    relative error of about u * R / d. Everything after the rounding (the differences,
    the cross products, the division) adds only a few more u. So a pair is evaluated in
    float64 when u * R / d exceeds the tolerance tau, which is when d is below

        d_near = u * R / tau.

    With the default tau of 1e-5, d_near is about 0.006 R: about 1 cm for the FAAV's
    domain (R about 1.7 m, the wing and its two flap wake).

    **Measurements** (experimental/cuda_proto/law_sweep.py, on recorded kernel calls of
    the FAAV at hover, 1, 3, and 6 m/s and of the pterosaur example): with tau = 1e-5,
    0.03% to 0.14% of legs are float64, and the kernel's error is 3e-6 to 5e-6 of the
    call's peak velocity in every case. Two other rules were tried and rejected: a near
    distance of a few core radii (errors up to 5e-4, because a small core doesn't bound
    the rounding error of a pair a few millimeters from a leg) and of a few leg lengths
    (accurate, but up to 27% of legs in float64, because the long wake legs pull in far
    points). A tau of 1e-6 made the kernel 1.7 to 2.5 times slower with no gain in the
    free flight results.

    The law ignores the core radius, which only makes it conservative: a core can only
    lower a near pair's sensitivity.

    :param extent: The largest distance of any point or vertex from the rounding origin.
        It must be a non negative float. The units are in meters.
    :param tolerance: The largest estimated relative error of one pair's float32
        evaluation that is accepted. It must be a positive float. It is dimensionless.
        The default is 1e-5.
    :return: The near distance. The units are in meters.
    """
    return _FLOAT32_UNIT_ROUNDOFF * extent / tolerance


@njit(cache=True, fastmath={"contract"}, error_model="numpy")
def _pack_inputs(
    stackP_GP1_CgP1: np.ndarray,
    stackBrrvp_GP1_CgP1: np.ndarray,
    stackFrrvp_GP1_CgP1: np.ndarray,
    stackFlrvp_GP1_CgP1: np.ndarray,
    stackBlrvp_GP1_CgP1: np.ndarray,
    strengths: np.ndarray,
    r_c0s: np.ndarray,
    singularity_counts: np.ndarray,
    ages: np.ndarray,
    nu: float,
    tolerance: float,
    doubles: np.ndarray,
    singles: np.ndarray,
) -> float:
    """Writes every input of the GPU kernel's passes into two host arrays, which the
    caller copies to the GPU at once, and counts the degenerate legs.

    It replaces, for the GPU kernel, the first loops of
    _aerodynamics_functions._collapsed_velocities_from_ring_vortices_vectorized (which
    build its ringVertices, ring_c1, leg_c2, and leg_valid arrays), with the same
    formulas in the same order, so its terms and its count of degenerate legs are the
    CPU kernel's. It exists because those loops are inside the CPU kernel, which returns
    only velocities, and because doing all of the GPU kernel's preparation in one
    compiled function, into one buffer, makes one copy to the GPU per call instead of
    one per array (which cost about 0.15 ms per call, on calls that take about 0.3 ms).

    The layouts are those the header comment of _gpu_kernels.cu gives, with num_points
    points and num_rings ring vortices. doubles holds, in order, rowsP_GP1_CgP1 (3 *
    num_points values), rowsRvp_GP1_CgP1 (12 * num_rings), c1s (num_rings), c2s (4 *
    num_rings), and valid (4 * num_rings). singles holds rowsP_GP1_Ro (3 * num_points),
    rowsRvp_GP1_Ro (12 * num_rings), and float_terms (9 * num_rings). Each rows array
    holds one component per row (the rows prefix, see docs/AXES_POINTS_AND_FRAMES.md),
    and the _Ro ones are relative to the rounding origin (the points' centroid, also
    there).

    :param stackP_GP1_CgP1: A (N,3) ndarray of floats representing the positions of N
        points (in the first Airplane's geometry axes, relative to the first Airplane's
        CG). N must be positive. The units are in meters.
    :param stackBrrvp_GP1_CgP1: A (M,3) ndarray of floats representing the positions of
        M ring vortices' back right vertices (in the first Airplane's geometry axes,
        relative to the first Airplane's CG). The units are in meters.
    :param stackFrrvp_GP1_CgP1: The same for their front right vertices.
    :param stackFlrvp_GP1_CgP1: The same for their front left vertices.
    :param stackBlrvp_GP1_CgP1: The same for their back left vertices.
    :param strengths: A (M,) ndarray of floats representing the ring vortices'
        strengths. The units are in meters squared per second.
    :param r_c0s: A (M,4) ndarray of floats representing the initial core radii of the
        ring vortices' right, front, left, and back legs. The units are in meters.
    :param singularity_counts: A (3,) ndarray of int64. Index 0 (degenerate legs) is
        incremented in place.
    :param ages: A (M,) ndarray of floats representing the ring vortices' ages. The
        units are in seconds.
    :param nu: The kinematic viscosity. The units are in meters squared per second.
    :param tolerance: The near distance law's tolerance (see near_distance).
    :param doubles: A (3N+21M,) ndarray of float64 that this fills.
    :param singles: A (3N+21M,) ndarray of float32 that this fills.
    :return: The near distance squared. The units are in meters squared.
    """
    num_points = stackP_GP1_CgP1.shape[0]
    num_rings = strengths.shape[0]

    # Views of the two buffers, one per array the CUDA source reads (see the comment at
    # the top of _gpu_kernels.cu for each one's meaning). Writing into a view writes
    # into the buffer, so nothing is copied.
    rowsP_GP1_CgP1 = doubles[0 : 3 * num_points].reshape((3, num_points))
    rowsRvp_GP1_CgP1 = doubles[
        3 * num_points : 3 * num_points + 12 * num_rings
    ].reshape((12, num_rings))
    c1s = doubles[3 * num_points + 12 * num_rings : 3 * num_points + 13 * num_rings]
    c2s = doubles[
        3 * num_points + 13 * num_rings : 3 * num_points + 17 * num_rings
    ].reshape((4, num_rings))
    valid = doubles[
        3 * num_points + 17 * num_rings : 3 * num_points + 21 * num_rings
    ].reshape((4, num_rings))
    rowsP_GP1_Ro = singles[0 : 3 * num_points].reshape((3, num_points))
    rowsRvp_GP1_Ro = singles[3 * num_points : 3 * num_points + 12 * num_rings].reshape(
        (12, num_rings)
    )
    float_terms = singles[
        3 * num_points + 12 * num_rings : 3 * num_points + 21 * num_rings
    ].reshape((9, num_rings))

    # The CPU kernel's vertices and terms, with its formulas in its order (these two
    # loops are _collapsed_velocities_from_ring_vortices_vectorized's first two): each
    # ring vortex's four vertices and its c1, then each leg's length r0, its core radius
    # (at least _CORE_FRACTION of its length, grown with the ring vortex's age by Lamb's
    # and Squire's terms), and its c2 = r0^2 * r_c^2. A leg shorter than _EPS is
    # degenerate: it is counted, and keeps a zero c2 and valid flag, so it contributes
    # nothing and counts no vertex hits, as on the CPU.
    #
    # rowsRvp_GP1_CgP1 holds all three components: rows 0 to 3 are the four vertices' x
    # components, rows 4 to 7 their y components, and rows 8 to 11 their z components.
    # So it is the CPU's ringVerticesX_GP1_CgP1, ringVerticesY_GP1_CgP1, and
    # ringVerticesZ_GP1_CgP1 stacked in one array, which reaches the GPU in one copy.
    #
    # The vertices of each ring vortex are numbered 0 back right, 1 front right, 2 front
    # left, and 3 back left. Leg k runs from vertex k to vertex (k + 1) % 4, so legs 0
    # to 3 are the right, front, left, and back legs, as on the CPU.
    for vortex_id in range(num_rings):
        # Copy the ring vortex's four vertices into their rows: vertex v's x component
        # goes in row v, its y component in row 4 + v, and its z component in row 8 + v.
        for axis in range(3):
            rowsRvp_GP1_CgP1[4 * axis, vortex_id] = stackBrrvp_GP1_CgP1[vortex_id, axis]
            rowsRvp_GP1_CgP1[4 * axis + 1, vortex_id] = stackFrrvp_GP1_CgP1[
                vortex_id, axis
            ]
            rowsRvp_GP1_CgP1[4 * axis + 2, vortex_id] = stackFlrvp_GP1_CgP1[
                vortex_id, axis
            ]
            rowsRvp_GP1_CgP1[4 * axis + 3, vortex_id] = stackBlrvp_GP1_CgP1[
                vortex_id, axis
            ]

        # c1 depends only on the ring vortex's strength, so it is the same for all four
        # legs and is computed once per ring vortex, with the CPU's expression.
        c1s[vortex_id] = strengths[vortex_id] / _FOUR_PI

    for leg in range(4):
        end_vertex = (leg + 1) % 4
        for vortex_id in range(num_rings):
            # Start each leg as degenerate (c2 = 0.0 and valid = 0.0), as the CPU's
            # zeroed leg_c2 and leg_valid arrays do. The buffer is reused across calls,
            # so these entries must be cleared here.
            c2s[leg, vortex_id] = 0.0
            valid[leg, vortex_id] = 0.0

            # The r0_GP1 vector goes from the leg's start vertex to its end vertex (in
            # the first Airplane's geometry axes).
            r0X_GP1 = (
                rowsRvp_GP1_CgP1[end_vertex, vortex_id]
                - rowsRvp_GP1_CgP1[leg, vortex_id]
            )
            r0Y_GP1 = (
                rowsRvp_GP1_CgP1[4 + end_vertex, vortex_id]
                - rowsRvp_GP1_CgP1[4 + leg, vortex_id]
            )
            r0Z_GP1 = (
                rowsRvp_GP1_CgP1[8 + end_vertex, vortex_id]
                - rowsRvp_GP1_CgP1[8 + leg, vortex_id]
            )
            r0 = math.sqrt(r0X_GP1**2.0 + r0Y_GP1**2.0 + r0Z_GP1**2.0)

            # Count degenerate legs, as the CPU does. They keep c2 = 0.0 and
            # valid = 0.0.
            if r0 < _EPS:
                singularity_counts[0] += 1
                continue

            # The ring vortex's strength (circulation), and how long ago it was shed
            # into the wake (0.0 for the wing's own bound ring vortices).
            strength = strengths[vortex_id]
            age = ages[vortex_id]

            # The leg's initial vortex core radius: the given one, but never less than a
            # fixed fraction of the leg's length, so a short leg can't have an
            # unrealistically thin core.
            r_c0 = max(r_c0s[vortex_id, leg], _CORE_FRACTION * r0)

            # The core radius squared after it has grown with age (the Lamb-Oseen
            # model): a wake vortex's core spreads over time, at a rate set by the air's
            # kinematic viscosity nu plus a turbulent part proportional to the vortex's
            # strength (Squire's parameter).
            r_c_sq = r_c0**2.0 + _FOUR_LAMB * (nu + _SQUIRE * abs(strength)) * age

            # c2, the leg's length squared times its core radius squared, is the term
            # added to the Biot-Savart denominator (see leg32 and leg64 in
            # _gpu_kernels.cu). It smooths the induced velocity near the leg, so it
            # doesn't grow without bound as a point approaches the vortex line.
            c2s[leg, vortex_id] = r0**2.0 * r_c_sq

            # Mark the leg as valid (not degenerate), so its vertex hits are counted.
            valid[leg, vortex_id] = 1.0

    # The CPU kernel has nothing like the rest of this function: it computes every leg
    # in float64, so it needs no rounding origin, near distance, or bounding spheres.
    # This part prepares pass_a's float32 inputs and the values the GPU uses to decide
    # which legs are close enough to a point to need float64.

    # Find the rounding origin, the points' centroid. float32 holds only about 7
    # significant digits, so a coordinate far from the origin loses its smallest digits
    # when rounded. Coordinates relative to the points' centroid stay small.
    Ro_GP1_CgP1 = np.zeros(3)
    for axis in range(3):
        total = 0.0
        for p in range(num_points):
            # Copy the point's component into its row of rowsP_GP1_CgP1 (the float64
            # points pass_b uses), and add it to the sum.
            rowsP_GP1_CgP1[axis, p] = stackP_GP1_CgP1[p, axis]
            total += stackP_GP1_CgP1[p, axis]
        # The centroid's component is the mean of the points' components.
        Ro_GP1_CgP1[axis] = total / num_points

    # The extent, the largest distance of any point or vertex from the rounding origin.
    # float32's rounding error is about _FLOAT32_UNIT_ROUNDOFF times the extent, so the
    # extent sets how accurate the float32 coordinates are, and so the near distance.
    extent = 0.0
    for p in range(num_points):
        # The point relative to the rounding origin, subtracted in float64 so that only
        # the final rounding to float32 loses accuracy.
        x = rowsP_GP1_CgP1[0, p] - Ro_GP1_CgP1[0]
        y = rowsP_GP1_CgP1[1, p] - Ro_GP1_CgP1[1]
        z = rowsP_GP1_CgP1[2, p] - Ro_GP1_CgP1[2]

        # Round it to float32 for pass_a.
        rowsP_GP1_Ro[0, p] = np.float32(x)
        rowsP_GP1_Ro[1, p] = np.float32(y)
        rowsP_GP1_Ro[2, p] = np.float32(z)

        # Grow the extent to reach this point.
        extent = max(extent, math.sqrt(x * x + y * y + z * z))
    for vortex_id in range(num_rings):
        for vertex in range(4):
            # The vertex relative to the rounding origin, subtracted in float64. Rows
            # vertex, 4 + vertex, and 8 + vertex hold its x, y, and z components.
            x = rowsRvp_GP1_CgP1[vertex, vortex_id] - Ro_GP1_CgP1[0]
            y = rowsRvp_GP1_CgP1[4 + vertex, vortex_id] - Ro_GP1_CgP1[1]
            z = rowsRvp_GP1_CgP1[8 + vertex, vortex_id] - Ro_GP1_CgP1[2]

            # Round it to float32 for pass_a, in the same row layout.
            rowsRvp_GP1_Ro[vertex, vortex_id] = np.float32(x)
            rowsRvp_GP1_Ro[4 + vertex, vortex_id] = np.float32(y)
            rowsRvp_GP1_Ro[8 + vertex, vortex_id] = np.float32(z)

            # Grow the extent to reach this vertex.
            extent = max(extent, math.sqrt(x * x + y * y + z * z))

    # The near distance for this call's extent, by the near distance law. Within this
    # distance of a leg, float32's rounding error would be too large a part of the leg's
    # velocity at a point, so pass_b computes those point and leg pairs in float64.
    near = near_distance(extent, tolerance)

    # Each ring vortex's float32 terms and its bounding sphere. pass_a tests each point
    # against a ring vortex's sphere (ring_far in _gpu_kernels.cu) before testing its
    # four legs (seg_near). A point outside the sphere's reach can't be within the near
    # distance of any of its legs, so for most pairs one distance test replaces four
    # segment distance tests, since most ring vortices are far from most points.

    # The sphere test runs in float32 on rounded coordinates, so the margins make each
    # sphere slightly too large on purpose, so that rounding can never put a point near
    # a leg outside it (see the margin constants). This absolute margin covers the
    # rounding of the coordinates, which is about _FLOAT32_UNIT_ROUNDOFF times the
    # extent.
    absolute_margin = _SPHERE_ROUNDOFF_MARGIN * _FLOAT32_UNIT_ROUNDOFF * extent
    for vortex_id in range(num_rings):
        # Row 0: c1, the ring vortex's strength over 4 pi, rounded to float32. It is the
        # same value the CPU kernel uses (computed above).
        float_terms[0, vortex_id] = np.float32(c1s[vortex_id])

        # Rows 1 to 4: each leg's c2, its core term, rounded to float32. They are also
        # the CPU kernel's values.
        for leg in range(4):
            float_terms[1 + leg, vortex_id] = np.float32(c2s[leg, vortex_id])

        # The sphere's center, the mean of the four vertices, relative to the rounding
        # origin and in float64.
        centerX_GP1_Ro = 0.0
        centerY_GP1_Ro = 0.0
        centerZ_GP1_Ro = 0.0
        for vertex in range(4):
            # Add a quarter of the vertex, relative to the rounding origin.
            centerX_GP1_Ro += 0.25 * (
                rowsRvp_GP1_CgP1[vertex, vortex_id] - Ro_GP1_CgP1[0]
            )
            centerY_GP1_Ro += 0.25 * (
                rowsRvp_GP1_CgP1[4 + vertex, vortex_id] - Ro_GP1_CgP1[1]
            )
            centerZ_GP1_Ro += 0.25 * (
                rowsRvp_GP1_CgP1[8 + vertex, vortex_id] - Ro_GP1_CgP1[2]
            )

        # The sphere's radius, the largest distance of a vertex from its center, in
        # float64.
        radius = 0.0
        for vertex in range(4):
            # The vector from the center to the vertex (both relative to the rounding
            # origin).
            toVertexX_GP1 = (
                rowsRvp_GP1_CgP1[vertex, vortex_id] - Ro_GP1_CgP1[0] - centerX_GP1_Ro
            )
            toVertexY_GP1 = (
                rowsRvp_GP1_CgP1[4 + vertex, vortex_id]
                - Ro_GP1_CgP1[1]
                - centerY_GP1_Ro
            )
            toVertexZ_GP1 = (
                rowsRvp_GP1_CgP1[8 + vertex, vortex_id]
                - Ro_GP1_CgP1[2]
                - centerZ_GP1_Ro
            )

            # Grow the radius to reach this vertex.
            radius = max(
                radius,
                math.sqrt(
                    toVertexX_GP1 * toVertexX_GP1
                    + toVertexY_GP1 * toVertexY_GP1
                    + toVertexZ_GP1 * toVertexZ_GP1
                ),
            )

        # Rows 5 to 7: the sphere's center, rounded to float32.
        float_terms[5, vortex_id] = np.float32(centerX_GP1_Ro)
        float_terms[6, vortex_id] = np.float32(centerY_GP1_Ro)
        float_terms[7, vortex_id] = np.float32(centerZ_GP1_Ro)

        # Row 8: the sphere's reach. The radius plus the near distance reaches every
        # point within the near distance of any leg. The relative margin grows it in
        # proportion, and the absolute margin covers float32's rounding.
        float_terms[8, vortex_id] = np.float32(
            (radius + near) * (1.0 + _SPHERE_RELATIVE_MARGIN) + absolute_margin
        )

    # Return the near distance squared, since the GPU compares squared distances and so
    # takes no square root.
    return near * near


def _num_slices(num_points: int, num_rings: int, multiprocessors: int) -> int:
    """Returns how many slices to split the ring vortices into.

    It exists because a call with few points (such as the wake on Wing influences, with
    one point per Panel) has too few blocks of points to fill the GPU, so the ring
    vortices are split into slices, each its own block, until there are about
    _BLOCKS_PER_MULTIPROCESSOR blocks per multiprocessor, but never slices shorter than
    _MIN_SLICE_LENGTH ring vortices.

    :param num_points: The number of points. It must be positive.
    :param num_rings: The number of ring vortices. It must be positive.
    :param multiprocessors: The GPU's multiprocessor count.
    :return: The number of slices, at least 1.
    """
    blocks_x = -(-num_points // _THREADS)
    target_blocks = _BLOCKS_PER_MULTIPROCESSOR * multiprocessors
    return int(max(1, min(target_blocks // blocks_x, num_rings // _MIN_SLICE_LENGTH)))


# The alignment, in bytes, of each array carved out of the workspace's buffers. CUDA
# reads memory fastest from addresses aligned to 256 bytes, and every element type here
# divides it.
_WORKSPACE_ALIGNMENT = 256

# The most call plans kept at once (see _plan_call). A run makes calls of a few hundred
# distinct shapes (each time step's wake has its own number of ring vortices until the
# wake is truncated), and each plan is only views into the workspace, so this only
# bounds memory in an unusually long run.
_MAX_CALL_PLANS = 1024


def _aligned(num_bytes: int) -> int:
    """Returns num_bytes rounded up to a multiple of _WORKSPACE_ALIGNMENT.

    :param num_bytes: A number of bytes.
    :return: The rounded number of bytes.
    """
    return -(-num_bytes // _WORKSPACE_ALIGNMENT) * _WORKSPACE_ALIGNMENT


class _Workspace:
    """A class used to contain the buffers every GPU kernel call reuses.

    It exists because allocating each call's input, work, and result arrays anew cost
    about 10 to 20 microseconds per call, on calls of about 100 to 500 microseconds. The
    buffers grow when a call needs more and are reused otherwise. Each call waits for
    its result before returning, so no kernel or copy is still using a buffer when the
    next call refills it.

    **Contains the following attributes:**

    host_inputs: The pinned (page locked) host buffer the inputs are packed into, which
    copies to the GPU faster than ordinary memory, as a uint8 ndarray.

    host_results: The pinned host buffer the results are written into, as a uint8
    ndarray.

    device_results: The same memory as host_results, as a CuPy uint8 array the kernels
    write into directly. A GPU with unified addressing (every GPU CuPy supports on 64
    bit systems) reads and writes pinned host memory at the same address the CPU uses,
    so reduce_slices writes each result straight into host memory, and a call only waits
    for the GPU instead of copying the result back (a copy back cost about 30
    microseconds per call, almost all of it fixed overhead, even for a few hundred
    bytes).

    device_inputs: The GPU buffer the inputs are copied into, as a CuPy uint8 array.

    device_work: The GPU buffer the work arrays are carved from, as a CuPy uint8 array.

    plans: The call plans made so far, keyed by (num_points, num_rings) (see
    _plan_call). Each holds views into these buffers, so growing a buffer clears them.
    """

    __slots__ = (
        "host_inputs",
        "host_results",
        "device_results",
        "device_inputs",
        "device_work",
        "_memories",
        "plans",
    )

    def __init__(self) -> None:
        """The initialization method.

        :return: None
        """
        self.host_inputs: np.ndarray | None = None
        self.host_results: np.ndarray | None = None
        self.device_results: Any = None
        self.device_inputs: Any = None
        self.device_work: Any = None
        # The CuPy pinned memory objects that own host_inputs and host_results.
        self._memories: dict[str, Any] = {}
        self.plans: dict[tuple[int, int], _CallPlan] = {}

    def ensure(self, input_bytes: int, work_bytes: int, result_bytes: int) -> None:
        """Grows any buffer smaller than its call needs, to twice its old size or the
        need, whichever is larger, and clears the plans if any buffer grew.

        :param input_bytes: The bytes the call's packed inputs need, on the host and on
            the GPU.
        :param work_bytes: The bytes the call's work arrays need on the GPU.
        :param result_bytes: The bytes the call's result needs in pinned host memory.
        :return: None
        """
        # CuPy, to allocate the pinned host memory and the GPU memory.
        cupy, _ = _gpu.require()

        # Whether any buffer grew (and so is a new allocation).
        grew = False

        def grown(current: Any, need: int) -> int | None:
            # The buffer's current size in bytes, or 0 if it hasn't been made yet.
            size = 0 if current is None else current.size

            # None if the buffer already holds need bytes. Otherwise its new size: twice
            # its old size, or the need, whichever is larger. Doubling means a run whose
            # wake grows a little each time step regrows each buffer only a few times.
            return None if size >= need else max(need, 2 * size)

        # Grow the pinned host input buffer, which _pack_inputs fills.
        size = grown(self.host_inputs, input_bytes)
        if size is not None:
            # Allocate the pinned memory. The CuPy memory object owns it, so keep it in
            # _memories, or the memory would be freed.
            self._memories["inputs"] = cupy.cuda.alloc_pinned_memory(size)

            # View it as a NumPy byte array, which copies nothing.
            self.host_inputs = np.frombuffer(
                self._memories["inputs"], dtype=np.uint8, count=size
            )
            grew = True

        # Grow the pinned host result buffer, which reduce_slices writes into.
        size = grown(self.host_results, result_bytes)
        if size is not None:
            # Allocate it and view it as a NumPy byte array, as for the inputs.
            self._memories["results"] = cupy.cuda.alloc_pinned_memory(size)
            self.host_results = np.frombuffer(
                self._memories["results"], dtype=np.uint8, count=size
            )

            # The same pinned memory, as an array the kernels can write into (see
            # device_results). It wraps the memory's address as an unowned CuPy array:
            # the pinned memory object still owns it, and the CuPy array only points at
            # it, on the current GPU.
            self.device_results = cupy.ndarray(
                (size,),
                dtype=cupy.uint8,
                memptr=cupy.cuda.MemoryPointer(
                    cupy.cuda.UnownedMemory(
                        self._memories["results"].ptr,
                        size,
                        self._memories["results"],
                        device_id=cupy.cuda.Device().id,
                    ),
                    0,
                ),
            )
            grew = True

        # Grow the GPU input buffer, which the packed inputs are copied into.
        size = grown(self.device_inputs, input_bytes)
        if size is not None:
            self.device_inputs = cupy.empty(size, dtype=cupy.uint8)
            grew = True

        # Grow the GPU work buffer, which the work arrays are carved from.
        size = grown(self.device_work, work_bytes)
        if size is not None:
            self.device_work = cupy.empty(size, dtype=cupy.uint8)
            grew = True

        # A buffer that grew is a new allocation, so every plan's views still point at
        # the old one. Clear the plans, so each shape's next call makes a new plan on
        # the new buffers.
        if grew:
            self.plans.clear()


class _CallPlan(NamedTuple):
    """The views and launch arguments of every call with one (num_points, num_rings)
    shape, made once and reused (see _plan_call).

    It exists because making the eight input views, the five work arrays, and the
    argument tuples anew cost about 50 microseconds of Python per call.

    **Contains the following attributes:**

    host_inputs_bytes: The bytes of the workspace's host input buffer this shape uses.

    host_doubles: Their float64 part, which _pack_inputs fills.

    host_singles: Their float32 part, which _pack_inputs fills.

    device_inputs_bytes: The bytes of the GPU input buffer this shape uses, which the
    host bytes are copied into.

    device_result: The (num_points, 5) result array reduce_slices writes into, in the
    workspace's pinned host memory (see _Workspace.device_results): each point's
    velocity, then its start and end vertex hits.

    host_result: The same memory, as a NumPy array.

    blocks: The launch grid of pass_a and pass_b: (blocks along x, slices).

    reduce_blocks: The launch grid of reduce_slices.

    pass_a_arguments: pass_a's arguments, with None in place of the near distance
    squared, which differs between calls.

    pass_b_arguments: pass_b's arguments, the same way.

    reduce_arguments: reduce_slices' arguments.
    """

    host_inputs_bytes: np.ndarray
    host_doubles: np.ndarray
    host_singles: np.ndarray
    device_inputs_bytes: Any
    device_result: Any
    host_result: np.ndarray
    blocks: tuple[int, int]
    reduce_blocks: tuple[int]
    pass_a_arguments: list[Any]
    pass_b_arguments: list[Any]
    reduce_arguments: tuple[Any, ...]


# The index of the near distance squared in pass_a's and pass_b's arguments.
_PASS_A_NEAR_SQ_INDEX = 6
_PASS_B_NEAR_SQ_INDEX = 11

# The buffers every call reuses, made on the first call.
_workspace: _Workspace | None = None


def _plan_call(num_points: int, num_rings: int) -> _CallPlan:
    """Returns the call plan for calls with num_points points and num_rings ring
    vortices, making it the first time.

    It exists so that a run, whose calls repeat a few hundred shapes thousands of times,
    builds each shape's views and launch arguments once instead of on every call.

    The layout of the inputs is _pack_inputs' (see its docstring): count = 3 *
    num_points + 21 * num_rings float64 values, then as many float32 values. The work
    arrays are those the header comment of _gpu_kernels.cu describes, each aligned to
    _WORKSPACE_ALIGNMENT bytes in the workspace's work buffer. The result is in the
    workspace's pinned host memory.

    :param num_points: The number of points. It must be positive.
    :param num_rings: The number of ring vortices. It must be positive.
    :return: The call plan.
    """
    # Make the workspace on the first call.
    global _workspace
    if _workspace is None:
        _workspace = _Workspace()

    # Reuse this shape's plan if an earlier call made it.
    plan = _workspace.plans.get((num_points, num_rings))
    if plan is not None:
        return plan

    # CuPy, for the GPU views' types.
    cupy, _ = _gpu.require()
    # Only the GPU's multiprocessor count is needed here, to choose the slices. The
    # kernels are launched by collapsed_velocities_from_ring_vortices_mixed.
    _, _, _, multiprocessors = _kernels()

    # The launch layout: blocks of _THREADS points along the grid's x, and the ring
    # vortices split into slices of slice_length along its y.

    # The number of slices, enough to fill the GPU (see _num_slices).
    slices = _num_slices(num_points, num_rings, multiprocessors)

    # The ring vortices per slice, rounded up (-(-a // b) divides rounding up), so the
    # slices cover every ring vortex.
    slice_length = -(-num_rings // slices)

    # The blocks of _THREADS points needed to cover every point, rounded up the same
    # way.
    blocks_x = -(-num_points // _THREADS)

    # The byte sizes of the inputs and of each work array.

    # The number of values of each precision (see _pack_inputs): 3 per point and 21 per
    # ring vortex.
    count = 3 * num_points + 21 * num_rings

    # The inputs' bytes: 8 per float64 value plus 4 per float32 value.
    input_bytes = 12 * count

    # The work arrays have one entry per slice and point.
    entries = slices * num_points

    # Each work array's bytes, rounded up to the alignment:
    sizes = {
        # partial: pass_a's and pass_b's velocity sums, 3 float64 values per entry.
        "partial": _aligned(8 * 3 * entries),
        # near_list: pass_a's list of near legs, _NEAR_LIST_LENGTH int32 leg codes per
        # entry.
        "near_list": _aligned(4 * _NEAR_LIST_LENGTH * entries),
        # near_count: how many near legs pass_a found, one int32 per entry.
        "near_count": _aligned(4 * entries),
        # hits: pass_b's start and end vertex hits, two int32 values per entry.
        "hits": _aligned(4 * 2 * entries),
    }

    # Grow the workspace's buffers if this shape needs more than they hold: the inputs,
    # the work arrays, and the result (5 float64 values per point). If any buffer grows,
    # the other shapes' plans are cleared (see _Workspace.ensure).
    _workspace.ensure(input_bytes, sum(sizes.values()), 8 * 5 * num_points)

    # ensure made both host buffers, so they aren't None.
    assert _workspace.host_inputs is not None
    assert _workspace.host_results is not None

    # The host and GPU input views: the float64 values, then the float32 ones.

    # The pinned host bytes this shape uses, which _pack_inputs fills.
    host_inputs_bytes = _workspace.host_inputs[:input_bytes]

    # The GPU bytes this shape uses, which the host bytes are copied into.
    device_inputs_bytes = _workspace.device_inputs[:input_bytes]

    # The GPU bytes as count float64 values (8 bytes each), then count float32 values.
    doubles = device_inputs_bytes[: 8 * count].view(cupy.float64)
    singles = device_inputs_bytes[8 * count :].view(cupy.float32)

    # The points' values and the number of ring vortices, for the offsets below.
    p = 3 * num_points
    r = num_rings

    # The float64 arrays, in _pack_inputs' order. The points: 3 rows of num_points.
    deviceRowsP_GP1_CgP1 = doubles[0:p]
    # The ring vortices' vertices: 12 rows of num_rings, x then y then z.
    deviceRowsRvp_GP1_CgP1 = doubles[p : p + 12 * r]
    # Each ring vortex's c1: 1 row.
    device_c1s = doubles[p + 12 * r : p + 13 * r]
    # Each leg's c2: 4 rows.
    device_c2s = doubles[p + 13 * r : p + 17 * r]
    # Each leg's valid flag: 4 rows.
    device_valid = doubles[p + 17 * r : p + 21 * r]

    # The float32 arrays, in _pack_inputs' order. The points relative to the rounding
    # origin: 3 rows.
    deviceRowsP_GP1_Ro = singles[0:p]
    # The vertices relative to the rounding origin: 12 rows.
    deviceRowsRvp_GP1_Ro = singles[p : p + 12 * r]
    # The float32 terms: 9 rows (c1, the four c2, and the bounding sphere).
    device_float_terms = singles[p + 12 * r : p + 21 * r]

    # The work arrays, carved from the work buffer in order.
    work: dict[str, Any] = {}

    # The start of the next work array in the work buffer, in bytes.
    offset = 0
    for name, size in sizes.items():
        # Give the work array the next size bytes, then move past them.
        work[name] = _workspace.device_work[offset : offset + size]
        offset += size

    # View each work array's bytes, without its alignment padding, as its type.
    partial = work["partial"][: 8 * 3 * entries].view(cupy.float64)
    near_list = work["near_list"][: 4 * _NEAR_LIST_LENGTH * entries].view(cupy.int32)
    near_count = work["near_count"][: 4 * entries].view(cupy.int32)
    hits = work["hits"][: 4 * 2 * entries].view(cupy.int32)

    # The result, in pinned host memory that the kernels and the CPU both see: one row
    # per point, of its velocity's three components, then its start and end vertex hits.
    # This is the GPU's view, which reduce_slices writes into.
    device_result = (
        _workspace.device_results[: 8 * 5 * num_points]
        .view(cupy.float64)
        .reshape(num_points, 5)
    )

    # And the CPU's view of the same memory, which the call reads after the GPU
    # finishes.
    host_result = (
        _workspace.host_results[: 8 * 5 * num_points]
        .view(np.float64)
        .reshape(num_points, 5)
    )

    # Store the views and each kernel's arguments, in the order of its C parameters,
    # with each scalar in its C type.
    plan = _CallPlan(
        host_inputs_bytes=host_inputs_bytes,
        # The host bytes as count float64 values, then count float32 values, the arrays
        # _pack_inputs fills.
        host_doubles=host_inputs_bytes[: 8 * count].view(np.float64),
        host_singles=host_inputs_bytes[8 * count :].view(np.float32),
        device_inputs_bytes=device_inputs_bytes,
        device_result=device_result,
        host_result=host_result,
        # pass_a and pass_b: blocks_x blocks of points by slices.
        blocks=(blocks_x, slices),
        # reduce_slices: blocks_x blocks of points, each adding its points' slices.
        reduce_blocks=(blocks_x,),
        pass_a_arguments=[
            deviceRowsP_GP1_Ro,
            np.int32(num_points),
            deviceRowsRvp_GP1_Ro,
            device_float_terms,
            np.int32(num_rings),
            np.int32(slice_length),
            # The near distance squared, which each call puts in.
            None,
            partial,
            near_list,
            near_count,
        ],
        pass_b_arguments=[
            deviceRowsP_GP1_CgP1,
            deviceRowsP_GP1_Ro,
            np.int32(num_points),
            deviceRowsRvp_GP1_CgP1,
            device_c1s,
            device_c2s,
            device_valid,
            deviceRowsRvp_GP1_Ro,
            device_float_terms,
            np.int32(num_rings),
            np.int32(slice_length),
            # The near distance squared, which each call puts in.
            None,
            partial,
            near_list,
            near_count,
            hits,
        ],
        reduce_arguments=(
            partial,
            hits,
            np.int32(num_points),
            np.int32(slices),
            device_result,
        ),
    )

    # Keep at most _MAX_CALL_PLANS plans. Past that, start over, which is simpler than
    # tracking which plans are old and costs only remaking the plans still in use.
    if len(_workspace.plans) >= _MAX_CALL_PLANS:
        _workspace.plans.clear()

    # Save the plan for this shape's later calls.
    _workspace.plans[(num_points, num_rings)] = plan
    return plan


def collapsed_velocities_from_ring_vortices_mixed(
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
    tolerance: float = _MIXED_PRECISION_TOLERANCE,
) -> np.ndarray:
    """Takes in a group of points and the attributes of a group of ring vortices and
    finds the cumulative induced velocity at every point, on the GPU, in mixed
    precision.

    It replaces _aerodynamics_functions.collapsed_velocities_from_ring_vortices when
    mixed precision is asked for, with the same parameters (plus tolerance) and the same
    singularity counts. It exists because the ring vortex kernels are about half of a
    free flight run's time on the CPU, and on a consumer GPU only a mostly float32
    kernel is faster than the CPU.

    Each point and leg pair is evaluated in float32, with coordinates relative to the
    points' centroid, except the pairs closer than the near distance (see
    near_distance), which are evaluated in float64 with the CPU kernel's formulas. Every
    pair exactly on a vertex is near, so the vertex hit counts are the CPU kernel's. The
    result differs from the CPU kernel's by about 1e-6 of the call's peak velocity
    (median about 7e-7, at most about 5e-6, on the FAAV's and the pterosaur's recorded
    calls). The result is deterministic: the same inputs give the same bits.

    Each call copies its inputs to the GPU in one copy, and the kernels write the result
    straight into pinned host memory, so nothing is copied back. Every buffer is reused
    across calls (see _Workspace and _plan_call).

    :param stackP_GP1_CgP1: A (N,3) ndarray of floats representing the positions of N
        points (in the first Airplane's geometry axes, relative to the first Airplane's
        CG). The units are in meters.
    :param stackBrrvp_GP1_CgP1: A (M,3) ndarray of floats representing the positions of
        M ring vortices' back right vertices (in the first Airplane's geometry axes,
        relative to the first Airplane's CG). The units are in meters.
    :param stackFrrvp_GP1_CgP1: The same for their front right vertices.
    :param stackFlrvp_GP1_CgP1: The same for their front left vertices.
    :param stackBlrvp_GP1_CgP1: The same for their back left vertices.
    :param strengths: A (M,) ndarray of floats representing the strengths of the M ring
        vortices. The units are in meters squared per second.
    :param r_c0s: A (M,4) ndarray of floats representing the initial core radii of the M
        ring vortices' right, front, left, and back legs, as for
        collapsed_velocities_from_ring_vortices. The units are in meters.
    :param singularity_counts: A (3,) ndarray of int64 representing the cumulative
        counts of singularity events, as for collapsed_velocities_from_ring_vortices.
        Counts are incremented in place.
    :param ages: For bound ring vortices, this must be None. For ring vortices that have
        been shed into the wake, it must be a (M,) ndarray of floats representing their
        ages. The units are in seconds. The default is None.
    :param nu: A non negative float representing the kinematic viscosity of the fluid.
        The units are in meters squared per second. The default is 0.0.
    :param tolerance: The near distance law's tolerance (see near_distance). It is
        dimensionless. The default is 1e-5.
    :return: A (N,3) ndarray of floats for the cumulative induced velocity at each of
        the N points (in the first Airplane's geometry axes, observed from the Earth
        frame). The units are in meters per second.
    """
    num_points = stackP_GP1_CgP1.shape[0]
    num_rings = strengths.shape[0]

    # Bound ring vortices have no ages. The CPU kernel treats None as every age being
    # 0.0, so do the same.
    if ages is None:
        ages = np.zeros(num_rings, dtype=float)

    # The ring vortices' inputs to _pack_inputs, as contiguous float64 arrays (Numba
    # needs them contiguous), followed by the counts, nu, and the tolerance.
    rings = (
        np.ascontiguousarray(stackBrrvp_GP1_CgP1, dtype=float),
        np.ascontiguousarray(stackFrrvp_GP1_CgP1, dtype=float),
        np.ascontiguousarray(stackFlrvp_GP1_CgP1, dtype=float),
        np.ascontiguousarray(stackBlrvp_GP1_CgP1, dtype=float),
        np.ascontiguousarray(strengths, dtype=float),
        np.ascontiguousarray(r_c0s, dtype=float),
        singularity_counts,
        np.ascontiguousarray(ages, dtype=float),
        float(nu),
        float(tolerance),
    )
    if num_points == 0 or num_rings == 0:
        # Nothing to evaluate, so skip the GPU. The CPU kernel still counts the
        # degenerate legs when there are no points, so pack the ring vortices (at one
        # dummy point) only to count them.
        count = 3 + 21 * num_rings
        _pack_inputs(
            np.zeros((1, 3)),
            *rings,
            np.empty(count),
            np.empty(count, dtype=np.float32),
        )
        return np.zeros((num_points, 3), dtype=float)

    # The views and launch arguments for this call's shape, made on the first call of
    # each shape and reused after (see _plan_call).
    plan = _plan_call(num_points, num_rings)

    # The compiled kernels (compiled on the first call, see _kernels).
    pass_a, pass_b, reduce_slices, _ = _kernels()

    # Step 1 (CPU): pack every input into the plan's part of the pinned buffer: count
    # float64 values, then count float32 values (count = 3 per point and 21 per ring
    # vortex, see _pack_inputs for the layout). It also counts the degenerate legs and
    # returns the near distance squared.
    near_sq = _pack_inputs(
        np.ascontiguousarray(stackP_GP1_CgP1, dtype=float),
        *rings,
        plan.host_doubles,
        plan.host_singles,
    )

    # Copy the packed inputs to the GPU in one copy. The plan's views point each kernel
    # argument at its part of the copy.
    plan.device_inputs_bytes.set(plan.host_inputs_bytes)

    # Steps 2 to 4 (GPU): pass_a (every leg in float32 except the near ones, which it
    # lists), pass_b (the listed near legs in float64, with the vertex hits), and
    # reduce_slices (each point's total over the slices).

    # The kernels take the near distance squared as a C float, so round it to float32.
    near_sq32 = np.float32(near_sq)

    # Only the near distance squared differs between calls of one shape. Copy the plan's
    # argument lists, so the plan keeps its None placeholders for the next call, and put
    # this call's near distance squared in their place.
    pass_a_arguments = plan.pass_a_arguments.copy()
    pass_a_arguments[_PASS_A_NEAR_SQ_INDEX] = near_sq32
    pass_b_arguments = plan.pass_b_arguments.copy()
    pass_b_arguments[_PASS_B_NEAR_SQ_INDEX] = near_sq32

    # Launch the kernels. Each launch is kernel(grid, block, arguments): the plan's
    # grid, _THREADS threads per block, and the arguments as a tuple. The launches
    # return at once, and the GPU runs them in order.
    pass_a(plan.blocks, (_THREADS,), tuple(pass_a_arguments))
    pass_b(plan.blocks, (_THREADS,), tuple(pass_b_arguments))
    reduce_slices(plan.reduce_blocks, (_THREADS,), plan.reduce_arguments)

    # Wait for the GPU to finish. reduce_slices wrote the result straight into pinned
    # host memory (see _Workspace.device_results), so it is then in plan.host_result
    # with no copy back.
    cupy, _ = _gpu.require()
    cupy.cuda.get_current_stream().synchronize()

    # Add the vertex hits to the counts as the CPU kernel does: index 1 counts points on
    # a leg's start vertex (the result's column 3), and index 2 points on its end vertex
    # (column 4).
    singularity_counts[1] += int(plan.host_result[:, 3].sum())
    singularity_counts[2] += int(plan.host_result[:, 4].sum())

    # Copy the velocities (columns 0 to 2) out of the pinned array, since the next call
    # reuses it.
    stackVInd_GP1__E: np.ndarray = plan.host_result[:, :3].copy()
    return stackVInd_GP1__E


# The name of the file holding the CUDA source of the Wing Wing influence kernel, next
# to this module. It is compiled separately from _gpu_kernels.cu, with options that make
# its float64 arithmetic round as the CPU's does (see _influence_kernel).
_INFLUENCE_SOURCE_FILE = "_gpu_influences.cu"

# The number of threads per block of the influence kernel (along the columns).
_INFLUENCE_THREADS = 128

# The compiled influence kernel, once compiled, and None until then.
_influence_compiled: Any = None


def _influence_kernel() -> Any:
    """Returns the compiled Wing Wing influence kernel, compiling it the first time.

    It exists so the kernel is compiled once per process, and only when the GPU is used.

    It reads _gpu_influences.cu and compiles it with --fmad=false and without
    --use_fast_math, unlike _gpu_kernels.cu. --fmad=false keeps the compiler from fusing
    a multiply and an add into one rounding (it does by default), and without fast math
    float64 square roots and divisions are correctly rounded. So every operation rounds
    as the CPU's does in _aerodynamics_functions._expanded_velocities_from_line_vortices
    (compiled with fastmath off), and in the same order, the results are bit for bit the
    CPU's.

    :return: The wing_wing_influences kernel.
    """
    global _influence_compiled

    # Compile the kernel only on the first call, and reuse it after.
    if _influence_compiled is None:
        # CuPy, which compiles CUDA source at run time (through NVRTC).
        cupy, _ = _gpu.require()

        # Read the CUDA source from the installed package (MANIFEST.in ships it next to
        # this module).
        source = (
            importlib.resources.files("pterasoftware")
            .joinpath(_INFLUENCE_SOURCE_FILE)
            .read_text(encoding="utf-8")
        )

        # Compile it with --fmad=false, so no multiply and add is fused into one
        # rounding. Leaving out --use_fast_math keeps square roots and divisions
        # correctly rounded.
        module = cupy.RawModule(code=source, options=("--fmad=false",))

        # The kernel function, by its extern "C" name in the source.
        _influence_compiled = module.get_function("wing_wing_influences")
    return _influence_compiled


# Compiled with fastmath off, as _expanded_velocities_from_line_vortices is, so that its
# terms have the CPU kernel's bits.
@njit(cache=True)
def _pack_influence_inputs(
    stackP_GP1_CgP1: np.ndarray,
    stackUnitNormals_GP1: np.ndarray,
    stackBrrvp_GP1_CgP1: np.ndarray,
    stackFrrvp_GP1_CgP1: np.ndarray,
    stackFlrvp_GP1_CgP1: np.ndarray,
    stackBlrvp_GP1_CgP1: np.ndarray,
    strengths: np.ndarray,
    r_c0s: np.ndarray,
    nu: float,
    columns: np.ndarray,
    singularity_counts: np.ndarray,
    doubles: np.ndarray,
) -> None:
    """Writes every input of the Wing Wing influence kernel into one float64 host array,
    which the caller copies to the GPU at once, and counts the degenerate legs.

    It replaces, for the GPU kernel, the per vortex loop of
    _aerodynamics_functions._expanded_velocities_from_line_vortices (which finds each
    leg's c1, c2, and valid flag, and counts the degenerate legs), run for each leg as
    expanded_velocities_from_ring_vortices runs it, with the same formulas, in the same
    order, compiled the same way (fastmath off), so its terms and count are the CPU's.
    It exists because that loop is inside the CPU kernel, which returns only velocities.
    The ring vortices have no ages (bound ring vortices), so each age is 0.0, as the
    CPU's wrapper makes it.

    The layout, with n points and c columns, is rowsCpp_GP1_CgP1 (3n values),
    rowsUnitNormals_GP1 (3n), rowsRvp_GP1_CgP1 (12c), c1s (c), c2s (4c), and valid (4c),
    each as the header comment of _gpu_influences.cu describes (one component per row,
    the rows prefix of docs/AXES_POINTS_AND_FRAMES.md).

    :param stackP_GP1_CgP1: A (N,3) ndarray of floats of the collocation points (in the
        first Airplane's geometry axes, relative to the first Airplane's CG). The units
        are in meters.
    :param stackUnitNormals_GP1: A (N,3) ndarray of floats of the points' unit normals
        (in the first Airplane's geometry axes).
    :param stackBrrvp_GP1_CgP1: A (M,3) ndarray of floats of the M ring vortices' back
        right vertices (in the first Airplane's geometry axes, relative to the first
        Airplane's CG). The units are in meters.
    :param stackFrrvp_GP1_CgP1: The same for their front right vertices.
    :param stackFlrvp_GP1_CgP1: The same for their front left vertices.
    :param stackBlrvp_GP1_CgP1: The same for their back left vertices.
    :param strengths: A (M,) ndarray of floats of the ring vortices' strengths. The
        units are in meters squared per second.
    :param r_c0s: A (M,4) ndarray of floats of the ring vortices' legs' initial core
        radii. The units are in meters.
    :param nu: The kinematic viscosity. The units are in meters squared per second.
    :param columns: A (C,) ndarray of ints of the ring vortices to compute, in column
        order.
    :param singularity_counts: A (3,) ndarray of int64. Index 0 (degenerate legs) is
        incremented in place.
    :param doubles: A (6N+21C,) ndarray of float64 that this fills.
    :return: None
    """
    num_points = stackP_GP1_CgP1.shape[0]
    num_columns = columns.shape[0]

    # Views of each array's part of doubles, in the kernel's order, shaped as the kernel
    # reads them (the views copy nothing, so writing them fills doubles).

    # The collocation points: 3 rows (x, y, z) of num_points.
    rowsCpp_GP1_CgP1 = doubles[0 : 3 * num_points].reshape((3, num_points))

    # The points' unit normals, in the same layout.
    rowsUnitNormals_GP1 = doubles[3 * num_points : 6 * num_points].reshape(
        (3, num_points)
    )

    # Where the ring vortices' arrays start, after the points' 6 rows.
    rest = 6 * num_points

    # The ring vortices' vertices: 12 rows of num_columns (the four vertices' x, then
    # their y, then their z).
    rowsRvp_GP1_CgP1 = doubles[rest : rest + 12 * num_columns].reshape(
        (12, num_columns)
    )

    # Each ring vortex's c1: 1 row.
    c1s = doubles[rest + 12 * num_columns : rest + 13 * num_columns]

    # Each leg's c2: 4 rows, one per leg.
    c2s = doubles[rest + 13 * num_columns : rest + 17 * num_columns].reshape(
        (4, num_columns)
    )

    # Each leg's valid flag: 4 rows, one per leg.
    valid = doubles[rest + 17 * num_columns : rest + 21 * num_columns].reshape(
        (4, num_columns)
    )

    # Copy each point and its normal into their rows, one component per row.
    for point in range(num_points):
        for axis in range(3):
            rowsCpp_GP1_CgP1[axis, point] = stackP_GP1_CgP1[point, axis]
            rowsUnitNormals_GP1[axis, point] = stackUnitNormals_GP1[point, axis]

    for column in range(num_columns):
        # The ring vortex this column holds.
        ring = columns[column]

        # Copy its four vertices into their rows: for each axis, row 4 * axis + vertex.
        # The vertices are numbered 0 back right, 1 front right, 2 front left, and 3
        # back left.
        for axis in range(3):
            rowsRvp_GP1_CgP1[4 * axis, column] = stackBrrvp_GP1_CgP1[ring, axis]
            rowsRvp_GP1_CgP1[4 * axis + 1, column] = stackFrrvp_GP1_CgP1[ring, axis]
            rowsRvp_GP1_CgP1[4 * axis + 2, column] = stackFlrvp_GP1_CgP1[ring, axis]
            rowsRvp_GP1_CgP1[4 * axis + 3, column] = stackBlrvp_GP1_CgP1[ring, axis]

        # c1, its strength over 4 pi: the CPU's vortex_c1, the same for all four legs.
        c1s[column] = strengths[ring] / _FOUR_PI

    # Each leg's terms, as each of the CPU wrapper's four leg launches finds them: r0
    # from the leg's start vertex to its end vertex, a degenerate leg (shorter than
    # _EPS) counted and marked invalid, and otherwise the core radius (at least
    # _CORE_FRACTION of the length, with the age 0.0 of a bound ring vortex) and c2. The
    # loop over legs is outside the loop over columns, so the degenerate legs are
    # counted in the CPU's order (all right legs, then all front legs, and so on).
    for leg in range(4):
        # Leg leg runs from vertex leg to the next vertex around the ring vortex.
        end_vertex = (leg + 1) % 4
        for column in range(num_columns):
            ring = columns[column]

            # Start the leg degenerate, since doubles is a reused buffer.
            c2s[leg, column] = 0.0
            valid[leg, column] = 0.0

            # r0: from the leg's start vertex to its end vertex (rows leg, 4 + leg, and
            # 8 + leg hold the start vertex's x, y, and z).
            r0X_GP1 = (
                rowsRvp_GP1_CgP1[end_vertex, column] - rowsRvp_GP1_CgP1[leg, column]
            )
            r0Y_GP1 = (
                rowsRvp_GP1_CgP1[4 + end_vertex, column]
                - rowsRvp_GP1_CgP1[4 + leg, column]
            )
            r0Z_GP1 = (
                rowsRvp_GP1_CgP1[8 + end_vertex, column]
                - rowsRvp_GP1_CgP1[8 + leg, column]
            )

            # r0's length, the leg's length.
            r0 = math.sqrt(r0X_GP1**2.0 + r0Y_GP1**2.0 + r0Z_GP1**2.0)

            # A degenerate leg, whose start and end vertices coincide: count it as the
            # CPU's pre pass does, and leave it invalid.
            if r0 < _EPS:
                singularity_counts[0] += 1
                continue

            # The ring vortex's strength, and its age, 0.0 for a bound ring vortex.
            strength = strengths[ring]
            age = 0.0

            # The initial core radius, raised to the numerical floor: _CORE_FRACTION of
            # the leg's length.
            r_c0 = max(r_c0s[ring, leg], _CORE_FRACTION * r0)

            # The core radius squared, grown by Lamb-Oseen diffusion with Squire's
            # parameter. With the age 0.0 the growth term is 0.0, but it is computed as
            # the CPU computes it, so the result has the CPU's bits.
            r_c_sq = r_c0**2.0 + _FOUR_LAMB * (nu + _SQUIRE * abs(strength)) * age

            # c2, the leg's length squared times its core radius squared: the term the
            # core adds to the Biot-Savart denominator.
            c2s[leg, column] = r0**2.0 * r_c_sq

            # Mark the leg valid, so the kernel computes it.
            valid[leg, column] = 1.0


def wing_wing_influence_columns(
    stackP_GP1_CgP1: np.ndarray,
    stackUnitNormals_GP1: np.ndarray,
    stackBrrvp_GP1_CgP1: np.ndarray,
    stackFrrvp_GP1_CgP1: np.ndarray,
    stackFlrvp_GP1_CgP1: np.ndarray,
    stackBlrvp_GP1_CgP1: np.ndarray,
    strengths: np.ndarray,
    r_c0s: np.ndarray,
    singularity_counts: np.ndarray,
    nu: float = 0.0,
    columns: np.ndarray | None = None,
) -> np.ndarray:
    """Finds Wing Wing influence coefficients (observed from the Earth frame) on the
    GPU, in float64, bit for bit as the CPU finds them.

    It replaces, when the run uses the GPU kernels, the CPU's calculation in
    UnsteadyRingVortexLatticeMethodSolver._calculate_wing_wing_influences and
    _full_wing_wing_influences, which is
    _aerodynamics_functions.expanded_velocities_from_ring_vortices for the columns' ring
    vortices, followed by np.einsum's dot product of those velocities with the unit
    normals. It gives the same singularity counts. It exists because that calculation
    took about 0.5 to 0.8 ms per call on the CPU (about 11% of a mixed precision FAAV
    run), and the GPU computes it in about 0.1 ms. Unlike
    collapsed_velocities_from_ring_vortices_mixed, it is float64 throughout: the
    coefficients form the linear system for the strengths, which amplifies their errors
    (see _gpu_influences.cu). Its arithmetic rounds as the CPU's does, in the same order
    (see _influence_kernel), so the coefficients and counts are the CPU's, bit for bit
    (tests/unit/test_gpu_kernels.py checks this).

    :param stackP_GP1_CgP1: A (N,3) ndarray of floats of the collocation points (in the
        first Airplane's geometry axes, relative to the first Airplane's CG). The units
        are in meters.
    :param stackUnitNormals_GP1: A (N,3) ndarray of floats of the points' unit normals
        (in the first Airplane's geometry axes).
    :param stackBrrvp_GP1_CgP1: A (M,3) ndarray of floats of the M bound ring vortices'
        back right vertices (in the first Airplane's geometry axes, relative to the
        first Airplane's CG). The units are in meters.
    :param stackFrrvp_GP1_CgP1: The same for their front right vertices.
    :param stackFlrvp_GP1_CgP1: The same for their front left vertices.
    :param stackBlrvp_GP1_CgP1: The same for their back left vertices.
    :param strengths: A (M,) ndarray of floats of the ring vortices' strengths (1.0 each
        for the influence coefficients). The units are in meters squared per second.
    :param r_c0s: A (M,4) ndarray of floats of the ring vortices' legs' initial core
        radii, as for expanded_velocities_from_ring_vortices. The units are in meters.
    :param singularity_counts: A (3,) ndarray of int64 of the cumulative singularity
        counts, as for expanded_velocities_from_ring_vortices. Counts are incremented in
        place.
    :param nu: The kinematic viscosity. The units are in meters squared per second. The
        default is 0.0.
    :param columns: A (C,) ndarray of ints of the ring vortices whose columns to find,
        in order, or None for all M. The default is None.
    :return: A (N,C) ndarray of floats of the influence coefficients: column c is ring
        vortex columns[c]'s. They are dimensionless.
    """
    num_points = stackP_GP1_CgP1.shape[0]

    # Without columns, find every ring vortex's column, in order.
    if columns is None:
        columns = np.arange(strengths.shape[0])

    # The column indices as contiguous int64, as the Numba packer expects.
    columns = np.ascontiguousarray(columns, dtype=np.int64)
    num_columns = columns.shape[0]

    # Step 1 (CPU): pack the inputs into the workspace's pinned buffer, and count the
    # degenerate legs (as the CPU counts them, even when there are no points).

    # Make the workspace on the first GPU call (it is shared with the collapsed kernel).
    global _workspace
    if _workspace is None:
        _workspace = _Workspace()

    # The number of float64 inputs: 6 per point (its position and normal) and 21 per
    # column (12 vertex components, c1, 4 c2, and 4 valid flags).
    count = 6 * num_points + 21 * num_columns

    # The result's bytes: 8 per coefficient (float64) plus 1 per hit code (a byte).
    result_bytes = 9 * num_points * num_columns

    # Grow the workspace's buffers if this call needs more: 8 bytes per input, no work
    # arrays, and the result (at least 1 byte, so an empty call still makes the buffer).
    _workspace.ensure(8 * count, 0, max(result_bytes, 1))

    # ensure made both host buffers, so they aren't None.
    assert _workspace.host_inputs is not None
    assert _workspace.host_results is not None

    # The pinned input bytes this call uses, as float64 values for the packer.
    host_doubles = _workspace.host_inputs[: 8 * count].view(np.float64)

    # Pack the inputs (in contiguous float64, as Numba needs) and count the degenerate
    # legs.
    _pack_influence_inputs(
        np.ascontiguousarray(stackP_GP1_CgP1, dtype=float),
        np.ascontiguousarray(stackUnitNormals_GP1, dtype=float),
        np.ascontiguousarray(stackBrrvp_GP1_CgP1, dtype=float),
        np.ascontiguousarray(stackFrrvp_GP1_CgP1, dtype=float),
        np.ascontiguousarray(stackFlrvp_GP1_CgP1, dtype=float),
        np.ascontiguousarray(stackBlrvp_GP1_CgP1, dtype=float),
        np.ascontiguousarray(strengths, dtype=float),
        np.ascontiguousarray(r_c0s, dtype=float),
        float(nu),
        columns,
        singularity_counts,
        host_doubles,
    )

    # Nothing to compute, so skip the GPU (the degenerate legs are already counted).
    if num_points == 0 or num_columns == 0:
        return np.zeros((num_points, num_columns), dtype=float)

    # Step 2: copy the inputs to the GPU in one copy, and take views of each array.

    # CuPy, and the compiled kernel (compiled on the first call).
    cupy, _ = _gpu.require()
    kernel = _influence_kernel()

    # The GPU input bytes this call uses, filled from the pinned host bytes in one copy.
    device_bytes = _workspace.device_inputs[: 8 * count]
    device_bytes.set(_workspace.host_inputs[: 8 * count])

    # The GPU bytes as float64 values, for the kernel's array views below.
    doubles = device_bytes.view(cupy.float64)

    # The points' values per array (3 per point), the number of columns, and where the
    # ring vortices' arrays start (after the points and the normals).
    p = 3 * num_points
    c = num_columns
    rest = 2 * p

    # The outputs, in the workspace's pinned host memory, which the kernel writes into
    # directly (see _Workspace.device_results): the coefficients, then the hit codes.

    # The GPU's view of the result memory.
    results = _workspace.device_results

    # The coefficients: num_points * c float64 values.
    device_influences = results[: 8 * num_points * c].view(cupy.float64)

    # The hit codes: num_points * c bytes after them.
    device_hit_codes = results[8 * num_points * c : 9 * num_points * c]

    # The CPU's views of the same memory: the coefficients as a (num_points, c) matrix,
    # and the hit codes.
    host_influences = (
        _workspace.host_results[: 8 * num_points * c]
        .view(np.float64)
        .reshape(num_points, c)
    )
    host_hit_codes = _workspace.host_results[8 * num_points * c : 9 * num_points * c]

    # Step 3 (GPU): one thread per (point, column), in blocks along the columns.
    kernel(
        # The grid: enough blocks of _INFLUENCE_THREADS to cover the columns (rounded
        # up), by one row of blocks per point.
        (-(-c // _INFLUENCE_THREADS), num_points),
        # The block: _INFLUENCE_THREADS threads.
        (_INFLUENCE_THREADS,),
        # The arguments, in the order of the kernel's C parameters:
        (
            # the points,
            doubles[0:p],
            # their unit normals,
            doubles[p : 2 * p],
            # the ring vortices' vertices,
            doubles[rest : rest + 12 * c],
            # the c1s,
            doubles[rest + 12 * c : rest + 13 * c],
            # the c2s,
            doubles[rest + 13 * c : rest + 17 * c],
            # the valid flags,
            doubles[rest + 17 * c : rest + 21 * c],
            # the counts, as C ints,
            np.int32(num_points),
            np.int32(c),
            # and the outputs.
            device_influences,
            device_hit_codes,
        ),
    )

    # Wait for the GPU to finish, so the outputs are in the pinned host memory.
    cupy.cuda.get_current_stream().synchronize()

    # Count the vertex hits, if there are any: each code's low 3 bits are its start
    # vertex hits (the CPU's index 1), and the bits above them its end vertex hits
    # (index 2).
    if host_hit_codes.any():
        singularity_counts[1] += int((host_hit_codes & 7).sum())
        singularity_counts[2] += int((host_hit_codes >> 3).sum())

    # Copy the coefficients out of the pinned buffer, which the next call reuses.
    influences: np.ndarray = host_influences.copy()
    return influences
