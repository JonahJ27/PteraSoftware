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
   into slices so that a call with few points still fills the GPU), and the result comes
   back in one copy.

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
from typing import Any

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


# The pinned (page locked) host buffer the inputs are packed into, which copies to the
# GPU faster than ordinary memory, and the CuPy memory object that owns it. It is grown
# when a call needs more, and reused otherwise. Each call waits for its result before
# returning, so no copy from it is still running when the next call refills it.
_host_buffer: np.ndarray | None = None
_host_memory: Any = None


def _pinned_buffer(num_bytes: int) -> np.ndarray:
    """Returns a pinned host byte buffer of num_bytes bytes.

    It exists so that each call reuses one pinned buffer instead of allocating one,
    which is slow.

    :param num_bytes: The number of bytes needed.
    :return: A (num_bytes,) uint8 ndarray view of the buffer.
    """
    global _host_buffer, _host_memory
    if _host_buffer is None or _host_buffer.size < num_bytes:
        cupy, _ = _gpu.require()
        size = max(num_bytes, 2 * (0 if _host_buffer is None else _host_buffer.size))
        _host_memory = cupy.cuda.alloc_pinned_memory(size)
        _host_buffer = np.frombuffer(_host_memory, dtype=np.uint8, count=size)
    return _host_buffer[:num_bytes]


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

    Each call copies its inputs to the GPU in one copy, and its result back in one copy.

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

    cupy, _ = _gpu.require()
    pass_a, pass_b, reduce_slices, multiprocessors = _kernels()

    # Step 1 (CPU): pack every input into one pinned buffer: count float64 values, then
    # count float32 values (count = 3 per point and 21 per ring vortex, see _pack_inputs
    # for the layout). It also counts the degenerate legs and returns the near distance
    # squared.
    count = 3 * num_points + 21 * num_rings
    host = _pinned_buffer(12 * count)
    near_sq = _pack_inputs(
        np.ascontiguousarray(stackP_GP1_CgP1, dtype=float),
        *rings,
        host[: 8 * count].view(np.float64),
        host[8 * count :].view(np.float32),
    )

    # Copy the buffer to the GPU in one copy, then take views of each array in it (the
    # views copy nothing; they point the kernels at the right part of the buffer).
    device = cupy.empty(12 * count, dtype=cupy.uint8)
    device.set(host)
    doubles = device[: 8 * count].view(cupy.float64)
    singles = device[8 * count :].view(cupy.float32)
    p = 3 * num_points
    r = num_rings
    deviceRowsP_GP1_CgP1 = doubles[0:p]
    deviceRowsRvp_GP1_CgP1 = doubles[p : p + 12 * r]
    device_c1s = doubles[p + 12 * r : p + 13 * r]
    device_c2s = doubles[p + 13 * r : p + 17 * r]
    device_valid = doubles[p + 17 * r : p + 21 * r]
    deviceRowsP_GP1_Ro = singles[0:p]
    deviceRowsRvp_GP1_Ro = singles[p : p + 12 * r]
    device_float_terms = singles[p + 12 * r : p + 21 * r]

    # The launch layout: blocks of _THREADS points along the grid's x (blocks_x of
    # them), and the ring vortices split into slices of slice_length along its y.
    slices = _num_slices(num_points, num_rings, multiprocessors)
    slice_length = -(-num_rings // slices)
    blocks_x = -(-num_points // _THREADS)

    # The GPU work arrays, one entry per (slice, point): pass_a's partial sums, its near
    # lists and their lengths, and pass_b's vertex hits. Then the result, one row per
    # point: the velocity, then the start and end vertex hits.
    partial = cupy.empty((slices, num_points, 3), dtype=cupy.float64)
    near_list = cupy.empty((slices, num_points, _NEAR_LIST_LENGTH), dtype=cupy.int32)
    near_count = cupy.empty((slices, num_points), dtype=cupy.int32)
    hits = cupy.empty((slices, num_points, 2), dtype=cupy.int32)
    result = cupy.empty((num_points, 5), dtype=cupy.float64)

    # Step 2 (GPU): every leg in float32 except the near ones, which are listed. Each
    # launch is kernel(grid, block, arguments): here a grid of blocks_x by slices
    # blocks, _THREADS threads per block, and the arguments in the order of pass_a's C
    # parameters, with each scalar in its C type (see _kernels). The launches return at
    # once, and the GPU runs them in order.
    near_sq32 = np.float32(near_sq)
    pass_a(
        (blocks_x, slices),
        (_THREADS,),
        (
            deviceRowsP_GP1_Ro,
            np.int32(num_points),
            deviceRowsRvp_GP1_Ro,
            device_float_terms,
            np.int32(num_rings),
            np.int32(slice_length),
            near_sq32,
            partial,
            near_list,
            near_count,
        ),
    )

    # Step 3 (GPU): the listed near legs in float64, with the vertex hits.
    pass_b(
        (blocks_x, slices),
        (_THREADS,),
        (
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
            near_sq32,
            partial,
            near_list,
            near_count,
            hits,
        ),
    )

    # Step 4 (GPU): each point's total over the slices.
    reduce_slices(
        (blocks_x,),
        (_THREADS,),
        (partial, hits, np.int32(num_points), np.int32(slices), result),
    )

    # Copy the result back in one copy (this waits for the GPU to finish), and add the
    # vertex hits to the counts as the CPU kernel does: index 1 counts points on a leg's
    # start vertex, and index 2 points on its end vertex.
    host_result = result.get()
    singularity_counts[1] += int(host_result[:, 3].sum())
    singularity_counts[2] += int(host_result[:, 4].sum())
    stackVInd_GP1__E: np.ndarray = np.ascontiguousarray(host_result[:, :3])
    return stackVInd_GP1__E
