// =======================================================================================
// The CUDA source of the GPU's mixed precision collapsed ring vortex kernel.
//
// pterasoftware/_gpu_kernels.py reads this file and compiles it at run time: its
// _kernels function hands the text to cupy.RawModule, which compiles it with NVIDIA's
// run time compiler (NVRTC, installed with the CUDA toolkit wheels from
// requirements_gpu.txt) into machine code for the GPU in use. CuPy caches the compiled
// code on disk, so only the first run on a machine pays the compile cost (about a
// second). The overview of the kernel (what it computes, its steps, and how it mimics
// the CPU kernel) is in that module's docstring. This file is CUDA C++: C++ with GPU
// extensions.
//
// THREADS (threads per block, and ring vortices per shared memory tile) and LIST (near
// legs recorded per point and slice) aren't defined here: _kernels passes them to the
// compiler (-DTHREADS=..., -DLIST=...) from _gpu_kernels.py's _THREADS and
// _NEAR_LIST_LENGTH, so each is defined in one place.
//
// ---------------------------------------------------------------------------------------
// The CUDA keywords used
// ---------------------------------------------------------------------------------------
//
// - A function marked __global__ is a kernel: the Python side launches it on the GPU,
//   where it runs once per thread, many threads at once (pass_a, pass_b, and
//   reduce_slices). Each thread finds its own work from its indices (blockIdx, the
//   block's position in the launch's grid, and threadIdx, the thread's position in its
//   block).
// - A function marked __device__ is a helper that only GPU code can call (leg32, leg64,
//   seg_near, and ring_far). __forceinline__ copies its body into each caller, so a call
//   costs nothing.
// - extern "C" keeps the C++ compiler from changing (mangling) the kernels' names, so
//   the Python side can find them by their plain names (module.get_function("pass_a")).
// - __shared__ arrays live in fast memory shared by one block's threads, and
//   __syncthreads() waits until every thread of the block reaches it.
// - __restrict__ promises the compiler that the arrays don't overlap, which lets it
//   cache their reads.
//
// ---------------------------------------------------------------------------------------
// The arrays (num_rings ring vortices, num_points points)
// ---------------------------------------------------------------------------------------
//
// Every input array is written by _gpu_kernels.py's _pack_inputs and copied to the GPU in
// one buffer. Each is a 2D array stored flat, row after row, so element (row, column) of
// an array with num_columns columns is array[row * num_columns + column]. For example,
// rowsRvp_GP1_CgP1[(4 + leg) * num_rings + ring] is row 4 + leg (the y component of
// vertex leg) of ring vortex ring.
//
// The names follow docs/AXES_POINTS_AND_FRAMES.md. The rows prefix means one component
// per row (row 0 every x component, then y, then z), and Rvp all four corner points of
// each ring vortex. Every vector is in the first Airplane's geometry axes (GP1). The
// arrays and values relative to the rounding origin (_Ro: the centroid of the call's
// points) are in float32, for the float32 legs; those relative to the first Airplane's CG
// (_CgP1) are the original float64 values, for the float64 legs. Induced velocities are
// observed from the Earth frame (__E).
//
// - rowsP_GP1_Ro: (3, num_points) float32. The points relative to the rounding origin:
//   row 0 their x components, row 1 y, row 2 z. In meters.
// - rowsP_GP1_CgP1: (3, num_points) float64. The points relative to the CG, in the same
//   layout.
// - rowsRvp_GP1_Ro: (12, num_rings) float32. The ring vortices' corner points (vertices)
//   relative to the rounding origin. Rows 0 to 3 are the x components of vertices 0 to 3
//   (back right, front right, front left, back left), rows 4 to 7 their y components,
//   and rows 8 to 11 their z components. Leg k runs from vertex k to vertex (k + 1) % 4,
//   so legs 0 to 3 are the right, front, left, and back legs, as on the CPU. In meters.
// - rowsRvp_GP1_CgP1: (12, num_rings) float64. The vertices relative to the CG, in the
//   same layout.
// - float_terms: (9, num_rings) float32. Each ring vortex's float32 terms:
//   - row 0: c1, its strength over 4 pi (square meters per second);
//   - rows 1 to 4: each leg's c2, its length squared times its core radius squared
//     (meters to the fourth);
//   - rows 5 to 7: the x, y, and z of the center of its bounding sphere (the mean of its
//     vertices), relative to the rounding origin;
//   - row 8: the sphere's reach, its radius plus the near distance plus small margins.
// - c1s: (num_rings,) float64 and c2s: (4, num_rings) float64. The same c1 and c2 as
//   float_terms' rows 0 to 4, in float64, for leg64.
// - valid: (4, num_rings) float64. 1.0 for a leg that isn't degenerate and 0.0 for one
//   that is (shorter than float64's epsilon), as on the CPU.
//
// The work arrays, written by the kernels (one entry per slice and point):
//
// - partial: (num_slices, num_points, 3) float64. Each slice's sum of velocities at
//   each point: pass_a writes the far legs' sum, and pass_b adds the near legs' sum.
// - near_list: (num_slices, num_points, LIST) int. The near legs pass_a found, each as
//   a leg code, 4 * ring index + leg.
// - near_count: (num_slices, num_points) int. How many near legs pass_a found (it can
//   exceed LIST, which makes pass_b search the slice again).
// - hits: (num_slices, num_points, 2) int. pass_b's start and end vertex hit counts.
//
// ---------------------------------------------------------------------------------------
// The thread layout of pass_a and pass_b
// ---------------------------------------------------------------------------------------
//
// Each thread handles one point. The launch's grid is blocks of THREADS threads along x,
// enough to cover the points, by num_slices along y: the ring vortices are split into
// num_slices slices of slice_length, each handled by separate blocks, so that a call
// with few points still gives the GPU enough blocks to fill it. Each (slice, point) pair
// writes its own entry of the work arrays, and reduce_slices adds the slices.
//
// ---------------------------------------------------------------------------------------
// Why the near tests use __fadd_rn and the like
// ---------------------------------------------------------------------------------------
//
// The near test (seg_near) and the bounding sphere test (ring_far) use round to nearest
// intrinsics (__fmul_rn, __fadd_rn, __fsub_rn, __fdiv_rn), which the compiler never
// fuses into multiply adds or changes under --use_fast_math. So both passes, which each
// evaluate these tests, always agree on which legs are near: a leg left out of pass_a's
// float32 sum is always added by pass_b, and never twice.
// =======================================================================================

// ---------------------------------------------------------------------------------------
// leg32: one leg's induced velocity at one point, in float32.
//  VALIDATED CORRECT, VALIDATED AGAINST PYTHON KERNEL
// The float32 version of the CPU kernel's _ring_vortex_leg. r1 = (r1X_GP1, r1Y_GP1, r1Z_GP1) and
// r2 = (r2X_GP1, r2Y_GP1, r2Z_GP1) are the vectors from the point to the leg's start and end
// vertices, r1 and r2 their lengths, c1 the ring vortex's strength over 4 pi, and c2
// the leg's length squared times its core radius squared. The velocity is
//
//     c_4 * r3,  with  r3 = r1 x r0  (r0 = r2 - r1, the vector along the leg),
//     c_4 = c1 * (r1 + r2) * (r1 * r2 - r1 . r2) / (r1 * r2 * (|r3|^2 + c2)).
//
// This is the Biot-Savart law for a straight vortex segment, with the core term c2
// keeping it finite at the leg. As on the CPU, (r1 * r2 - c_3), with c_3 = r1 . r2, is
// written as |r3|^2 / (r1 * r2 + c_3) when c_3 >= 0, which avoids the cancellation of
// two nearly equal numbers far from the leg. A zero denominator (the point exactly on a
// vertex, or a degenerate leg) gives a zero velocity, as on the CPU; such legs are
// near, so pass_b evaluates them in float64 anyway.
//
// Differences from the CPU kernel, all identical in exact arithmetic, and chosen for
// speed (each differs only at float32 round off, below the error float32 already has):
// 1. r0 is r2 - r1 here, but V_end - V_start on the CPU (computed once per ring vortex,
//    before the loop over points, and passed in). r2 - r1 = (V_end - p) - (V_start - p)
//    = V_end - V_start. This form needs only r1 and r2, which are already in registers
//    (each vertex's vector is shared by two legs), so the loop reads less shared memory
//    and holds fewer registers, which is what limits this kernel's speed. Its extra
//    rounding is about u * (r1 + r2), the same size as the u * R error that rounding
//    the vertices to float32 already put into r0 either way (u float32's unit roundoff,
//    R the coordinates' extent). leg64 computes r0 as the CPU does.
// 2. One division instead of the CPU's two: the numerator's division is folded into
//    the denominator, c1 (r1 + r2) [r3_sq / (r1 r2 + c_3)] / base = c1 (r1 + r2) r3_sq /
//    [base (r1 r2 + c_3)], because a GPU divides more slowly than it multiplies.
// 3. It returns the velocity c_4 * r3. The CPU's _ring_vortex_leg returns c_4 and r3
//    separately only to keep its own float64 bits stable (see its docstring), which
//    doesn't apply to a float32 evaluation.
// 4. The coordinates are relative to an origin at the points' centroid (r1 is
//    rowsRvp_GP1_Ro - rowsP_GP1_Ro here, vertices - point on the CPU), which is what
//    lets float32 hold them accurately.
// 5. --use_fast_math makes sqrtf and the division the GPU's fast approximate ones
//    (within about 2 units in the last place), where the CPU's are correctly rounded.
// ---------------------------------------------------------------------------------------
__device__ __forceinline__ void leg32(
    float r1X_GP1, float r1Y_GP1, float r1Z_GP1, float r1, float r2X_GP1, float r2Y_GP1, float r2Z_GP1,
    float r2, float c1, float c2, float* vIndX_GP1__E, float* vIndY_GP1__E, float* vIndZ_GP1__E)
{
    // r0 = r2 - r1, not the CPU's V_end - V_start: identical in exact arithmetic,
    // chosen for speed (difference 1 above).
    float r0X_GP1 = r2X_GP1 - r1X_GP1;
    float r0Y_GP1 = r2Y_GP1 - r1Y_GP1;
    float r0Z_GP1 = r2Z_GP1 - r1Z_GP1;
    // r3 = r1 x r0, the cross product, perpendicular to both the leg and the vector from
    // the point to the leg. The velocity points along it.
    float r3X_GP1 = r1Y_GP1 * r0Z_GP1 - r1Z_GP1 * r0Y_GP1;
    float r3Y_GP1 = r1Z_GP1 * r0X_GP1 - r1X_GP1 * r0Z_GP1;
    float r3Z_GP1 = r1X_GP1 * r0Y_GP1 - r1Y_GP1 * r0X_GP1;
    // |r3|^2, which is (the leg's length times the point's distance from the leg's line)
    // squared.
    float r3_sq = r3X_GP1 * r3X_GP1 + r3Y_GP1 * r3Y_GP1 + r3Z_GP1 * r3Z_GP1;
    float r1_times_r2 = r1 * r2;
    // c_3 = r1 . r2, the dot product. It is negative when the point sees the leg at more
    // than 90 degrees (the point is beside the leg), and positive otherwise.
    float c_3 = r1X_GP1 * r2X_GP1 + r1Y_GP1 * r2Y_GP1 + r1Z_GP1 * r2Z_GP1;
    // The denominator's common factor: r1 r2 (|r3|^2 + c2). The core term c2 keeps it
    // from vanishing on the leg's line.
    float base = r1_times_r2 * (r3_sq + c2);
    float denominator;
    float numerator;
    if (c_3 >= 0.0f) {
        // c_4 = c1 (r1 + r2) [r3_sq / (r1 r2 + c_3)] / base, with one division.
        denominator = base * (r1_times_r2 + c_3);
        numerator = c1 * (r1 + r2) * r3_sq;
    } else {
        // c_4 = c1 (r1 + r2) (r1 r2 - c_3) / base.
        denominator = base;
        numerator = c1 * (r1 + r2) * (r1_times_r2 - c_3);
    }
    // A zero denominator (the point on a vertex, or a degenerate leg) gives no velocity.
    float c_4 = (denominator != 0.0f) ? numerator / denominator : 0.0f;
    *vIndX_GP1__E = c_4 * r3X_GP1;
    *vIndY_GP1__E = c_4 * r3Y_GP1;
    *vIndZ_GP1__E = c_4 * r3Z_GP1;
}

// ---------------------------------------------------------------------------------------
// seg_near: whether a point is within the near distance of a leg segment.
//
// r1 and r2 are the vectors from the point to the leg's start and end vertices (in
// float32, relative coordinates). The closest point of the segment to the point is
// r1 + t r0, with t = -(r1 . r0) / |r0|^2 clamped to [0, 1]. The pair is near when that
// closest point is within the near distance, compared as squares (near_sq). Round to
// nearest intrinsics make the result identical wherever it is evaluated (see the
// comment at the top of this file).
// ---------------------------------------------------------------------------------------
__device__ __forceinline__ bool seg_near(
    float r1X_GP1, float r1Y_GP1, float r1Z_GP1, float r2X_GP1, float r2Y_GP1, float r2Z_GP1, float near_sq)
{
    // r0, the vector along the leg, and its length squared.
    float r0X_GP1 = __fsub_rn(r2X_GP1, r1X_GP1);
    float r0Y_GP1 = __fsub_rn(r2Y_GP1, r1Y_GP1);
    float r0Z_GP1 = __fsub_rn(r2Z_GP1, r1Z_GP1);
    float r0_sq = __fadd_rn(__fadd_rn(__fmul_rn(r0X_GP1, r0X_GP1), __fmul_rn(r0Y_GP1, r0Y_GP1)),
                            __fmul_rn(r0Z_GP1, r0Z_GP1));
    // t, the fraction along the leg of the segment's point closest to the point: the
    // projection onto the leg, clamped to the segment [0, 1]. A degenerate leg (zero
    // length) keeps t = 0, its start vertex.
    float t = 0.0f;
    if (r0_sq > 0.0f) {
        float r1_dot_r0 = __fadd_rn(__fadd_rn(__fmul_rn(r1X_GP1, r0X_GP1), __fmul_rn(r1Y_GP1, r0Y_GP1)),
                                    __fmul_rn(r1Z_GP1, r0Z_GP1));
        t = fminf(1.0f, fmaxf(0.0f, __fdiv_rn(-r1_dot_r0, r0_sq)));
    }
    // The vector from the point to that closest point, and its length squared.
    float closestX_GP1 = __fadd_rn(r1X_GP1, __fmul_rn(t, r0X_GP1));
    float closestY_GP1 = __fadd_rn(r1Y_GP1, __fmul_rn(t, r0Y_GP1));
    float closestZ_GP1 = __fadd_rn(r1Z_GP1, __fmul_rn(t, r0Z_GP1));
    float distance_sq = __fadd_rn(
        __fadd_rn(__fmul_rn(closestX_GP1, closestX_GP1), __fmul_rn(closestY_GP1, closestY_GP1)),
        __fmul_rn(closestZ_GP1, closestZ_GP1));
    return distance_sq <= near_sq;
}

// ---------------------------------------------------------------------------------------
// ring_far: whether a point is outside a ring vortex's bounding sphere.
//
// The sphere's reach already includes the near distance, so a point outside it can't
// be near any of the ring vortex's legs, and pass_a skips the four per leg near tests
// for it. About 99% of the ring vortices are far from any given point.
// ---------------------------------------------------------------------------------------
__device__ __forceinline__ bool ring_far(
    float centerX_GP1_Ro, float centerY_GP1_Ro, float centerZ_GP1_Ro, float reach, float PX_GP1_Ro,
    float PY_GP1_Ro, float PZ_GP1_Ro)
{
    // The distance squared from the point to the sphere's center, against the reach
    // squared.
    float toCenterX_GP1 = __fsub_rn(centerX_GP1_Ro, PX_GP1_Ro);
    float toCenterY_GP1 = __fsub_rn(centerY_GP1_Ro, PY_GP1_Ro);
    float toCenterZ_GP1 = __fsub_rn(centerZ_GP1_Ro, PZ_GP1_Ro);
    float distance_sq = __fadd_rn(
        __fadd_rn(__fmul_rn(toCenterX_GP1, toCenterX_GP1), __fmul_rn(toCenterY_GP1, toCenterY_GP1)),
        __fmul_rn(toCenterZ_GP1, toCenterZ_GP1));
    return distance_sq > __fmul_rn(reach, reach);
}

// ---------------------------------------------------------------------------------------
// leg64: one leg's induced velocity at one point, in float64, exactly as on the CPU.
// VALIDATED AGAINST PYTHON KERNEL
// The CPU kernel's _ring_vortex_leg on the float64 coordinates (not relative ones), in
// its order: r1 and r2 from the point to the vertices, r0 from the start vertex to the
// end vertex (from the vertices themselves, as on the CPU), the lengths r1 and r2, r3 =
// r1 x r0, c_3 = r1 . r2, and c_4 with the CPU's two divisions. It adds the velocity to
// (vIndX_GP1__E, vIndY_GP1__E, vIndZ_GP1__E). It also counts the vertex hits as the CPU kernel does: a point
// exactly on the leg's start vertex (r1 == 0) is a start hit, and otherwise one exactly
// on its end vertex (r2 == 0) an end hit, and a degenerate leg (valid 0.0) counts none.
//
// It reads ring vortex ring's leg leg from the float64 arrays (rowsRvp_GP1_CgP1, c1s, c2s, and
// valid; see the comment at the top of this file), at the point (PX_GP1_Ro, PY_GP1_Ro,
// PZ_GP1_Ro).
//
// Differences from the CPU kernel:
// 1. r0 is computed here for each point, where the CPU computes it once per ring vortex
//    before its loop over points. It is the same subtraction of the same float64
//    values, so the bits are identical.
// 2. The CPU packs each point's start and end hit counts into one float64 (see
//    _VERTEX_HIT_BASE) and tests "r1 == 0 or r2 == 0" with a bitwise or, both to keep
//    its vectorized loop fast. Here they are plain integer counts with an if and else
//    if. The counts are identical.
// 3. The compiler (NVRTC, here; LLVM on the CPU) chooses which multiplies and adds to
//    fuse into one rounding, so the result can differ from the CPU's at float64 round
//    off, about 1e-16 relative.
// ---------------------------------------------------------------------------------------
__device__ __forceinline__ void leg64(
    double PX_GP1_CgP1, double PY_GP1_CgP1, double PZ_GP1_CgP1, const double* rowsRvp_GP1_CgP1,
    const double* c1s, const double* c2s, const double* valid, int num_rings, int leg,
    int ring, double* vIndX_GP1__E, double* vIndY_GP1__E, double* vIndZ_GP1__E, int* start_hits,
    int* end_hits)
{
    int end_vertex = (leg + 1) % 4;
    // r1 and r2: from the point to the leg's start vertex (vertex leg) and end vertex.
    // Rows leg, 4 + leg, and 8 + leg of vertices are the start vertex's x, y, and z.
    double r1X_GP1 = rowsRvp_GP1_CgP1[leg * num_rings + ring] - PX_GP1_CgP1;
    double r1Y_GP1 = rowsRvp_GP1_CgP1[(4 + leg) * num_rings + ring] - PY_GP1_CgP1;
    double r1Z_GP1 = rowsRvp_GP1_CgP1[(8 + leg) * num_rings + ring] - PZ_GP1_CgP1;
    double r2X_GP1 = rowsRvp_GP1_CgP1[end_vertex * num_rings + ring] - PX_GP1_CgP1;
    double r2Y_GP1 = rowsRvp_GP1_CgP1[(4 + end_vertex) * num_rings + ring] - PY_GP1_CgP1;
    double r2Z_GP1 = rowsRvp_GP1_CgP1[(8 + end_vertex) * num_rings + ring] - PZ_GP1_CgP1;
    // r0: from the start vertex to the end vertex, from the vertices as on the CPU.
    double r0X_GP1 = rowsRvp_GP1_CgP1[end_vertex * num_rings + ring] - rowsRvp_GP1_CgP1[leg * num_rings + ring];
    double r0Y_GP1 = rowsRvp_GP1_CgP1[(4 + end_vertex) * num_rings + ring] - rowsRvp_GP1_CgP1[(4 + leg) * num_rings + ring];
    double r0Z_GP1 = rowsRvp_GP1_CgP1[(8 + end_vertex) * num_rings + ring] - rowsRvp_GP1_CgP1[(8 + leg) * num_rings + ring];
    // From here on, the CPU kernel's _ring_vortex_leg, line for line. The lengths of r1
    // and r2 (the CPU kernel finds them once per vertex, before calling
    // _ring_vortex_leg).
    double r1 = sqrt(r1X_GP1 * r1X_GP1 + r1Y_GP1 * r1Y_GP1 + r1Z_GP1 * r1Z_GP1);
    double r2 = sqrt(r2X_GP1 * r2X_GP1 + r2Y_GP1 * r2Y_GP1 + r2Z_GP1 * r2Z_GP1);

    // r3_GP1 = r1_GP1 x r0_GP1, which equals r1_GP1 x r2_GP1 but avoids cancellation far
    // from the leg.
    double r3X_GP1 = r1Y_GP1 * r0Z_GP1 - r1Z_GP1 * r0Y_GP1;
    double r3Y_GP1 = r1Z_GP1 * r0X_GP1 - r1X_GP1 * r0Z_GP1;
    double r3Z_GP1 = r1X_GP1 * r0Y_GP1 - r1Y_GP1 * r0X_GP1;

    double r3_sq = r3X_GP1 * r3X_GP1 + r3Y_GP1 * r3Y_GP1 + r3Z_GP1 * r3Z_GP1;
    double r1_times_r2 = r1 * r2;
    double c_3 = r1X_GP1 * r2X_GP1 + r1Y_GP1 * r2Y_GP1 + r1Z_GP1 * r2Z_GP1;

    // The denominator is zero if the point is exactly on one of the leg's vertices. It
    // is also zero for a degenerate leg: its r0_GP1 is zero, so r3_GP1 is zero, and its
    // c2 is 0.0. Either way the leg contributes nothing. The CPU selects 0.0 for c_4
    // instead of skipping the addition, which adds the same 0.0 to its sums.
    double denominator = r1_times_r2 * (r3_sq + c2s[leg * num_rings + ring]);
    if (denominator != 0.0) {
        // r1 * r2 - c_3 in the form that doesn't cancel for this angle.
        double numerator = (c_3 >= 0.0) ? r3_sq / (r1_times_r2 + c_3) : r1_times_r2 - c_3;
        double c_4 = c1s[ring] * (r1 + r2) * numerator / denominator;
        *vIndX_GP1__E += c_4 * r3X_GP1;
        *vIndY_GP1__E += c_4 * r3Y_GP1;
        *vIndZ_GP1__E += c_4 * r3Z_GP1;
    }

    // The vertex hits: whether the point is exactly on this leg's start vertex or, if
    // not, exactly on its end vertex. Testing only r1 and r2 is enough: if either is
    // 0.0, the denominator above is 0.0 too, so this is the same as asking whether the
    // point is on a vertex. A degenerate leg's two vertices coincide, and degenerate
    // legs never count hits, so only a valid leg's hits are counted.
    if (valid[leg * num_rings + ring] != 0.0) {
        if (r1 == 0.0) {
            *start_hits += 1;
        } else if (r2 == 0.0) {
            *end_hits += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------
// pass_a: every leg in float32, except the near ones, which it records for pass_b.
//
// Each thread is one point (grid x) and each block row one slice of the ring vortices
// (grid y). The block walks its slice in tiles of THREADS ring vortices: its threads
// first copy one tile's float32 vertices and terms into shared memory (one ring vortex
// each), then every thread evaluates all of the tile's ring vortices at its point. Per
// ring vortex, it finds the four vectors from its point to the vertices and their
// lengths once (each vertex is shared by two legs, as on the CPU), evaluates the four
// legs with leg32, and adds each to the tile's float32 sum, unless the ring vortex's
// bounding sphere reaches the point and seg_near finds the leg near. A near leg is left
// out of the sum, and its code (4 * ring index + leg) goes in the point's near list.
//
// Each tile's float32 sum is added into a float64 sum, so the float32 rounding of the
// sum grows with a tile's length, not the slice's. The ring vortices are added in index
// order, so the result doesn't depend on scheduling.
//
// It holds no float64 leg code: with it, a thread needed about 102 registers, without
// it about 64, so many more threads run at once (about 3 times faster).
//
// Inputs: rowsP_GP1_Ro, rowsRvp_GP1_Ro, and float_terms (see the comment at the top
// of this file), num_points and num_rings, slice_length (ring vortices per slice), and
// near_sq (the near distance squared, in square meters). Outputs, at this thread's
// (slice, point): partial (the far legs' sum), near_list, and near_count.
//
// Differences from the CPU kernel's summation (round off only):
// 1. The CPU adds a ring vortex's four legs together first (leg 0 + 1 + 2 + 3), then
//    adds that into the point's float64 sum. Here each leg is added into the tile's
//    float32 sum in turn, and each tile's sum into the float64 sum.
// 2. The far legs' sum is float32 within a tile (the CPU's is float64 throughout).
//    That is the source of the kernel's error floor of about 1e-6 of the peak velocity.
// 3. The near legs are added later, by pass_b, instead of in their place in the ring
//    order.
// ---------------------------------------------------------------------------------------
extern "C" __global__ void pass_a(
    const float* __restrict__ rowsP_GP1_Ro, int num_points,
    const float* __restrict__ rowsRvp_GP1_Ro, const float* __restrict__ float_terms,
    int num_rings, int slice_length, float near_sq, double* __restrict__ partial,
    int* __restrict__ near_list, int* __restrict__ near_count)
{
    // One tile of ring vortices in shared memory: column t holds ring vortex
    // tile_start + t's 12 float32 vertex rows (as in rowsRvp_GP1_Ro) and 9 float32
    // term rows (as in float_terms). Every thread of the block reads all of it.
    __shared__ float tileRvp_GP1_Ro[12][THREADS];
    __shared__ float tile_float_terms[9][THREADS];

    // This thread's point, and the block's slice of ring vortices, [slice_start,
    // slice_stop).
    int thread = threadIdx.x;
    int point = blockIdx.x * THREADS + thread;
    int slice = blockIdx.y;
    int slice_start = slice * slice_length;
    int slice_stop = min(num_rings, slice_start + slice_length);

    // Threads past the last point still help load the tiles, but evaluate nothing.
    bool active = point < num_points;

    // The point, relative to the origin (rows 0, 1, and 2 of rowsP_GP1_Ro).
    float PX_GP1_Ro = active ? rowsP_GP1_Ro[point] : 0.0f;
    float PY_GP1_Ro = active ? rowsP_GP1_Ro[num_points + point] : 0.0f;
    float PZ_GP1_Ro = active ? rowsP_GP1_Ro[2 * num_points + point] : 0.0f;

    // The slice's far legs' velocity sum at the point, in float64, and the near legs
    // found so far. This thread's near list starts at list_start in near_list.
    double vIndX_GP1__E = 0.0;
    double vIndY_GP1__E = 0.0;
    double vIndZ_GP1__E = 0.0;
    int num_near = 0;
    long long list_start = ((long long)slice * num_points + point) * LIST;

    for (int tile_start = slice_start; tile_start < slice_stop; tile_start += THREADS) {
        // Load the tile: thread t copies ring vortex tile_start + t, all 21 rows.
        int loading_ring = tile_start + thread;
        if (loading_ring < slice_stop) {
            for (int row = 0; row < 12; row++)
                tileRvp_GP1_Ro[row][thread] = rowsRvp_GP1_Ro[row * num_rings + loading_ring];
            for (int row = 0; row < 9; row++)
                tile_float_terms[row][thread] = float_terms[row * num_rings + loading_ring];
        }
        // Wait until the whole tile is loaded before any thread reads it.
        __syncthreads();
        if (active) {
            // This tile's far legs' velocity sum, in float32.
            float tileVIndX_GP1__E = 0.0f;
            float tileVIndY_GP1__E = 0.0f;
            float tileVIndZ_GP1__E = 0.0f;
            // The last tile of a slice can be shorter than THREADS.
            int tile_length = min(THREADS, slice_stop - tile_start);
            for (int tile_ring = 0; tile_ring < tile_length; tile_ring++) {
                // The vectors from the point to the ring vortex's four vertices, and their
                // lengths. Leg k uses vertex k as its r1 and vertex k + 1 as its r2. The
                // CPU kernel shares them between legs the same way (its d0 to d3 and n0
                // to n3).
                float toVertexX_GP1[4];
                float toVertexY_GP1[4];
                float toVertexZ_GP1[4];
                float to_vertex_length[4];
                for (int vertex = 0; vertex < 4; vertex++) {
                    toVertexX_GP1[vertex] = tileRvp_GP1_Ro[vertex][tile_ring] - PX_GP1_Ro;
                    toVertexY_GP1[vertex] = tileRvp_GP1_Ro[4 + vertex][tile_ring] - PY_GP1_Ro;
                    toVertexZ_GP1[vertex] = tileRvp_GP1_Ro[8 + vertex][tile_ring] - PZ_GP1_Ro;
                    to_vertex_length[vertex] = sqrtf(
                        toVertexX_GP1[vertex] * toVertexX_GP1[vertex]
                        + toVertexY_GP1[vertex] * toVertexY_GP1[vertex]
                        + toVertexZ_GP1[vertex] * toVertexZ_GP1[vertex]);
                }
                // Whether the point is outside the ring vortex's bounding sphere (term
                // rows 5 to 8), in which case none of its legs is near.
                bool ring_is_far = ring_far(
                    tile_float_terms[5][tile_ring], tile_float_terms[6][tile_ring],
                    tile_float_terms[7][tile_ring], tile_float_terms[8][tile_ring], PX_GP1_Ro, PY_GP1_Ro,
                    PZ_GP1_Ro);
                // The ring vortex's strength over 4 pi (term row 0).
                float c1 = tile_float_terms[0][tile_ring];
                for (int leg = 0; leg < 4; leg++) {
                    int end_vertex = (leg + 1) & 3;
                    // The leg's float32 velocity, with its c2 (term row 1 + leg). It is
                    // computed even for a near leg, whose result is then discarded: every
                    // thread taking the same path runs faster on a GPU than branching.
                    float legVIndX_GP1__E;
                    float legVIndY_GP1__E;
                    float legVIndZ_GP1__E;
                    leg32(toVertexX_GP1[leg], toVertexY_GP1[leg], toVertexZ_GP1[leg],
                          to_vertex_length[leg], toVertexX_GP1[end_vertex],
                          toVertexY_GP1[end_vertex], toVertexZ_GP1[end_vertex],
                          to_vertex_length[end_vertex], c1, tile_float_terms[1 + leg][tile_ring],
                          &legVIndX_GP1__E, &legVIndY_GP1__E, &legVIndZ_GP1__E);
                    if (!ring_is_far
                        && seg_near(toVertexX_GP1[leg], toVertexY_GP1[leg], toVertexZ_GP1[leg],
                                    toVertexX_GP1[end_vertex], toVertexY_GP1[end_vertex],
                                    toVertexZ_GP1[end_vertex], near_sq)) {
                        // A near leg: leave it to pass_b, listed by its leg code. A full
                        // list still counts it, and pass_b then searches the slice again.
                        if (num_near < LIST)
                            near_list[list_start + num_near] = 4 * (tile_start + tile_ring) + leg;
                        num_near++;
                    } else {
                        // A far leg: add its float32 velocity to the tile's sum.
                        tileVIndX_GP1__E += legVIndX_GP1__E;
                        tileVIndY_GP1__E += legVIndY_GP1__E;
                        tileVIndZ_GP1__E += legVIndZ_GP1__E;
                    }
                }
            }
            // Add the tile's float32 sum to the slice's float64 sum.
            vIndX_GP1__E += (double)tileVIndX_GP1__E;
            vIndY_GP1__E += (double)tileVIndY_GP1__E;
            vIndZ_GP1__E += (double)tileVIndZ_GP1__E;
        }
        // Wait until every thread is done with this tile before loading the next.
        __syncthreads();
    }
    // Write this (slice, point)'s far legs' sum and near leg count.
    if (active) {
        long long out = ((long long)slice * num_points + point) * 3;
        partial[out] = vIndX_GP1__E;
        partial[out + 1] = vIndY_GP1__E;
        partial[out + 2] = vIndZ_GP1__E;
        near_count[(long long)slice * num_points + point] = num_near;
    }
}

// ---------------------------------------------------------------------------------------
// pass_b: each point's near legs in float64, added to pass_a's partial sums.
//
// Same layout as pass_a: one thread per (slice, point). It evaluates each leg in the
// point's near list with leg64 (the CPU kernel's float64 formulas) and adds them to the
// point's partial sum for the slice, with their vertex hits. A point whose list
// overflowed searches its slice again with exactly pass_a's tests (ring_far, then
// seg_near), so it finds exactly the legs pass_a left out. Most points have no near
// legs and return at once.
//
// Inputs: rowsP_GP1_CgP1, rowsP_GP1_Ro, rowsRvp_GP1_CgP1, c1s, c2s, valid, rowsRvp_GP1_Ro, and
// float_terms (see the comment at the top of this file; the float32 ones only for a
// search of the slice), num_points and num_rings, slice_length, near_sq, and pass_a's
// near_list and near_count. Outputs, at this thread's (slice, point): partial (the near
// legs' sum added) and hits (the start and end vertex hit counts).
//
// Difference from the CPU kernel (round off only): the near legs are summed among
// themselves, in ring order, and that sum is added after the far legs' sum, where the
// CPU adds every leg in one ring ordered sum. Each leg's own value is the CPU's (leg64).
// ---------------------------------------------------------------------------------------
extern "C" __global__ void pass_b(
    const double* __restrict__ rowsP_GP1_CgP1, const float* __restrict__ rowsP_GP1_Ro,
    int num_points, const double* __restrict__ rowsRvp_GP1_CgP1, const double* __restrict__ c1s,
    const double* __restrict__ c2s, const double* __restrict__ valid,
    const float* __restrict__ rowsRvp_GP1_Ro, const float* __restrict__ float_terms,
    int num_rings, int slice_length, float near_sq, double* __restrict__ partial,
    const int* __restrict__ near_list, const int* __restrict__ near_count,
    int* __restrict__ hits)
{
    // This thread's point and slice, and their entry in the work arrays.
    int point = blockIdx.x * blockDim.x + threadIdx.x;
    int slice = blockIdx.y;
    if (point >= num_points) return;
    long long slice_point = (long long)slice * num_points + point;
    int num_near = near_count[slice_point];
    int start_hits = 0;
    int end_hits = 0;
    if (num_near > 0) {
        // The point relative to the CG, in float64 (rows 0, 1, and 2 of rowsP_GP1_CgP1).
        double PX_GP1_CgP1 = rowsP_GP1_CgP1[point];
        double PY_GP1_CgP1 = rowsP_GP1_CgP1[num_points + point];
        double PZ_GP1_CgP1 = rowsP_GP1_CgP1[2 * num_points + point];
        // The near legs' velocity sum, in float64.
        double vIndX_GP1__E = 0.0;
        double vIndY_GP1__E = 0.0;
        double vIndZ_GP1__E = 0.0;
        if (num_near <= LIST) {
            // The usual case: the listed legs. A leg code is 4 * ring + leg, so its low
            // two bits (leg_code & 3) are the leg and the rest (leg_code >> 2) the ring.
            for (int i = 0; i < num_near; i++) {
                int leg_code = near_list[slice_point * LIST + i];
                leg64(PX_GP1_CgP1, PY_GP1_CgP1, PZ_GP1_CgP1, rowsRvp_GP1_CgP1, c1s, c2s, valid, num_rings, leg_code & 3,
                      leg_code >> 2, &vIndX_GP1__E, &vIndY_GP1__E, &vIndZ_GP1__E, &start_hits, &end_hits);
            }
        } else {
            // The list overflowed: search the slice again with pass_a's tests, on the
            // same float32 relative coordinates pass_a used, so they find the same legs.
            float PX_GP1_Ro = rowsP_GP1_Ro[point];
            float PY_GP1_Ro = rowsP_GP1_Ro[num_points + point];
            float PZ_GP1_Ro = rowsP_GP1_Ro[2 * num_points + point];
            int slice_start = slice * slice_length;
            int slice_stop = min(num_rings, slice_start + slice_length);
            for (int ring = slice_start; ring < slice_stop; ring++) {
                if (ring_far(float_terms[5 * num_rings + ring], float_terms[6 * num_rings + ring], float_terms[7 * num_rings + ring],
                             float_terms[8 * num_rings + ring], PX_GP1_Ro, PY_GP1_Ro, PZ_GP1_Ro)) continue;
                for (int leg = 0; leg < 4; leg++) {
                    int end_vertex = (leg + 1) & 3;
                    if (seg_near(rowsRvp_GP1_Ro[leg * num_rings + ring] - PX_GP1_Ro,
                                 rowsRvp_GP1_Ro[(4 + leg) * num_rings + ring] - PY_GP1_Ro,
                                 rowsRvp_GP1_Ro[(8 + leg) * num_rings + ring] - PZ_GP1_Ro,
                                 rowsRvp_GP1_Ro[end_vertex * num_rings + ring] - PX_GP1_Ro,
                                 rowsRvp_GP1_Ro[(4 + end_vertex) * num_rings + ring] - PY_GP1_Ro,
                                 rowsRvp_GP1_Ro[(8 + end_vertex) * num_rings + ring] - PZ_GP1_Ro, near_sq)) {
                        leg64(PX_GP1_CgP1, PY_GP1_CgP1, PZ_GP1_CgP1, rowsRvp_GP1_CgP1, c1s, c2s, valid, num_rings, leg, ring,
                              &vIndX_GP1__E, &vIndY_GP1__E, &vIndZ_GP1__E, &start_hits, &end_hits);
                    }
                }
            }
        }
        // Add the near legs' sum to pass_a's far legs' sum.
        partial[slice_point * 3] += vIndX_GP1__E;
        partial[slice_point * 3 + 1] += vIndY_GP1__E;
        partial[slice_point * 3 + 2] += vIndZ_GP1__E;
    }
    hits[slice_point * 2] = start_hits;
    hits[slice_point * 2 + 1] = end_hits;
}

// ---------------------------------------------------------------------------------------
// reduce_slices: each point's total over the slices.
//
// One thread per point adds its slices' partial sums and vertex hits in slice order (so
// the result doesn't depend on scheduling), into result (num_points, 5): the velocity's
// three components, then the start and end vertex hits (as doubles, which hold these
// counts exactly), so that one copy brings everything back.
//
// Difference from the CPU kernel (round off only): the CPU sums all of a point's ring
// vortices in one sequence, where here each slice is summed separately and the slices'
// sums are then added. The CPU's own result also depends on nothing but the inputs, as
// this one does.
// ---------------------------------------------------------------------------------------
extern "C" __global__ void reduce_slices(
    const double* __restrict__ partial, const int* __restrict__ hits, int num_points,
    int slices, double* __restrict__ result)
{
    int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= num_points) return;
    double vIndX_GP1__E = 0.0;
    double vIndY_GP1__E = 0.0;
    double vIndZ_GP1__E = 0.0;
    int start_hits = 0;
    int end_hits = 0;
    // Add this point's entries over the slices, in slice order.
    for (int slice = 0; slice < slices; slice++) {
        long long slice_point = (long long)slice * num_points + point;
        vIndX_GP1__E += partial[slice_point * 3];
        vIndY_GP1__E += partial[slice_point * 3 + 1];
        vIndZ_GP1__E += partial[slice_point * 3 + 2];
        start_hits += hits[slice_point * 2];
        end_hits += hits[slice_point * 2 + 1];
    }
    // One row of result per point: the velocity, then the start and end vertex hits.
    result[point * 5] = vIndX_GP1__E;
    result[point * 5 + 1] = vIndY_GP1__E;
    result[point * 5 + 2] = vIndZ_GP1__E;
    result[point * 5 + 3] = (double)start_hits;
    result[point * 5 + 4] = (double)end_hits;
}
