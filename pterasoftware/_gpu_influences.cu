// =======================================================================================
// The CUDA source of the GPU's Wing Wing influence kernel, in float64.
//
// pterasoftware/_gpu_kernels.py reads this file and compiles it at run time (its
// _influence_kernel function), like _gpu_kernels.cu, but with different compiler
// options: --fmad=false, and without --use_fast_math. The kernel exists to give the
// Wing Wing influence coefficients bit for bit as the CPU computes them, so every
// operation must round exactly as the CPU's does:
//
// - The CPU kernel (_aerodynamics_functions._expanded_velocities_from_line_vortices) is
//   compiled with fastmath off, so it rounds after every multiply and every add.
//   --fmad=false keeps this compiler from fusing a multiply and an add into one
//   rounding (it fuses them by default), so it rounds after every one too.
// - float64 square roots and divisions are correctly rounded both here (without fast
//   math) and on the CPU.
// - The operations are in the CPU's order (see the comments below).
//
// It doesn't use mixed precision, as _gpu_kernels.cu does: the influence coefficients
// form the linear system for the bound ring vortex strengths, which amplifies their
// errors by the matrix's condition number (about 450 on the FAAV), and float64 is fast
// enough here, since the matrix is small (num_points by num_columns, at most a few
// hundred by a few hundred).
//
// The condition number of a matrix A measures how much solving A x = b can amplify
// relative errors: a relative error e in A or b can give a relative error of up to
// about the condition number times e in x. It is the ratio of A's largest to its
// smallest singular value, so it is large when A is close to singular. With a
// condition number of about 450, float32's relative error of about 1e-7 to 1e-6 in the
// coefficients could become about 5e-5 to 5e-4 in the strengths, where float64's
// error of about 1e-16 stays far below anything that matters. The collapsed velocities
// in _gpu_kernels.cu are different: their errors are added into the results, not
// solved through, so they aren't amplified.
//
// ---------------------------------------------------------------------------------------
// What it replaces on the CPU
// ---------------------------------------------------------------------------------------
//
// It replaces these, and copies their arithmetic in the same order:
//
// 1. _aerodynamics_functions.expanded_velocities_from_ring_vortices, which launches
//    _expanded_velocities_from_line_vortices once per leg (right, front, left, back),
//    each adding its legs' velocities into one shared (N, M, 3) array. Here, the loop
//    over legs in wing_wing_influences does the same.
// 2. _aerodynamics_functions._expanded_velocities_from_line_vortices:
//    - its serial pre pass over the line vortices (the degenerate leg test, the core
//      radius, c1, and c2), which _gpu_kernels._pack_influence_inputs copies on the
//      CPU, writing c1s, c2s, and valid for this kernel;
//    - its per pair loop over points and line vortices (r0, r1, r2, r3, the lengths,
//      the denominator, the vertex hits, the numerator, c_4, and the addition), which
//      the body of the leg loop below copies line for line.
// 3. The np.einsum("...k,...k->...", ..., normals) dot product with the unit normals,
//    in UnsteadyRingVortexLatticeMethodSolver._full_wing_wing_influences (every column)
//    and _calculate_wing_wing_influences (only the changed columns). The dot product
//    at the end of wing_wing_influences copies it.
//
// _gpu_kernels.wing_wing_influence_columns is the Python function that calls this
// kernel, and the solver calls it in place of 1 and 3 in a run using the GPU kernels.
//
// ---------------------------------------------------------------------------------------
// What it computes
// ---------------------------------------------------------------------------------------
//
// The influence coefficient of ring vortex column at point point is the velocity the
// ring vortex induces at the point (the sum of its four legs' Biot-Savart velocities, with
// the leg's core), dotted with the point's unit normal. With every ring vortex's strength
// 1.0, as the solver sets them for this, the coefficients are the matrix of the linear
// system for the strengths. On the CPU it is
//
//     np.einsum("...k,...k->...", expanded_velocities_from_ring_vortices(...), normals)
//
// The columns can be any subset of the ring vortices (the solver recomputes only the
// changed columns within a time step's coupling trials): column c holds the ring
// vortex the caller put in column c of the inputs.
//
// ---------------------------------------------------------------------------------------
// The arrays (num_points points, num_columns ring vortices)
// ---------------------------------------------------------------------------------------
//
// Each is a 2D array stored flat, row after row, so element (row, column) of an array
// with num_columns columns is array[row * num_columns + column]. All are float64 and
// written by _gpu_kernels.py's _pack_influence_inputs:
//
// - rowsCpp_GP1_CgP1: (3, num_points). The collocation points: row 0 their x
//   components, row 1 y, row 2 z, in the first Airplane's geometry axes, relative to its
//   CG. In meters.
// - rowsUnitNormals_GP1: (3, num_points). Each point's Panel's unit normal, in the same
//   layout.
// - rowsRvp_GP1_CgP1: (12, num_columns). Each column's ring vortex's vertices: rows 0
//   to 3 are the x components of vertices 0 to 3 (back right, front right, front left,
//   back left), rows 4 to 7 their y components, and rows 8 to 11 their z components. Leg
//   k runs from vertex k to vertex (k + 1) % 4 (right, front, left, back), as on the
//   CPU.
// - c1s: (num_columns,). Each ring vortex's strength over 4 pi.
// - c2s: (4, num_columns). Each leg's length squared times its core radius squared.
// - valid: (4, num_columns). 1.0 for a leg that isn't degenerate and 0.0 for one that
//   is, as on the CPU.
//
// The outputs, in pinned host memory the kernel writes into directly:
//
// - influences: (num_points, num_columns) float64. The influence coefficients.
// - hit_codes: (num_points, num_columns) unsigned char. Each pair's vertex hits: the
//   number of its legs whose start vertex the point is exactly on, plus 8 times the
//   number whose end vertex it is exactly on (each at most 4).
// =======================================================================================

// ---------------------------------------------------------------------------------------
// wing_wing_influences: one influence coefficient per thread.
//
// Threads go over the columns (grid x, in blocks) and the points (grid y). Each thread
// adds its ring vortex's four legs' velocities at its point in leg order, as the CPU's
// four leg launches add into the same array (((0 + right) + front) + left) + back,
// skipping degenerate legs and points on a vertex), then takes the dot product with the
// point's normal in the order NumPy's einsum does for three terms, (vx nx + vz nz) +
// vy ny (see the comment at the dot product).
//
// It replaces, for one point and one ring vortex, the four launches of
// _expanded_velocities_from_line_vortices's per pair loop that
// expanded_velocities_from_ring_vortices makes, followed by the solver's einsum.
// ---------------------------------------------------------------------------------------
extern "C" __global__ void wing_wing_influences(
    const double* __restrict__ rowsCpp_GP1_CgP1, const double* __restrict__ rowsUnitNormals_GP1,
    const double* __restrict__ rowsRvp_GP1_CgP1, const double* __restrict__ c1s,
    const double* __restrict__ c2s, const double* __restrict__ valid, int num_points,
    int num_columns, double* __restrict__ influences,
    unsigned char* __restrict__ hit_codes)
{
    // This thread's column: its block's index along the grid's x times the threads per
    // block, plus its index within the block.
    int column = blockIdx.x * blockDim.x + threadIdx.x;

    // This thread's point: one row of blocks per point, along the grid's y.
    int point = blockIdx.y;

    // The last block along x can reach past the last column (the columns are rounded up
    // to whole blocks), so those threads have nothing to do.
    if (column >= num_columns) return;

    // The collocation point (rows 0, 1, and 2 of rowsCpp_GP1_CgP1). On the CPU this is
    // P_GP1_CgP1 = stackP_GP1_CgP1[point_id].
    double CppX_GP1_CgP1 = rowsCpp_GP1_CgP1[point];
    double CppY_GP1_CgP1 = rowsCpp_GP1_CgP1[num_points + point];
    double CppZ_GP1_CgP1 = rowsCpp_GP1_CgP1[2 * num_points + point];

    // The ring vortex's velocity at the point, summed over its legs, and the point's
    // vertex hits. The sums start at 0.0, as the CPU's shared array starts zeroed.
    double vIndX_GP1__E = 0.0;
    double vIndY_GP1__E = 0.0;
    double vIndZ_GP1__E = 0.0;

    // The CPU's point_singularity_counts[point_id, 1] and [point_id, 2], for this pair.
    int start_hits = 0;
    int end_hits = 0;

    // The legs in the order expanded_velocities_from_ring_vortices launches them:
    // right, front, left, back.
    for (int leg = 0; leg < 4; leg++) {
        // A degenerate leg adds nothing and counts no hits, as on the CPU (its
        // "if not vortex_valid[vortex_id]: continue"). Its degenerate count was already
        // added by _pack_influence_inputs, as the CPU's pre pass adds it.
        if (valid[leg * num_columns + column] == 0.0) continue;

        // The leg's end vertex: the next vertex around the ring vortex.
        int end_vertex = (leg + 1) % 4;

        // The leg's start vertex (vertex leg) and end vertex: the CPU's Slvp_GP1_CgP1 and
        // Elvp_GP1_CgP1. Rows leg, 4 + leg, and 8 + leg hold the start vertex's x, y,
        // and z.
        double SlvpX_GP1_CgP1 = rowsRvp_GP1_CgP1[leg * num_columns + column];
        double SlvpY_GP1_CgP1 = rowsRvp_GP1_CgP1[(4 + leg) * num_columns + column];
        double SlvpZ_GP1_CgP1 = rowsRvp_GP1_CgP1[(8 + leg) * num_columns + column];
        double ElvpX_GP1_CgP1 = rowsRvp_GP1_CgP1[end_vertex * num_columns + column];
        double ElvpY_GP1_CgP1 = rowsRvp_GP1_CgP1[(4 + end_vertex) * num_columns + column];
        double ElvpZ_GP1_CgP1 = rowsRvp_GP1_CgP1[(8 + end_vertex) * num_columns + column];

        // From here on, the CPU kernel's per pair loop, line for line: r0 from the start
        // vertex to the end vertex, r1 and r2 from the point to the vertices, r3 = r1 x
        // r0, the lengths r1 and r2, r3_sq, r1_times_r2, c_3, and c_4.

        // r0: from the leg's start vertex to its end vertex.
        double r0X_GP1 = ElvpX_GP1_CgP1 - SlvpX_GP1_CgP1;
        double r0Y_GP1 = ElvpY_GP1_CgP1 - SlvpY_GP1_CgP1;
        double r0Z_GP1 = ElvpZ_GP1_CgP1 - SlvpZ_GP1_CgP1;

        // r1: from the point to the leg's start vertex.
        double r1X_GP1 = SlvpX_GP1_CgP1 - CppX_GP1_CgP1;
        double r1Y_GP1 = SlvpY_GP1_CgP1 - CppY_GP1_CgP1;
        double r1Z_GP1 = SlvpZ_GP1_CgP1 - CppZ_GP1_CgP1;

        // r2: from the point to the leg's end vertex.
        double r2X_GP1 = ElvpX_GP1_CgP1 - CppX_GP1_CgP1;
        double r2Y_GP1 = ElvpY_GP1_CgP1 - CppY_GP1_CgP1;
        double r2Z_GP1 = ElvpZ_GP1_CgP1 - CppZ_GP1_CgP1;

        // r3 = r1 x r2, computed as r1 x r0, which is equal because r2 = r1 + r0, but
        // avoids cancellation when the point is far from the leg relative to its length.
        double r3X_GP1 = r1Y_GP1 * r0Z_GP1 - r1Z_GP1 * r0Y_GP1;
        double r3Y_GP1 = r1Z_GP1 * r0X_GP1 - r1X_GP1 * r0Z_GP1;
        double r3Z_GP1 = r1X_GP1 * r0Y_GP1 - r1Y_GP1 * r0X_GP1;

        // The lengths of r1 and r2. The CPU writes x**2.0, which Numba compiles to x * x,
        // so these products round the same.
        double r1 = sqrt(r1X_GP1 * r1X_GP1 + r1Y_GP1 * r1Y_GP1 + r1Z_GP1 * r1Z_GP1);
        double r2 = sqrt(r2X_GP1 * r2X_GP1 + r2Y_GP1 * r2Y_GP1 + r2Z_GP1 * r2Z_GP1);

        // r3's length squared, used in the denominator and the numerator.
        double r3_sq = r3X_GP1 * r3X_GP1 + r3Y_GP1 * r3Y_GP1 + r3Z_GP1 * r3Z_GP1;

        // r1 r2, used twice below.
        double r1_times_r2 = r1 * r2;

        // c_3 = r1 . r2, which is r1 r2 cos(theta), theta the angle between r1 and r2.
        double c_3 = r1X_GP1 * r2X_GP1 + r1Y_GP1 * r2Y_GP1 + r1Z_GP1 * r2Z_GP1;

        // The Biot-Savart denominator with the core term c2, which keeps it positive
        // except when the point is exactly on a vertex (r1 or r2 zero).
        double denominator = r1_times_r2 * (r3_sq + c2s[leg * num_columns + column]);

        // A zero denominator means the point is exactly on a vertex: count the hit (the
        // start vertex first, as on the CPU) and add nothing.
        if (denominator == 0.0) {
            if (r1 == 0.0) {
                // On the start vertex: the CPU's point_singularity_counts[point_id, 1].
                start_hits += 1;
            } else if (r2 == 0.0) {
                // On the end vertex: the CPU's point_singularity_counts[point_id, 2].
                end_hits += 1;
            }
            continue;
        }

        // r1 r2 - c_3 in the form that doesn't cancel for this angle, as on the CPU.
        double numerator;
        if (c_3 >= 0.0) {
            // theta <= 90 degrees, where r1 r2 and c_3 are close and their difference
            // would cancel: use the identity r1 r2 - c_3 = r3_sq / (r1 r2 + c_3).
            numerator = r3_sq / (r1_times_r2 + c_3);
        } else {
            // theta > 90 degrees, where c_3 is negative, so the difference is a sum of
            // two positive numbers and can't cancel.
            numerator = r1_times_r2 - c_3;
        }

        // c_4, the factor that multiplies r3 to give the leg's velocity: c1 (r1 + r2)
        // (r1 r2 - c_3) / [r1 r2 (r3_sq + c2)], multiplied and divided left to right as
        // on the CPU.
        double c_4 = c1s[column] * (r1 + r2) * numerator / denominator;

        // Add the leg's velocity, in leg order, as the CPU's leg launches add theirs into
        // gridVInd_GP1__E[point_id, vortex_id].
        vIndX_GP1__E += c_4 * r3X_GP1;
        vIndY_GP1__E += c_4 * r3Y_GP1;
        vIndZ_GP1__E += c_4 * r3Z_GP1;
    }

    // The dot product with the point's unit normal (rows 0, 1, and 2 of
    // rowsUnitNormals_GP1), in the order NumPy's einsum("...k,...k->...") adds three
    // terms on this machine, which pairs the first and third before adding the second:
    // (vx nx + vz nz) + vy ny. It was found by reproducing einsum bit for bit on every
    // entry of a FAAV run's influence matrices (experimental/m6/einsum_formula.py); the
    // order (vx nx + vy ny) + vz nz differed in 602 of 104,976 entries, by one unit in
    // the last place.
    double unitNormalX_GP1 = rowsUnitNormals_GP1[point];
    double unitNormalY_GP1 = rowsUnitNormals_GP1[num_points + point];
    double unitNormalZ_GP1 = rowsUnitNormals_GP1[2 * num_points + point];

    // This pair's index in the (num_points, num_columns) outputs, in 64 bits, since
    // point * num_columns could pass the largest 32 bit int in a large call.
    long long out = (long long)point * num_columns + column;

    // The influence coefficient: the solver's einsum entry [point, column].
    influences[out] = (vIndX_GP1__E * unitNormalX_GP1 + vIndZ_GP1__E * unitNormalZ_GP1) + vIndY_GP1__E * unitNormalY_GP1;

    // The vertex hits, packed into one byte (start hits in the low 3 bits, end hits
    // times 8 above them), which wing_wing_influence_columns adds to the counts.
    hit_codes[out] = (unsigned char)(start_hits + 8 * end_hits);
}
