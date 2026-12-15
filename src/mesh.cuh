// The prolate split's long-range half on the GPU: spread the charges onto an n^3 mesh with a prolate window, FFT, multiply by the
// influence function, inverse FFT, and interpolate each atom's force with the window's derivative.
//
// The window is phi(x) = prod_k psi_0^{c1}(2 x_k / (P h)), P points a dimension: atom at x touches the P mesh points
// m with |x - m h| < P h / 2, the first m = floor(x/h - P/2) + 1. psi is a polynomial in u (Horner, as Pg is).
// The influence function G(k) = k_coul 4 pi / k^2 chihat(k rc) h^6 / (What(k)^2 L^3) (k = 0: zero) folds the window's
// deconvolution and every normalisation in; cuFFT's transforms are unnormalised, so
//   E = 1/2 sum_k G |B_k|^2,   c = C2R(G B),   F_i = -q_i sum_m grad phi(x_i - m h) c_m.
#pragma once
#include <cuda_runtime.h>
#include <cufft.h>

namespace omm {

// the window's polynomial terms (degree 8 in u: the fp32 floor - 9.2e-6 against numpy on DHFR, 8.1e-6 at degree 11)
constexpr int NWIN = 9;

struct MeshConsts {
    int n[3], P;                  // mesh points along each axis; window points a dimension
    float h[3], inv_h[3], two_over_Ph[3];   // spacing along each axis; 2/(P h) - in mesh units (t: below), 1, 1 and 2/P
    float tm[6];   // a position's mesh coordinates t (the fractional ones times the point counts: t_x =
                   // x tm0 + y tm1 + z tm3, t_y = y tm2 + z tm4, t_z = z tm5) - a rectangular box's, x n / L
    float win[NWIN], dwin[NWIN];  // psi_0^{c1}(s) and dpsi/du as polynomials in u = s^2
    int pme;                      // OpenMM's PME: the order-5 B-spline window (bspline5) in place of the prolate one
};
__constant__ MeshConsts MC;

// the mesh's constants in double (the double-precision kernels: the window to degree 20)
constexpr int NWIND = 21;
struct MeshConstsD { int n[3], P; double tm[6]; double win[NWIND], dwin[NWIND]; int pme; };
__constant__ MeshConstsD MCD;
// OpenMM's PME window: the order-5 cardinal B-spline, its weights and their derivatives at fractional offset u (OpenMM's
// own recursion - Essmann et al. 1995, as its CUDA kernels compute it). OpenMM weights point floor(t) + a by w[a]; here
// point floor(t) - 2 + a - the mesh relabelled two points down, the same sum on a periodic mesh - so the window's
// footprint falls where the prolate one's does (the spread's tiles, sized for it)
template <class R>
__device__ __forceinline__ void bspline5(R u, R* w, R* dw) {
    R d[5]; d[4] = 0; d[1] = u; d[0] = 1 - u;
#pragma unroll
    for (int j = 3; j < 5; j++) {
        const R div = R(1) / (j - 1);
        d[j - 1] = div * u * d[j - 2];
#pragma unroll
        for (int k = 1; k < j - 1; k++) d[j - k - 1] = div * ((u + k) * d[j - k - 2] + (j - k - u) * d[j - k - 1]);
        d[0] = div * (1 - u) * d[0];
    }
    dw[0] = -d[0];
#pragma unroll
    for (int k = 1; k < 5; k++) dw[k] = d[k - 1] - d[k];
    const R div = R(1) / 4;
    d[4] = div * u * d[3];
#pragma unroll
    for (int k = 1; k < 4; k++) d[4 - k] = div * ((u + k) * d[3 - k] + (5 - k - u) * d[4 - k]);
    d[0] = div * (1 - u) * d[0];
#pragma unroll
    for (int k = 0; k < 5; k++) w[k] = d[k];
}
__device__ __forceinline__ void meshTD(double x, double y, double z, double& tx, double& ty, double& tz) {
    tx = x * MCD.tm[0] + y * MCD.tm[1] + z * MCD.tm[3]; ty = y * MCD.tm[2] + z * MCD.tm[4]; tz = z * MCD.tm[5];
}
template <int P>
__device__ __forceinline__ void windowAxisD(double t, int& m0, double* w, double* dw) {
    if constexpr (P == 5) {
        if (MCD.pme) { const double f = floor(t); m0 = (int)f - 2; bspline5<double>(t - f, w, dw); return; }
    }
    m0 = (int)floor(t - 0.5 * P) + 1;
#pragma unroll
    for (int a = 0; a < P; a++) {
        const double s = (t - (double)(m0 + a)) * (2.0 / P), u = s * s;
        const bool in = u < 1.0;
        w[a] = in ? hornerT<NWIND>(MCD.win, u) : 0.0;
        dw[a] = in ? 2.0 * s * hornerT<NWIND - 1>(MCD.dwin, u) * (2.0 / P) : 0.0;
    }
}
__device__ __forceinline__ int wrapIndexD(int m, int k) { int n = MCD.n[k]; m %= n; return m < 0 ? m + n : m; }
// the double mesh: each atom's P^3 weights added straight into it (global atomics: no tile - a 64-bit one at the finer
// meshes double precision asks for is past shared memory for a large box)
template <int P>
__global__ void spreadD(int nslots, const double4* spos, const int* slotAtom, double* grid, const float* wt) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots || slotAtom[s] < 0) return;
    const double4 p = spos[s]; const double w = wt ? (double)wt[s] : p.w; if (w == 0.0) return;
    double tx, ty, tz; meshTD(p.x, p.y, p.z, tx, ty, tz);
    int mx, my, mz; double wx[P], wy[P], wz[P], d[P];
    windowAxisD<P>(tx, mx, wx, d); windowAxisD<P>(ty, my, wy, d); windowAxisD<P>(tz, mz, wz, d);
    const int ny = MCD.n[1], nz = MCD.n[2];
    for (int a = 0; a < P; a++) {
        const int ix = wrapIndexD(mx + a, 0);
        for (int b = 0; b < P; b++) {
            double* row = grid + ((size_t)ix * ny + wrapIndexD(my + b, 1)) * nz;
            const double v = w * wx[a] * wy[b];
#pragma unroll
            for (int c = 0; c < P; c++) atomicAdd(row + wrapIndexD(mz + c, 2), v * wz[c]);
        }
    }
}
template <int P>
__global__ void interpolateD(
    int nslots, const double4* spos, const int* slotAtom, const double* cgrid, double4* force, const float* wt) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots || slotAtom[s] < 0) return;
    const double4 p = spos[s]; const double q = wt ? (double)wt[s] : p.w; if (q == 0.0) return;
    double tx, ty, tz; meshTD(p.x, p.y, p.z, tx, ty, tz);
    int mx, my, mz; double wx[P], wy[P], wz[P], dx[P], dy[P], dz[P];
    windowAxisD<P>(tx, mx, wx, dx); windowAxisD<P>(ty, my, wy, dy); windowAxisD<P>(tz, mz, wz, dz);
    const int ny = MCD.n[1], nz = MCD.n[2];
    double fx = 0, fy = 0, fz = 0;
    for (int a = 0; a < P; a++) {
        const int ix = wrapIndexD(mx + a, 0);
        for (int b = 0; b < P; b++) {
            const double* row = cgrid + ((size_t)ix * ny + wrapIndexD(my + b, 1)) * nz;
            double sx = 0, sz = 0;
#pragma unroll
            for (int c = 0; c < P; c++) {
                const double v = __ldg(row + wrapIndexD(mz + c, 2));
                sx += wz[c] * v;
                sz += dz[c] * v;
            }
            fx += dx[a] * wy[b] * sx; fy += wx[a] * dy[b] * sx; fz += wx[a] * wy[b] * sz;
        }
    }
    const double gx = fx * MCD.tm[0], gy = fx * MCD.tm[1] + fy * MCD.tm[2],
                 gz = fx * MCD.tm[3] + fy * MCD.tm[4] + fz * MCD.tm[5];
    atomicAdd(&force[s].x, -q * gx); atomicAdd(&force[s].y, -q * gy); atomicAdd(&force[s].z, -q * gz);
}
template <bool ENERGY>
__global__ void applyInfluenceD(int total, const double* G, cufftDoubleComplex* B, double* energy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (i < total) {
        const double g = G[i]; cufftDoubleComplex b = B[i];
        if (ENERGY) {
            const int nh = MCD.n[2] / 2 + 1, kz = i % nh;
            const double mult = (kz == 0 || (MCD.n[2] % 2 == 0 && kz == MCD.n[2] / 2)) ? 1.0 : 2.0;
            e = 0.5 * mult * g * (b.x * b.x + b.y * b.y);
        }
        b.x *= g; b.y *= g; B[i] = b;
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, e);
    }
}

// a position's mesh coordinates (the window works along the box's own axes: a triclinic box's mesh is the fractional
// one)
__device__ __forceinline__ float3 meshT(const float4& p) {
    return make_float3(
        p.x * MC.tm[0] + p.y * MC.tm[1] + p.z * MC.tm[3], p.y * MC.tm[2] + p.z * MC.tm[4], p.z * MC.tm[5]);
}
// a window's first mesh point at mesh coordinate t (the prolate window's, or PME's B-spline's: bspline5)
template <int P>
__device__ __forceinline__ int windowStart(float t) {
    if constexpr (P == 5) { if (MC.pme) return (int)floorf(t) - 2; }
    return (int)floorf(t - 0.5f * P) + 1;
}
// window weights and their derivatives along axis k for coordinate x (wrapped into [0, L_k)): first mesh index m0
template <int P>
__device__ __forceinline__ void windowAxis(float x, int k, int& m0, float* w, float* dw) {
    float xs = x * MC.inv_h[k];
    if constexpr (P == 5) {
        if (MC.pme) {
            const float f = floorf(xs); m0 = (int)f - 2; bspline5<float>(xs - f, w, dw);
#pragma unroll
            for (int a = 0; a < P; a++) dw[a] *= MC.inv_h[k];
            return;
        }
    }
    m0 = windowStart<P>(xs);
#pragma unroll
    for (int a = 0; a < P; a++) {
        float s = (xs - (float)(m0 + a)) * MC.h[k] * MC.two_over_Ph[k];        // in (-1, 1)
        float u = s * s;
        float p = horner<NWIN>(MC.win, u), dp = horner<NWIN - 1>(MC.dwin, u);
        bool in = u < 1.f;
        w[a] = in ? p : 0.f;
        dw[a] = in ? 2.f * s * dp * MC.two_over_Ph[k] : 0.f;                  // d psi(s(x))/dx
    }
}
// m within a mesh's width of the box (a window start, a drifted atom's): two compares, no division
__device__ __forceinline__ int wrapIndex(int m, int k) {
    int n = MC.n[k];
    m += m < 0 ? n : 0;
    m -= m >= n ? n : 0;
    return m;
}

// Spreading through a shared-memory tile: a block a CG x CG group of columns over the mesh's whole height. Each atom's
// window is computed once (an earlier design - a block a column and z slab, a dense product in shared memory - computed
// every atom's z window once a slab, and its slabs met in ~20 global atomic adds a mesh point: 51 us on ApoA1, this
// 1-column tile ~12 us less of the step); its P^3 products are added into the tile in shared memory, a thread a (atom,
// x-y line); the tile is added into the mesh once, z contiguous (coalesced). Atoms are staged SPCH at a time. Groups of
// 2 x 2 columns (fewer, bigger tiles) were 2 us slower a step, 3 x 3 slower still. (128: 9.2 KB of staging, and three
// blocks an SM on STMV - four at 96, the spread 324 -> 288 us;
constexpr int SPCH = 96;
// 64-80 slower, 104-112 the same)
// the tile in fixed point, 2^-22 (a cell holds up to +-512 e): shared-memory float atomics are a compare-and-swap loop
// on sm_80
constexpr float TILE_FIX = 4194304.f;
// ONE (a small mesh - fewer tiles than two an SM, where shared memory does not bound the blocks an SM): the first SPCH1
// atoms' windows found in the pass that finds the tile's corner, and staged there (window starts absolute: the corner
// is not known yet), so a column of up to SPCH1 atoms is read and its windows computed once, and spread in one round -
// not read twice and staged SPCH at a time
constexpr int SPCH1 = 256;
// the z-slabs' marks (S > 1): each slot's bit for every slab its atom's z window meets (windowAxis's own start, so
// exact; an empty slot 0), each step before the tiles - a slab's block reads only its marked slots, not its whole
// column (each slab reading and staging every atom of its column cost ~37 us a slab on Cellulose and STMV)
template <int P>
__global__ void slabMarks(int nslots, const float4* spos, const int* slotAtom, int H, unsigned char* mark) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    unsigned char b = 0;
    if (slotAtom[s] >= 0) {
        const float xs = meshT(spos[s]).z * MC.inv_h[2];
        int z = wrapIndex(windowStart<P>(xs), 2), z1 = z + P - 1; if (z1 >= MC.n[2]) z1 -= MC.n[2];
        b = (unsigned char)((1u << (z / H)) | (1u << (z1 / H)));   // (H >= 2P: a window meets at most two slabs)
    }
    mark[s] = b;
}
// a slab's marked slots listed in shared memory (past it: its column filtered slot by slot)
constexpr int SLAB_LIST = 1024;
template <int P, bool ONE = false>
__global__ void __launch_bounds__(256)
    spreadTile(int ncx, int ncy, int cg, int TW, const int* colPadStart, const int* colPadEnd, const float4* spos,
        const int* slotAtom, float* grid, int* overflow, const float* wt, int S, int H, const unsigned char* mark) {
    // (S, H: the column's height in S slabs of H points, a block a slab - a big box's tiles a slab high, not the mesh's
    // whole height: more blocks an SM. Each atom adds only its points inside the block's slab, so no point is added
    // twice. S = 1: the whole height, as before)
    // (wt: each slot's weight in place of its charge - LJPME's dispersion mesh spreads c = 2 sqrt(eps) sigma^3)
    // TW x TW x zs, [x][y][z]: rows zs = Hs | 1 long (odd: an even
    extern __shared__ float tile[];
                                                          // row put an atom's 25 lines in 2 banks at n = 80, 4 at 40)
    constexpr int CH = ONE ? SPCH1 : SPCH;
    __shared__ float sw[CH][3 * P]; __shared__ int sm[CH][3];
    __shared__ int lo[2], hi[2], cnt, nl;
    const int n = MC.n[2], ngy = (ncy + cg - 1) / cg, gi = blockIdx.x / S, gx = gi / ngy, gy = gi % ngy;
    const int slab = blockIdx.x - gi * S, z0 = slab * H, Hs = min(H, n - z0);   // (the slab: z0 .. z0 + Hs - 1)
    if (Hs <= 0) return;
    int* lst = reinterpret_cast<int*>(tile) + TW * TW * (H | 1);   // (S > 1: the slab's marked slots, after the tile)
    const int cx1 = min(ncx, gx * cg + cg), cy1 = min(ncy, gy * cg + cg);
    // the group's slots, column by column (at most 4 x 4 columns)
    int cs[16], ce[16], nc = 0, total = 0;
    for (int cx = gx * cg; cx < cx1; cx++)
        for (int cy = gy * cg; cy < cy1; cy++) {
            const int c = cx * ncy + cy;
            cs[nc] = colPadStart[c];
            ce[nc] = colPadEnd[c];
            total += ce[nc] - cs[nc];
            nc++;
        }
    auto slotAt = [&](int f) {
        for (int k = 0; k < nc; k++) {
            const int m = ce[k] - cs[k];
            if (f < m) return cs[k] + f;
            f -= m;
        }
        return -1;
    };
    if (threadIdx.x == 0) { lo[0] = lo[1] = 0x7fffffff; hi[0] = hi[1] = -0x7fffffff; cnt = 0; nl = 0; }
    __syncthreads();
    // (an atom's window, staged at k: weights in x (with its weight, in fixed point), y and z; its starts - x and y
    // relative to the tile's corner ox, oy, or absolute (ONE's first round: ox = oy = 0, the corner taken off in the
    // loops))
    auto stage = [&](int k, float w, int mx, int my, int mz, const float* wx, const float* wy, const float* wz, int ox,
                     int oy) {
#pragma unroll
        for (int a = 0; a < P; a++) {
            sw[k][a] = w * wx[a] * TILE_FIX;
            sw[k][P + a] = wy[a];
            sw[k][2 * P + a] = wz[a];
        }
        // (z drifts past L_z between re-sorts: a start past n would write the next rows)
        sm[k][0] = mx - ox;
        sm[k][1] = my - oy;
        sm[k][2] = wrapIndex(mz, 2);
    };
    // the tile's corner and extent from the atoms' window starts (they drift from their columns between re-sorts)
    int l0 = 0x7fffffff, l1 = 0x7fffffff, h0 = -0x7fffffff, h1 = -0x7fffffff;
    for (int f = threadIdx.x; f < total; f += blockDim.x) {
        const int s = slotAt(f); if (S > 1 && !((mark[s] >> slab) & 1)) continue; if (slotAtom[s] < 0) continue;
        const float4 p = spos[s]; const float w = wt ? wt[s] : p.w; if (w == 0.f) continue;
        if (S > 1) { const int k = atomicAdd(&nl, 1); if (k < SLAB_LIST) lst[k] = s; }
        const float3 t = meshT(p);
        int mx, my;
        if (ONE && f < CH) {
            int mz; float wx[P], wy[P], wz[P], d[P];
            windowAxis<P>(t.x, 0, mx, wx, d); windowAxis<P>(t.y, 1, my, wy, d); windowAxis<P>(t.z, 2, mz, wz, d);
            stage(atomicAdd(&cnt, 1), w, mx, my, mz, wx, wy, wz, 0, 0);
        } else { mx = windowStart<P>(t.x); my = windowStart<P>(t.y); }
        l0 = min(l0, mx); h0 = max(h0, mx); l1 = min(l1, my); h1 = max(h1, my);
    }
    for (int o = 16; o; o >>= 1) {
        l0 = min(l0, __shfl_xor_sync(0xffffffffu, l0, o)); h0 = max(h0, __shfl_xor_sync(0xffffffffu, h0, o));
        l1 = min(l1, __shfl_xor_sync(0xffffffffu, l1, o)); h1 = max(h1, __shfl_xor_sync(0xffffffffu, h1, o));
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMin(&lo[0], l0);
        atomicMax(&hi[0], h0);
        atomicMin(&lo[1], l1);
        atomicMax(&hi[1], h1);
    }
    __syncthreads();
    if (hi[0] < lo[0]) return;                            // no charged atom
    const int zs = Hs | 1, bx = lo[0], by = lo[1], Wx = hi[0] - bx + P, Wy = hi[1] - by + P, cells = Wx * Wy * zs;
    // past the tile's room (its atoms drifted wider than the tile since the re-sort): the same staged lines, added
    // straight into the mesh (global float atomics), and the host told: it re-sorts. (A kernel of its own after the
    // tiles, spreadSpill, cost every step 2-3.5 us on the mesh's path, launched for the rare tile; a thread an atom
    // here cost the common case a fifth of its occupancy in registers, and passes over the tile spilled 2% of an
    // ApoA1 step - these lines are the tile's own loop, its pointer a mesh row)
    const bool direct = Wx > TW || Wy > TW;
    if (direct) { if (threadIdx.x == 0) atomicMax(overflow, 300000 + max(Wx, Wy)); }
    else for (int i = threadIdx.x; i < cells; i += blockDim.x) reinterpret_cast<int*>(tile)[i] = 0;
    const int per = blockDim.x / (P * P), lk = threadIdx.x / (P * P), lline = threadIdx.x - lk * (P * P),
              la = lline / P, lb = lline - la * P;
    // (the staging's slots: the slab's list, or the column's, filtered by their marks)
    const bool listed = S > 1 && nl <= SLAB_LIST;
    const int nf = listed ? nl : total;
    for (int base = 0; base < nf; base += CH) {
        const bool staged = ONE && base == 0;   // (staged with the corner's pass)
        const int ox = staged ? bx : 0, oy = staged ? by : 0;   // (what the loops take off a staged start)
        if (!staged && threadIdx.x == 0) cnt = 0;
        __syncthreads();
        if (!staged)
            for (int f = base + threadIdx.x; f < min(nf, base + CH); f += blockDim.x) {
                const int s = listed ? lst[f] : slotAt(f);
                if (!listed && S > 1 && !((mark[s] >> slab) & 1)) continue;
                if (slotAtom[s] < 0) continue;
                const float4 p = spos[s]; const float w = wt ? wt[s] : p.w; if (w == 0.f) continue;
                const float3 t = meshT(p);
                int mx, my, mz; float wx[P], wy[P], wz[P], d[P];
                windowAxis<P>(t.x, 0, mx, wx, d); windowAxis<P>(t.y, 1, my, wy, d); windowAxis<P>(t.z, 2, mz, wz, d);
                if (S > 1) {   // (an atom whose z window misses the slab: not staged)
                    int dz = wrapIndex(mz, 2) - z0; if (dz < 0) dz += n;
                    if (dz >= Hs && dz <= n - P) continue;
                }
                stage(atomicAdd(&cnt, 1), w, mx, my, mz, wx, wy, wz, bx, by);
            }
        __syncthreads();
        // a thread a fixed line (a, b) of the window, over every per-th staged atom: no division an item, and an atom
        // whose z points do not cross the mesh's top (all but P - 1 of every n) adds them with no wrap test (the loop
        // was 70 instructions an item, 14 a mesh point: the spread was issue-bound)
        if (direct) {
            if (lk < per)
                for (int k = lk; k < cnt; k += per) {
                    const float v = sw[k][la] * sw[k][P + lb] * (1.f / TILE_FIX);
                    float* row = grid +
                        ((size_t)wrapIndex(bx - ox + sm[k][0] + la, 0) * MC.n[1] +
                            wrapIndex(by - oy + sm[k][1] + lb, 1)) *
                            n;
                    int z = sm[k][2];
#pragma unroll
                    for (int c = 0; c < P; c++) {
                        if (S == 1 || (unsigned)(z - z0) < (unsigned)Hs) atomicAdd(row + z, v * sw[k][2 * P + c]);
                        z = z + 1 == n ? 0 : z + 1;
                    }
                }
        } else if (lk < per)
            for (int k = lk; k < cnt; k += per) {
                const float v = sw[k][la] * sw[k][P + lb];
                int* row = reinterpret_cast<int*>(tile) + ((sm[k][0] - ox + la) * Wy + sm[k][1] - oy + lb) * zs;
                int z = sm[k][2];
                if (S > 1) {   // (the slab's points only, at their rows in the tile)
#pragma unroll
                    for (int c = 0; c < P; c++) {
                        const int r = z - z0;
                        if ((unsigned)r < (unsigned)Hs) atomicAdd(row + r, __float2int_rn(v * sw[k][2 * P + c]));
                        z = z + 1 == n ? 0 : z + 1;
                    }
                } else if (z <= n - P) {
#pragma unroll
                    for (int c = 0; c < P; c++) atomicAdd(row + z + c, __float2int_rn(v * sw[k][2 * P + c]));
                } else {
#pragma unroll
                    for (int c = 0; c < P; c++) {
                        atomicAdd(row + z, __float2int_rn(v * sw[k][2 * P + c]));
                        z = z + 1 == n ? 0 : z + 1;
                    }
                }
            }
        __syncthreads();
    }
    if (direct) return;
    // a warp a line (z along the lanes): the line's mesh row found once, not divided out of every cell's index
    for (int line = threadIdx.x >> 5; line < Wx * Wy; line += blockDim.x >> 5) {
        const int lx = line / Wy, ly = line - lx * Wy;
        float* out = grid + ((size_t)wrapIndex(bx + lx, 0) * MC.n[1] + wrapIndex(by + ly, 1)) * n + z0;
        const int* in = reinterpret_cast<const int*>(tile) + line * zs;
        for (int lz = threadIdx.x & 31; lz < Hs; lz += 32) {
            const int vi = in[lz];
            if (vi != 0) atomicAdd(out + lz, vi * (1.f / TILE_FIX));
        }
    }
}

// every slot's atom spread straight into the mesh, a thread an atom (global atomics): the spread without tiles, for a
// mesh whose tile would not fit in shared memory (a box tall in mesh points: spreadTile's tile is the column's whole
// height) or a box reshaped past the tile set up for it - slower than the tiles, the same sum
template <int P>
__global__ void spreadDirect(int nslots, const float4* spos, const int* slotAtom, float* grid, const float* wt) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots || slotAtom[s] < 0) return;
    const float4 p = spos[s]; const float w = wt ? wt[s] : p.w; if (w == 0.f) return;
    const float3 t = meshT(p);
    int mx, my, mz; float wx[P], wy[P], wz[P], d[P];
    windowAxis<P>(t.x, 0, mx, wx, d); windowAxis<P>(t.y, 1, my, wy, d); windowAxis<P>(t.z, 2, mz, wz, d);
    for (int a = 0; a < P; a++) for (int b = 0; b < P; b++) {
        float* row = grid + ((size_t)wrapIndex(mx + a, 0) * MC.n[1] + wrapIndex(my + b, 1)) * MC.n[2];
        const float v = w * wx[a] * wy[b];
#pragma unroll
        for (int c = 0; c < P; c++) atomicAdd(row + wrapIndex(mz + c, 2), v * wz[c]);
    }
}

// the half spectrum (n x n x (n/2+1)): multiply by G; with energy, also sum 1/2 G |B|^2 (interior kz counted twice)
template <bool ENERGY>
__global__ void applyInfluence(int total, const float* G, cufftComplex* B, double* energy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float e = 0;
    if (i < total) {
        float g = G[i]; cufftComplex b = B[i];
        if (ENERGY) {
            int nh = MC.n[2] / 2 + 1, kz = i % nh;
            float mult = (kz == 0 || (MC.n[2] % 2 == 0 && kz == MC.n[2] / 2)) ? 1.f : 2.f;
            e = 0.5f * mult * g * (b.x * b.x + b.y * b.y);
        }
        b.x *= g; b.y *= g; B[i] = b;
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, (double)e);
    }
}

// a thread an atom: F = -q sum grad(phi) c, added into force (sorted slots)
template <int P>
__global__ void interpolateForces(
    int nslots, const float4* spos, const int* slotAtom, const float* cgrid, float4* force, const float* wt = nullptr) {
    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    if (slotAtom[s] < 0) return;
    float4 p = spos[s]; if (wt) p.w = wt[s]; if (p.w == 0.f) return;
    const float3 t = meshT(p);
    int mx, my, mz; float wx[P], wy[P], wz[P], dx[P], dy[P], dz[P];
    windowAxis<P>(t.x, 0, mx, wx, dx); windowAxis<P>(t.y, 1, my, wy, dy); windowAxis<P>(t.z, 2, mz, wz, dz);
    const int ny = MC.n[1], nz = MC.n[2];
    float fx = 0, fy = 0, fz = 0;
#pragma unroll
    for (int a = 0; a < P; a++) {
        int ix = wrapIndex(mx + a, 0);
#pragma unroll
        for (int b = 0; b < P; b++) {
            int iy = wrapIndex(my + b, 1);
            const float* row = cgrid + ((size_t)ix * ny + iy) * nz;
            float sx = 0, sz = 0;
#pragma unroll
            for (int c = 0; c < P; c++) {
                float v = __ldg(row + wrapIndex(mz + c, 2));
                sx += wz[c] * v;
                sz += dz[c] * v;
            }
            fx += dx[a] * wy[b] * sx; fy += wx[a] * dy[b] * sx; fz += wx[a] * wy[b] * sz;
        }
    }
    // (the gradient along the mesh's axes, into the box's: F = -q J^T g, J = dt/dr)
    const float q = p.w, gx = fx * MC.tm[0], gy = fx * MC.tm[1] + fy * MC.tm[2],
                gz = fx * MC.tm[3] + fy * MC.tm[4] + fz * MC.tm[5];
    atomicAdd(&force[s].x, -q * gx); atomicAdd(&force[s].y, -q * gy); atomicAdd(&force[s].z, -q * gz);
}

}  // namespace omm
