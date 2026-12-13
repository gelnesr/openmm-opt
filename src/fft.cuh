// The mesh's transform for small meshes: forward, the influence function (and its energy), inverse - in three kernels
// where cuFFT took six (DHFR's 30^3: 4 composite_2way passes, r2c and c2r, ~27 us a step of mostly launch and latency
// on the mesh's stream, which with the split cutoff sets the step). Each axis is a direct sum in shared memory: for a
// mesh of at most FFT_MAX points an axis the sums are cheap next to a launch.
//   fftSlabFwd   a block (x slab, kz part): real -> complex along z (half spectrum, nz/2 + 1), then complex along y
//   fftLineX     a block FFT_LINES (ky, kz) lines: along x forward, times G (with the energy), along x inverse - in place
//   fftSlabInv   a block (x slab, y part): inverse along y, then complex -> real along z
// The layouts are cuFFT's: the grid [nx][ny][nz] real, the spectrum [nx][ny][nz/2 + 1] complex, both transforms
// unnormalised (G carries the 1/N), so applyInfluence's G and energy are unchanged.
#pragma once

namespace omm {

constexpr int FFT_MAX = 64;   // (points an axis: past it cuFFT - the direct sums grow as n^2 a line)
constexpr int FFT_PARTS = 4;  // (blocks a slab, the launch's gridDim.y: few big blocks sat on few SMs, sharing them with the pair kernel's
                              //  warps - 30 slab blocks and 15 line blocks ran 15-18 us each; 4x the blocks, a quarter the work)
constexpr int FFT_SLAB = 128; // (threads a slab block; all three kernels held to 64 registers, a block in 8192: the room a pair block leaves)
constexpr int FFT_LINES = 4, FFT_LINE_ROWS = 32;   // (fftLineX: lines a block, threads a line)

// sum_{j < m} a(j) w^{+-k j} (w[] the n roots; CONJ: e^{-}), four terms a pass into four sums: the loads of a pass
// issued together, not each waited for before its multiply-add (one at a time, under the pair kernel's warps, a term
// was ~75 cycles: the first version's kernels 13-20 us each)
template <bool CONJ, class F>
__device__ __forceinline__ float2 dsum(int m, int n, int k, const float2* __restrict__ w, F at) {
    float r[4] = {0.f, 0.f, 0.f, 0.f}, q[4] = {0.f, 0.f, 0.f, 0.f};
    int j = 0, i0 = 0;
    for (; j + 4 <= m; j += 4) {
        int i1 = i0 + k; if (i1 >= n) i1 -= n;
        int i2 = i1 + k; if (i2 >= n) i2 -= n;
        int i3 = i2 + k; if (i3 >= n) i3 -= n;
        const float2 a[4] = {at(j), at(j + 1), at(j + 2), at(j + 3)}, ww[4] = {w[i0], w[i1], w[i2], w[i3]};
#pragma unroll
        for (int u = 0; u < 4; u++) {
            if (CONJ) { r[u] += a[u].x * ww[u].x + a[u].y * ww[u].y; q[u] += a[u].y * ww[u].x - a[u].x * ww[u].y; }
            else      { r[u] += a[u].x * ww[u].x - a[u].y * ww[u].y; q[u] += a[u].x * ww[u].y + a[u].y * ww[u].x; }
        }
        i0 = i3 + k; if (i0 >= n) i0 -= n;
    }
    for (; j < m; j++) {
        const float2 a = at(j), ww = w[i0];
        if (CONJ) { r[0] += a.x * ww.x + a.y * ww.y; q[0] += a.y * ww.x - a.x * ww.y; }
        else      { r[0] += a.x * ww.x - a.y * ww.y; q[0] += a.x * ww.y + a.y * ww.x; }
        i0 += k; if (i0 >= n) i0 -= n;
    }
    return make_float2((r[0] + r[1]) + (r[2] + r[3]), (q[0] + q[1]) + (q[2] + q[3]));
}

// tw: the three axes' roots, x then y then z: tw[k] = (cos, sin)(2 pi k / n)
// a block (x slab, a gridDim.y-th of kz): the slab's z sums for its kz only, then its kz's y sums
__global__ void __launch_bounds__(FFT_SLAB, 8) fftSlabFwd(int nx, int ny, int nz, const float* __restrict__ grid, float2* __restrict__ spec, const float2* __restrict__ tw) {
    extern __shared__ float fsm[];
    const int nh = nz / 2 + 1, x = blockIdx.x, t = threadIdx.x, kw = (nh + gridDim.y - 1) / gridDim.y, k0 = blockIdx.y * kw;
    const int kn = min(kw, nh - k0);
    if (kn <= 0) return;
    float* r = fsm;                                                   // the slab, [y][z]
    float2* c = reinterpret_cast<float2*>(fsm + ((ny * nz + 1) & ~1)); // along z done, [y][kz - k0]
    float2* twy = c + ny * kw; float2* twz = twy + ny;
    for (int i = t; i < ny * nz; i += blockDim.x) r[i] = grid[(size_t)x * ny * nz + i];
    for (int i = t; i < ny; i += blockDim.x) twy[i] = tw[nx + i];
    for (int i = t; i < nz; i += blockDim.x) twz[i] = tw[nx + ny + i];
    __syncthreads();
    for (int it = t; it < ny * kn; it += blockDim.x) {               // along z: X[k] = sum_z r[z] e^{-2 pi i k z / nz}
        const int y = it / kn, kk = it - y * kn; const float* row = r + y * nz;
        c[y * kw + kk] = dsum<true>(nz, nz, k0 + kk, twz, [&](int z) { return make_float2(row[z], 0.f); });
    }
    __syncthreads();
    for (int it = t; it < ny * kn; it += blockDim.x) {               // along y: Y[ky] = sum_y X[y] e^{-2 pi i ky y / ny}
        const int ky = it / kn, kk = it - ky * kn;
        spec[((size_t)x * ny + ky) * nh + k0 + kk] = dsum<true>(ny, ny, ky, twy, [&](int y) { return c[y * kw + kk]; });
    }
}

// a block FFT_LINES consecutive (ky, kz) lines, its threads FFT_LINES lanes by FFT_LINE_ROWS rows along x
template <bool ENERGY>
__global__ void __launch_bounds__(FFT_LINES * FFT_LINE_ROWS, 8) fftLineX(int nx, int ny, int nz, float2* __restrict__ spec, const float* __restrict__ G, const float2* __restrict__ tw, double* energy) {
    extern __shared__ float fsm[];
    constexpr int LN = FFT_LINES, RW = FFT_LINE_ROWS;
    float2* s = reinterpret_cast<float2*>(fsm); float2* s2 = s + nx * LN; float2* twx = s2 + nx * LN;
    const int nh = nz / 2 + 1, L = ny * nh, lane = threadIdx.x % LN, row = threadIdx.x / LN, i = blockIdx.x * LN + lane;
    const bool valid = i < L;
    for (int k = threadIdx.x; k < nx; k += blockDim.x) twx[k] = tw[k];
    for (int x = row; x < nx; x += RW) s[x * LN + lane] = valid ? spec[(size_t)x * L + i] : make_float2(0.f, 0.f);
    __syncthreads();
    float e = 0.f;
    const float mult = (i % nh == 0 || (nz % 2 == 0 && i % nh == nz / 2)) ? 1.f : 2.f;   // (the half spectrum: interior kz twice)
    for (int kx = row; kx < nx; kx += RW) {
        const float2 v = dsum<true>(nx, nx, kx, twx, [&](int x) { return s[x * LN + lane]; }); float re = v.x, im = v.y;
        if (valid) {
            const float g = G[(size_t)kx * L + i];
            if (ENERGY) e += 0.5f * mult * g * (re * re + im * im);
            re *= g; im *= g;
        }
        s2[kx * LN + lane] = make_float2(re, im);
    }
    __syncthreads();
    for (int x = row; x < nx; x += RW) {                            // inverse: y[x] = sum_kx B[kx] e^{+2 pi i kx x / nx}
        const float2 v = dsum<false>(nx, nx, x, twx, [&](int kx) { return s2[kx * LN + lane]; });
        if (valid) spec[(size_t)x * L + i] = v;
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0 && e != 0.f) atomicAdd(energy, (double)e);
    }
}

// a block (x slab, a gridDim.y-th of y): the inverse y sums for its y only (from the whole slab's spectrum), then its rows
// complex -> real along z
__global__ void __launch_bounds__(FFT_SLAB, 8) fftSlabInv(int nx, int ny, int nz, const float2* __restrict__ spec, float* __restrict__ grid, const float2* __restrict__ tw) {
    extern __shared__ float fsm[];
    const int nh = nz / 2 + 1, x = blockIdx.x, t = threadIdx.x, yw = (ny + gridDim.y - 1) / gridDim.y, y0 = blockIdx.y * yw;
    const int yn = min(yw, ny - y0);
    if (yn <= 0) return;
    float2* c = reinterpret_cast<float2*>(fsm); float2* c2 = c + ny * nh; float2* twy = c2 + yw * nh; float2* twz = twy + ny;
    for (int i = t; i < ny * nh; i += blockDim.x) c[i] = spec[(size_t)x * ny * nh + i];
    for (int i = t; i < ny; i += blockDim.x) twy[i] = tw[nx + i];
    for (int i = t; i < nz; i += blockDim.x) twz[i] = tw[nx + ny + i];
    __syncthreads();
    for (int it = t; it < yn * nh; it += blockDim.x) {               // along y, inverse
        const int yy = it / nh, k = it - yy * nh;
        c2[it] = dsum<false>(ny, ny, y0 + yy, twy, [&](int ky) { return c[ky * nh + k]; });
    }
    __syncthreads();
    // along z, complex -> real (cuFFT's C2R: the half spectrum's Hermitian whole; kz 0's and the Nyquist's imaginary
    // parts drop out): v = Re X0 + 2 sum_{0 < k < nz/2} Re(X_k e^{2 pi i k z / nz}) (+ Re X_{nz/2} (-1)^z, nz even)
    const bool nyq = nz % 2 == 0;
    for (int it = t; it < yn * nz; it += blockDim.x) {
        const int yy = it / nz, z = it - yy * nz; const float2* row = c2 + yy * nh;
        // (k 0 taken at half weight inside the doubled sum: 2 Re(X0 / 2) = Re X0)
        const int kEnd = nyq ? nh - 1 : nh;
        float v = 2.f * dsum<false>(kEnd, nz, z, twz, [&](int k) { const float2 a = row[k]; return k ? a : make_float2(0.5f * a.x, 0.f); }).x;
        if (nyq) v += (z & 1) ? -row[nh - 1].x : row[nh - 1].x;
        grid[((size_t)x * ny + y0) * nz + it] = v;
    }
}

// the shared memory each kernel takes
inline size_t fftFwdBytes(int ny, int nz, int parts) { const int nh = nz / 2 + 1, kw = (nh + parts - 1) / parts; return (size_t)((ny * nz + 1) & ~1) * 4 + (size_t)(ny * kw + ny + nz) * 8; }
inline size_t fftLineBytes(int nx) { return (size_t)(2 * nx * FFT_LINES + nx) * 8; }
inline size_t fftInvBytes(int ny, int nz, int parts) { const int nh = nz / 2 + 1, yw = (ny + parts - 1) / parts; return (size_t)(ny * nh + yw * nh + ny + nz) * 8; }

}  // namespace omm
