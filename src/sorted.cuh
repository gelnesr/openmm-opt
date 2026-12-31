// The sorted layout (NonbondedParams::sorted), which uses no pair list. Every step each atom is moved to the xy column
// it is in and each column is re-sorted by z (sortOut, then sortIn). The pair kernel (columnPairs) then finds a group's
// partners directly: for each column within the cutoff of the group's bounding box, the contiguous run of slots whose
// z can reach it, located with a per-column z index. There are no skins, rebuilds or overflow atoms.
//
// Layout: column c holds its atoms z-sorted in slots [c * cap, c * cap + colN[c]); the rest of its cap is empty
// (slotAtom -1). A group is GS consecutive slots of one column. Exclusions are per atom: bit d - 1 of exm[a] marks the
// pair (a, a + d) as an exception, for d = 1..64 (setup rejects systems with exceptions further apart in index).
#pragma once

namespace omm {

// z bins per column: zbin[c * (SZB + 1) + b] is the first slot with z >= b Lz / SZB, and entry SZB is the column's end.
constexpr int SZB = 128;
constexpr int SINB = 64;    // atoms a column can receive from other columns per step
constexpr int SCAPP = 1024; // maximum column capacity (the sort runs in shared memory)

__device__ __forceinline__ float wrapIn(float x, int k) {      // into [0, L)
    x -= PC.L[k] * floorf(x * PC.invL[k]);
    return (x >= PC.L[k] || x < 0.f) ? 0.f : x;   // invL rounded up can leave x at -1 ulp just below a multiple of L
}
__device__ __forceinline__ int columnOf(float x, float y, int ncx, int ncy) {
    return min(ncx - 1, (int)(x * (1.f / PC.colw[0]))) * ncy + min(ncy - 1, (int)(y * (1.f / PC.colw[1])));
}

// Atoms that left their column are appended to the inbox of the column they are now in.
__global__ void sortOut(int nslots, int cap, int ncx, int ncy, const int* colN, const int* slotAtom, const float4* posq,
                        int* inbox, int* inboxN, int* flags) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    const int c = s / cap; if (s - c * cap >= colN[c]) return;
    const int a = slotAtom[s]; const float4 p = posq[a];
    const int d = columnOf(wrapIn(p.x, 0), wrapIn(p.y, 1), ncx, ncy);
    if (d == c) return;
    const int k = atomicAdd(&inboxN[d], 1);
    if (k < SINB) inbox[d * SINB + k] = a; else atomicMax(flags, 700000 + k + 1);
}

// One block per column: gather the atoms that stayed and those in the inbox, bitonic-sort them by z in shared memory,
// and write the slots (wrapped positions with charge, LJ, atom index, exclusion mask, and the atom -> slot map), the
// z index and the count. The column's slot forces are zeroed.
__global__ void __launch_bounds__(256)
    sortIn(int cap, int ncx, int ncy, int* colN, const int* slotAtomOld, int* slotAtomNew, const float4* posq,
        const float2* lj, const unsigned long long* exm, int* inbox, int* inboxN, float4* spos, float2* slj,
        unsigned long long* sexm, int* inv, float4* fslot, int* zbin, int* colStart, int* colEnd, int* flags) {
    __shared__ float key[SCAPP]; __shared__ int id[SCAPP]; __shared__ int m;
    const int c = blockIdx.x, base = c * cap, t = threadIdx.x, n0 = colN[c];
    if (t == 0) m = 0;
    __syncthreads();
    for (int r = t; r < n0; r += blockDim.x) {
        const int a = slotAtomOld[base + r]; const float4 p = posq[a];
        const float x = wrapIn(p.x, 0), y = wrapIn(p.y, 1);
        if (columnOf(x, y, ncx, ncy) != c) continue;
        const int k = atomicAdd(&m, 1); if (k < SCAPP) { key[k] = wrapIn(p.z, 2); id[k] = a; }
    }
    const int nin = min(inboxN[c], SINB);
    for (int r = t; r < nin; r += blockDim.x) {
        const int a = inbox[c * SINB + r];
        const int k = atomicAdd(&m, 1); if (k < SCAPP) { key[k] = wrapIn(posq[a].z, 2); id[k] = a; }
    }
    __syncthreads();
    const int mm = m;
    if (mm > cap) { if (t == 0) atomicMax(flags, 800000 + mm); }
    const int nc = min(mm, cap);
    int np = 32; while (np < nc) np <<= 1;
    for (int k = nc + t; k < np; k += blockDim.x) { key[k] = 3.0e38f; id[k] = -1; }
    __syncthreads();
    for (int size = 2; size <= np; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < np / 2; i += blockDim.x) {
                const int lo = 2 * i - (i & (stride - 1)), hi = lo + stride;
                const bool up = (lo & size) == 0;
                const float a = key[lo], b = key[hi];
                if ((a > b) == up) { key[lo] = b; key[hi] = a; const int q = id[lo]; id[lo] = id[hi]; id[hi] = q; }
            }
            __syncthreads();
        }
    for (int r = t; r < cap; r += blockDim.x) {
        const int s = base + r;
        fslot[s] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < nc) {
            const int a = id[r]; const float4 p = posq[a];
            spos[s] = make_float4(wrapIn(p.x, 0), wrapIn(p.y, 1), key[r], p.w); slj[s] = lj[a]; sexm[s] = exm[a];
            slotAtomNew[s] = a; inv[a] = s;
        } else { slotAtomNew[s] = -1; spos[s] = make_float4(0.f, 0.f, 0.f, 0.f); slj[s] = make_float2(0.f, 0.f); }
    }
    for (int b = t; b <= SZB; b += blockDim.x) {
        const float z = b * PC.L[2] * (1.f / SZB);
        int lo = 0, hi = nc;                     // binary search for the first r with key[r] >= z
        while (lo < hi) { const int mid = (lo + hi) >> 1; if (key[mid] < z) lo = mid + 1; else hi = mid; }
        zbin[c * (SZB + 1) + b] = base + (b == SZB ? nc : lo);
    }
    if (t == 0) { colN[c] = nc; colStart[c] = base; colEnd[c] = base + nc; inboxN[c] = 0; }
}

__device__ __forceinline__ bool excludedPair(int ai, int aj, unsigned long long mi, unsigned long long mj) {
    const int d = aj - ai;
    if (d > 0) return d <= 64 && ((mi >> (d - 1)) & 1ull);
    if (d < 0) return d >= -64 && ((mj >> (-d - 1)) & 1ull);
    return true;
}

// One warp per group. For every column offset in a half-plane (so each column pair is visited once; within the
// group's own column only later slots and the +Lz image), the runs of slots that can reach the group are packed end to
// end, one slot per lane, and each j is evaluated against the group's GS atoms as in groupForcesT.
template <bool ENERGY>
__global__ void __launch_bounds__(128)
    columnPairs(int ncx, int ncy, int cap, int R, const int* colN, const int* zbin, const float4* spos,
        const float2* slj, const int* slotAtom, const unsigned long long* sexm, float4* force, double* energy) {
    __shared__ float4 ip[4][GS];
    __shared__ float2 il[4][GS];
    __shared__ int ia[4][GS];
    __shared__ unsigned long long iex[4][GS];
    __shared__ int rEnd[4][32], rS[4][3][32], rN[4][3][32]; __shared__ float rX[4][32], rY[4][32];
    __shared__ float4 qp[4][64]; __shared__ int qs[4][64];
    const int wl = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int gpc = cap / GS, w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, c = w / gpc, k = w - c * gpc;
    if (c >= ncx * ncy) return;
    const int nC = colN[c]; if (GS * k >= nC) return;
    const int s0 = c * cap + GS * k, ni = min(GS, nC - GS * k);
    float4 pi = make_float4(0.f, 0.f, 0.f, 0.f);
    if (l < GS) {
        const bool ok = l < ni;
        pi = ok ? spos[s0 + l] : spos[s0];
        ip[wl][l] = make_float4(pi.x, pi.y, pi.z, ok ? pi.w * PC.k_coul : 0.f);
        il[wl][l] = ok ? slj[s0 + l] : make_float2(0.f, 0.f);
        ia[wl][l] = ok ? slotAtom[s0 + l] : -1000000; iex[wl][l] = ok ? sexm[s0 + l] : 0ull;
    }
    float x0 = l < ni ? pi.x : 3e38f, x1 = l < ni ? pi.x : -3e38f, y0 = l < ni ? pi.y : 3e38f,
          y1 = l < ni ? pi.y : -3e38f, z0 = l < ni ? pi.z : 3e38f, z1 = l < ni ? pi.z : -3e38f;
    for (int o = 16; o; o >>= 1) {
        x0 = fminf(x0, __shfl_xor_sync(0xffffffffu, x0, o)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, o));
        y0 = fminf(y0, __shfl_xor_sync(0xffffffffu, y0, o)); y1 = fmaxf(y1, __shfl_xor_sync(0xffffffffu, y1, o));
        z0 = fminf(z0, __shfl_xor_sync(0xffffffffu, z0, o)); z1 = fmaxf(z1, __shfl_xor_sync(0xffffffffu, z1, o));
    }
    __syncwarp();
    const int cx = c / ncy, cy = c - cx * ncy, side = 2 * R + 1, noff = side * side;
    const float wx = PC.colw[0], wy = PC.colw[1], Lz = PC.L[2];
    float fi[GS][3];
#pragma unroll
    for (int a = 0; a < GS; a++) fi[a][0] = fi[a][1] = fi[a][2] = 0.f;
    float e = 0.f;
    // The group's atom-index span: a j more than 64 away from all of them cannot be excluded, which skips most checks.
    int amin = l < ni ? ia[wl][l] : 0x7fffffff, amax = l < ni ? ia[wl][l] : -0x7fffffff;
    for (int o = 16; o; o >>= 1) {
        amin = min(amin, __shfl_xor_sync(0xffffffffu, amin, o));
        amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    int qh = 0, qn = 0;
    // Evaluate j's from the 64-entry ring, 32 at a time so every lane is busy. Each entry is a slot index, with bit 31
    // set when it is in the group's own column.
    auto pairsFromRing = [&](int cnt) {
        if (l >= cnt) return;
        const int at = (qh + l) & 63, code = qs[wl][at], sl = code & 0x7fffffff; const bool self = code < 0;
        const float4 pj = qp[wl][at];
        const float2 lj = slj[sl];
        const int aj = slotAtom[sl];
        const unsigned long long mj = sexm[sl];
        const bool exNear = aj >= amin - 64 && aj <= amax + 64;   // otherwise no exclusion with any group atom
        float gx = 0.f, gy = 0.f, gz = 0.f;
#pragma unroll
        for (int a = 0; a < GS; a++) {
            const float4 p = ip[wl][a];
            const float dx = p.x - pj.x, dy = p.y - pj.y, dz = p.z - pj.z;
            const float r2 = dx * dx + dy * dy + dz * dz;
            const bool on =
                r2 < PC.rc2 && (!self || sl > s0 + a) && !(exNear && excludedPair(ia[wl][a], aj, iex[wl][a], mj));
            const float rs = on ? r2 : PC.rc2;
            const float ir = rsqrtf(rs), ir2 = ir * ir, u = rs * PC.inv_rc2;
            const float qq = on ? p.w * pj.w : 0.f;
            float pgRc, dps; splitAt<NPG>(PC, rs, ir, u, pgRc, dps);
            float fr = qq * (ir * ir2 + dps);
            if (ENERGY) e += qq * (ir - pgRc);
            const float2 li = il[wl][a];
            if (li.y != 0.f) {
                const float ep24 = on ? li.y * lj.y : 0.f;
                const float sg = li.x + lj.x, sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
                float elj = (1.f / 6.f) * ep24 * (sr6 * sr6 - sr6), frlj = ep24 * sr6 * (2.f * sr6 - 1.f) * ir2;
                ljSwitch(rs, ir, elj, frlj);
                if (ENERGY) e += elj;
                fr += frlj;
            }
            fi[a][0] += fr * dx; fi[a][1] += fr * dy; fi[a][2] += fr * dz;
            gx += fr * dx; gy += fr * dy; gz += fr * dz;
        }
        if (gx != 0.f || gy != 0.f || gz != 0.f) {
            atomicAdd(&force[sl].x, -gx);
            atomicAdd(&force[sl].y, -gy);
            atomicAdd(&force[sl].z, -gz);
        }
    };
    for (int o0 = 0; o0 < noff; o0 += 32) {
        // One lane per column offset: its runs (the unshifted one and the z images below and above) and its xy image shift.
        const int ci = o0 + l;
        int st[3] = {0, 0, 0}, nn[3] = {0, 0, 0}; float sx = 0.f, sy = 0.f;
        if (ci < noff) {
            const int dx = ci / side - R, dy = ci - (ci / side) * side - R;
            if (dx > 0 || (dx == 0 && dy >= 0)) {
                const int X = cx + dx, Y = cy + dy;
                const int qx = X < 0 ? X + ncx : (X >= ncx ? X - ncx : X),
                          qy = Y < 0 ? Y + ncy : (Y >= ncy ? Y - ncy : Y);
                // The column's image nearest the group: (X - qx) is 0 or +-ncx.
                sx = (X - qx) * wx; sy = (Y - qy) * wy;
                const float ddx = fmaxf(0.f, fmaxf(X * wx - x1, x0 - (X + 1) * wx)),
                            ddy = fmaxf(0.f, fmaxf(Y * wy - y1, y0 - (Y + 1) * wy));
                const float d2 = ddx * ddx + ddy * ddy;
                if (d2 < PC.rc2) {
                    const float zr = sqrtf(PC.rc2 - d2), lo = z0 - zr, hi = z1 + zr;
                    const int* zb = zbin + (qy + qx * ncy) * (SZB + 1);
                    auto bin = [&](float z) { return min(SZB - 1, max(0, (int)(z * PC.invL[2] * SZB))); };
                    const bool self = dx == 0 && dy == 0;
                    const int a0 = zb[bin(fmaxf(lo, 0.f))], a1 = zb[bin(fminf(hi, Lz)) + 1];
                    st[0] = self ? max(a0, s0) : a0; nn[0] = max(0, a1 - st[0]);
                    if (lo < 0.f && !self) { st[1] = zb[bin(lo + Lz)]; nn[1] = zb[SZB] - st[1]; }
                    if (hi > Lz) { st[2] = zb[0]; nn[2] = zb[bin(hi - Lz) + 1] - st[2]; }
                }
            }
        }
        int inc = nn[0] + nn[1] + nn[2];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (l >= o) inc += v; }
        const int all = __shfl_sync(0xffffffffu, inc, 31);
        __syncwarp();
        rEnd[wl][l] = inc; rX[wl][l] = sx; rY[wl][l] = sy;
#pragma unroll
        for (int q = 0; q < 3; q++) { rS[wl][q][l] = st[q]; rN[wl][q][l] = nn[q]; }
        __syncwarp();
        // The runs packed end to end, one slot per lane. Slots within the cutoff of the group's box (and, in the group's
        // own column, only later slots) are pushed to the ring.
        for (int b0 = 0; b0 < all; b0 += 32) {
            const int it = b0 + l;
            bool keep = false; float4 pj = make_float4(0.f, 0.f, 0.f, 0.f); int sl = 0; bool self = false;
            if (it < all) {
                int o = 0;
#pragma unroll
                for (int step = 16; step; step >>= 1) if (rEnd[wl][o + step - 1] <= it) o += step;
                int off = it - (o ? rEnd[wl][o - 1] : 0), q = 0;
                if (off >= rN[wl][0][o]) {
                    off -= rN[wl][0][o];
                    q = 1;
                    if (off >= rN[wl][1][o]) {
                        off -= rN[wl][1][o];
                        q = 2;
                    }
                }
                sl = rS[wl][q][o] + off;
                self = o0 + o == R * side + R && q == 0;
                pj = spos[sl];
                pj.x += rX[wl][o]; pj.y += rY[wl][o]; pj.z += q == 1 ? -Lz : (q == 2 ? Lz : 0.f);
                const float bx = fmaxf(0.f, fmaxf(x0 - pj.x, pj.x - x1)), by = fmaxf(0.f, fmaxf(y0 - pj.y, pj.y - y1)),
                            bz = fmaxf(0.f, fmaxf(z0 - pj.z, pj.z - z1));
                keep = bx * bx + by * by + bz * bz < PC.rc2 && (!self || sl > s0);
            }
            const unsigned bal = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                const int at = (qh + qn + __popc(bal & ((1u << l) - 1))) & 63;
                qp[wl][at] = pj;
                qs[wl][at] = sl | (self ? 0x80000000 : 0);
            }
            qn += __popc(bal);
            __syncwarp();
            if (qn >= 32) { pairsFromRing(32); qh = (qh + 32) & 63; qn -= 32; __syncwarp(); }
        }
        __syncwarp();
    }
    if (qn > 0) pairsFromRing(qn);
#pragma unroll
    for (int a = 0; a < GS; a++)
#pragma unroll
        for (int cc = 0; cc < 3; cc++) {
            float v = fi[a][cc];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            fi[a][cc] = v;
        }
    if (l < ni) {
        float vx = 0.f, vy = 0.f, vz = 0.f;
#pragma unroll
        for (int a = 0; a < GS; a++) if (a == l) { vx = fi[a][0]; vy = fi[a][1]; vz = fi[a][2]; }
        atomicAdd(&force[s0 + l].x, vx); atomicAdd(&force[s0 + l].y, vy); atomicAdd(&force[s0 + l].z, vz);
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (l == 0) atomicAdd(energy, (double)e);
    }
}

}  // namespace omm
