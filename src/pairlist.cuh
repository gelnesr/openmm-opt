// Pair list and pair kernel: 8-atom groups against atom lists.
//
// Layout. Atoms are binned into xy COLUMNS (col nm wide), sorted by z within a column, and each column is padded to a
// multiple of 8 slots, so a GROUP (8 consecutive slots) never straddles two columns and stays compact (~0.35 nm
// across). Padding slots hold no atom (valid = 0) and are never listed.
//
// Lists. A group lists every real atom within cutoff + skin of any of its atoms (a half list only takes atoms of later
// groups, or later in its own group), with an INTERACT byte per entry: bit k is set if the group's k-th atom is within
// reach of this atom and is neither the atom itself nor an exception with it.
//
// Entries. entry = slot << 7 | code, where code = entryCode(sx, sy, sz) names the periodic image of j near the group
// (j + sx a + sy b + sz c). It is found once at build time, so the kernel adds a shift instead of wrapping every pair.
// sx spans -3..3 and sy -2..2 because in a triclinic box the image follows OpenMM's z-then-y-then-x reduction, and with
// c_y = L_y / 2 (a rhombic dodecahedron) an atom that drifted out of the cell since the re-sort can be two boxes away
// in y and three in x.
//
// Columns, slots and boxes use fractional coordinates (r = f_x a + f_y b + f_z c; scaled Cartesian for a rectangular
// box). A column is a range of (f_x, f_y), slot positions lie in the cell (each f in [0, 1)), and z, which only c has,
// is the sort key within a column. A periodic shift is then an index shift along one axis, also in a triclinic box.
//
// Kernel (groupForcesT). The half list holds each pair once. One warp per group; lane l takes entries l, l+32, ... and
// reads the group's atoms from shared memory (a broadcast), so j's force stays in the lane and is written once per
// entry. The group's forces are summed across the warp once at the end.
#pragma once
#include <type_traits>
#include "shortrange.cuh"     // PairConsts, PC, horner, wrap
#include "allpairs.cuh"       // non-periodic fallback used by groupForcesT
#ifndef OMM_GS
#define OMM_GS 8
#endif

namespace omm {

constexpr int GS = OMM_GS;         // atoms per group
#if OMM_GS > 8
typedef uint16_t Mask;            // an entry's interact bits, one per group atom
#else
typedef uint8_t Mask;
#endif
// Minimum list entries per group. The actual room is set from the system's density (Nonbonded::setSkins).
constexpr int LCAP = 1536;
constexpr int EXG = 16;           // max (group, mask) pairs of exception partners per slot (slotExclusions)

// Lanes of mask whose v equals this lane's. Uses __match_any_sync on sm_70+. Older GPUs emulate it with shuffles and
// ballots, one round per distinct value; every lane of mask takes every round, so the warp stays converged as the
// *_sync intrinsics require there.
__device__ __forceinline__ unsigned ommMatchAny(unsigned mask, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    unsigned left = mask, peers = 0;
    while (left) {
        const int lv = __shfl_sync(mask, v, __ffs(left) - 1);
        const unsigned eq = __ballot_sync(mask, v == lv);
        if (v == lv) peers = eq;
        left &= ~eq;
    }
    return peers;
#else
    return __match_any_sync(mask, v);
#endif
}
// Column key per atom: column id in the high 16 bits (up to 65536 columns), z quantised to L/65536 in the low 16
// bits, fine enough to order a column's atoms and find its gaps (layoutColumn). Also counts atoms per column.
__global__ void columnKeys(
    int n, const float4* pos, int ncx, int ncy, float colwx, float colwy, unsigned* key, int* idx, int* colCount) {
    // colwx, colwy are unused: they hold the box at graph capture, while fractional() reads the current box.
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned act = __ballot_sync(0xffffffffu, i < n); if (i >= n) return;
    float4 p = pos[i];
    float3 f = fractional(p.x, p.y, p.z); f.x -= floorf(f.x); f.y -= floorf(f.y); f.z -= floorf(f.z);
    int cx = min(ncx - 1, max(0, (int)(f.x * ncx))), cy = min(ncy - 1, max(0, (int)(f.y * ncy)));
    int col = cx * ncy + cy;
    unsigned zq = min(65535u, (unsigned)(f.z * 65536.f));
    key[i] = ((unsigned)col << 16) | zq; idx[i] = i;
    // One atomic per column per warp: consecutive atoms (a residue, a water) usually share a column.
    const unsigned peers = ommMatchAny(act, col);
    if ((int)(threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(&colCount[col], __popc(peers));
}
// Slot order without a radix sort: atoms are counted into columns (columnKeys), scattered by column with an atomic
// cursor per column, then each column is sorted by z in shared memory by rank (columns hold ~150 atoms).
__global__ void scatterByColumn(
    int n, const unsigned* key, const int* colStart, int* cursor, unsigned* bkey, int* border) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned act = __ballot_sync(0xffffffffu, i < n); if (i >= n) return;
    unsigned k = key[i]; int col = (int)(k >> 16);
    // One atomic per column per warp, as in columnKeys. Order within a bucket is arbitrary; sortColumns sorts by key,
    // then atom index, so the slots are deterministic.
    const unsigned peers = ommMatchAny(act, col); const int lane = threadIdx.x & 31, lead = __ffs(peers) - 1;
    int base = 0; if (lane == lead) base = atomicAdd(&cursor[col], __popc(peers));
    // Every active lane takes this shuffle from its own group's lead, with one mask for the whole converged warp, as
    // pre-Volta shuffles require.
    base = __shfl_sync(act, base, lead);
    int at = colStart[col] + base + __popc(peers & ((1u << lane) - 1));
    bkey[at] = k; border[at] = i;
}
// Column layout: z-sorted atoms in groups of GS. A group is closed early at a gap, when the next atom is more than
// ZGAP above the previous one or more than ZSPAN above the group's first. Otherwise a group could span a void and be
// very tall, and the tallest group sets how far every group's list search reaches in z. One thread per column
// (sortColumns) computes slotOff[s], each sorted atom's slot in its column, and padded[col], the column's slot count
// (a multiple of GS).
constexpr float ZGAP = 0.6f, ZSPAN = 1.5f;
// Entry image codes: sx -3..3, sy -2..2, sz -1..1.
constexpr int ENTRY_BITS = 7, ENTRY_MASK = 127, ENTRY_NOSHIFT = 52, ENTRY_CODES = 105;
__host__ __device__ __forceinline__ int entryCode(int sx, int sy, int sz) {
    return (sx + 3) * 15 + (sy + 2) * 3 + (sz + 1);
}
// ZSPAN capped at 0.4 L_z: groupBoxes would unwrap a group taller than half the box into a different image than the
// search uses, and its pairs would be lost.
__host__ __device__ __forceinline__ float zspanFor(float Lz) { return fminf(ZSPAN, 0.4f * Lz); }
// Computed by one thread from the column's sorted keys in shared memory (sortColumns).
__device__ __forceinline__ int layoutColumn(const unsigned* ky, int m, int* slotOff) {
    const float zscale = PC.L[2] * (1.f / 65536.f);
    int off = 0, k = 0; float z0 = 0.f, zp = 0.f; const float zspan = zspanFor(PC.L[2]);
    for (int s = 0; s < m; s++) {
        const float z = (ky[s] & 0xFFFFu) * zscale;
        if (k == GS) k = 0;
        else if (k > 0 && (z - zp > ZGAP || z - z0 > zspan)) { off += GS - k; k = 0; }
        if (k == 0) z0 = z;
        zp = z; slotOff[s] = off++; k++;
    }
    return (off + GS - 1) & ~(GS - 1);
}
constexpr int COLMAX = 2048;   // max atoms per column sorted in shared memory (24 KB with the sorted keys)
__global__ void sortColumns(const int* colStart, const int* colCount, const unsigned* bkey, const int* border,
    unsigned* skey, int* order, int* overflow, int* good, int* padded, int* slotOff) {
    // ks: sorted keys, for the layout
    __shared__ unsigned k[COLMAX]; __shared__ int o[COLMAX]; __shared__ unsigned ks[COLMAX];
    const int col = blockIdx.x, s0 = colStart[col], m = colCount[col];
    if (m > COLMAX) {
        if (threadIdx.x == 0) {
            atomicMax(overflow, 200000 + m);
            good[0] = 0;
            good[1] = 1;
            padded[col] = (m + GS - 1) & ~(GS - 1);
        }
        return;
    }   // the new layout is not committed (layoutCommit)
    for (int i = threadIdx.x; i < m; i += blockDim.x) { k[i] = bkey[s0 + i]; o[i] = border[s0 + i]; }
    __syncthreads();
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        unsigned ki = k[i]; int oi = o[i], r = 0;
        for (int j = 0; j < m; j++) { unsigned kj = k[j]; r += (kj < ki) || (kj == ki && o[j] < oi); }
        skey[s0 + r] = ki; order[s0 + r] = oi; ks[r] = ki;
    }
    __syncthreads();
    if (threadIdx.x == 0) padded[col] = layoutColumn(ks, m, slotOff + s0);
}
__global__ void columnEnds(
    int ncols, const int* start, const int* padded, int* end, int maxSlots, int* overflow, int* good) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ncols) return;
    end[i] = start[i] + padded[i];
    // on overflow the new layout is not committed (layoutCommit)
    if (end[i] > maxSlots) { atomicMax(overflow, 500000); end[i] = maxSlots; good[0] = 0; good[1] = 1; }
}
// A rebuild is computed into scratch (keys, the columns' padded starts and ends) and committed (slots cleared, then
// placed at their column's padded start plus their offset from layoutColumn) only if it fits. If a column exceeds
// COLMAX or the slots exceed their room, good[0] stays 0 and the old layout is kept (good[1] set so the evaluation
// relists from it) until the host resizes for the new one. This is decided on the device because a re-sort replayed
// in a CUDA graph has no host check before the forces.
__global__ void layoutCommit(int ncols, int maxSlots, const int* good, const int* startN, const int* endN, int* start,
    int* end, int* slotAtom, float4* spos, float2* slj, float* sc6, unsigned* maxHz, unsigned* driftBits, int* work) {
    if (!*good) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ncols) { start[i] = startN[i]; end[i] = endN[i]; }
    if (i < maxSlots) {
        slotAtom[i] = -1;
        spos[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        slj[i] = make_float2(0.f, 0.f);
        if (sc6) sc6[i] = 0.f;
    }
    if (i == 0) { *maxHz = 0; *driftBits = 0; work[0] = work[1] = 0; }
}
__global__ void placeSlots(int n, const unsigned* skey, const int* order, const int* slotOff, const int* colPadStart,
    int maxSlots, const float4* pos, const float2* lj, float4* spos, float2* slj, int* inv, int* slotAtom,
    const int* when = nullptr) {
    if (when && !*when) return;
    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= n) return;
    int col = (int)(skey[s] >> 16), slot = colPadStart[col] + slotOff[s];
    if (slot >= maxSlots) return;     // columnEnds raised the overflow
    int i = order[s]; float4 p = pos[i];
    const float3 f = fractional(p.x, p.y, p.z), t = lattice(floorf(f.x), floorf(f.y), floorf(f.z));   // wrap into the cell
    p.x -= t.x; p.y -= t.y; p.z -= t.z;
    spos[slot] = p; slj[slot] = lj[i]; inv[i] = slot; slotAtom[slot] = i;
}
// groupBoxes: group boxes over the real atoms (centre, half extent); a group straddling the box edge is unwrapped
// relative to its first atom. Also records the largest z half extent in *maxHz for buildLists' z window and, with
// sortZ, the centres' wrapped z at the re-sort (monotonic along a column, which buildLists relies on). Also writes each
// slot's build record brec (position and half skin, negative for no atom) so the list build needs one load per slot.
// Group box: centre (w < 0: no atoms; 2 if any atom has LJ, else 1) and half extent, in one record.
struct GBox { float4 c, h; };
// Added to a build record's half skin for an atom with Lennard-Jones; real half skins are far smaller.
constexpr float ROLE_MARK = 16.f;
__global__ void groupBoxes(int ngroups, const float4* spos, const int* slotAtom, const float* shalf, float4* brec,
    GBox* gb, const int* when, unsigned* maxHz, float* sortZ, int* govf = nullptr,
    const unsigned char* arole = nullptr) {
    // With arole (per-role reach, PC.dR), an atom with LJ gets ROLE_MARK added to its build record's half skin, and a
    // group containing one gets centre w = 2, else 1; buildLists uses these to pick each pair's reach.
    if (when && !*when) return;
    int g = blockIdx.x * blockDim.x + threadIdx.x; if (g >= ngroups) return;
    if (govf) { govf[g] = 0; if (g == 0) govf[ngroups] = 0; }   // new list: clear group overflow flags
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f}, x0[3]; bool first = true, lj = !arole;
    // Issue all loads first; interleaving them with the stores would serialise them.
    int at[GS]; float4 ps[GS]; float hs[GS];
#pragma unroll
    for (int a = 0; a < GS; a++) { const int s = g * GS + a; at[a] = slotAtom[s]; ps[a] = spos[s]; hs[a] = shalf[s]; }
#pragma unroll
    for (int a = 0; a < GS; a++) {
        int s = g * GS + a; if (at[a] < 0) { brec[s] = make_float4(0.f, 0.f, 0.f, -1.f); continue; }
        float4 p = ps[a]; float x[3] = {p.x, p.y, p.z};
        const bool r = arole && arole[at[a]]; lj |= r;
        brec[s] = make_float4(p.x, p.y, p.z, hs[a] + (r ? ROLE_MARK : 0.f));
        if (first) { x0[0] = x[0]; x0[1] = x[1]; x0[2] = x[2]; first = false; }
        float d[3] = {x[0] - x0[0], x[1] - x0[1], x[2] - x0[2]}; wrap3(d[0], d[1], d[2]);
        for (int k = 0; k < 3; k++) { float v = x0[k] + d[k]; lo[k] = fminf(lo[k], v); hi[k] = fmaxf(hi[k], v); }
    }
    if (first) {
        gb[g].c = make_float4(0, 0, 0, -1);
        gb[g].h = make_float4(0, 0, 0, 0);
        if (sortZ) sortZ[g] = 3.4e38f;
        return;
    }   // an empty group
    gb[g].c = make_float4(0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2]), lj ? 2.f : 1.f);
    gb[g].h = make_float4(0.5f * (hi[0] - lo[0]), 0.5f * (hi[1] - lo[1]), 0.5f * (hi[2] - lo[2]), 0);
    atomicMax(maxHz, __float_as_uint(0.5f * (hi[2] - lo[2])));
    if (sortZ) { float z = 0.5f * (lo[2] + hi[2]); sortZ[g] = z - PC.L[2] * floorf(z * PC.invL[2]); }
}
__global__ void slotHalfSkin(int n, const int* inv, const float* halfSkin, float* shalf, const int* when = nullptr) {
    if (when && !*when) return;
    int a = blockIdx.x * blockDim.x + threadIdx.x; if (a < n) shalf[inv[a]] = halfSkin[a];
}
// Per-column z bins built at the re-sort: zbin[col * NZB + b] is the column's first group with sortZ >= b L / NZB, so
// finding a z takes one lookup and a step or two instead of a binary search of dependent loads.
constexpr int NZB = 32;
__global__ void columnZBins(
    int ncols, const int* colPadStart, const int* colPadEnd, const float* sortZ, int* zbin, const int* when = nullptr) {
    if (when && !*when) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ncols * NZB) return;
    const int col = i / NZB, b = i % NZB, g0 = colPadStart[col] / GS, g1 = colPadEnd[col] / GS;
    const float z = b * PC.L[2] / NZB;
    int a = g0, e = g1; while (a < e) { int mid = (a + e) >> 1; if (sortZ[mid] >= z) e = mid; else a = mid + 1; }
    zbin[i] = a;
}

// List build, one warp per group, in two phases: (1) the neighbouring columns' GROUP boxes, one lane per group, are
// tested against this group's box and the groups in reach are collected; (2) those groups' atoms, 4 groups x 8 atoms
// per pass, are tested against the group's 8 atoms, giving an entry with its interact byte for every atom within
// reach of any of them.
constexpr int BW = 4, GCAP = 1024;           // warps per block; candidate groups per warp
// PH 1 collects candidate groups (into gcand / gnc); PH 2 lists their atoms. Separate kernels keep the two phases'
// latencies from being served in series at reduced occupancy.
template <int PH>
__global__ void __launch_bounds__(BW * 32) buildLists(int* gcand, int* gnc, int ngroups, int ncx, int ncy, float colwx,
    float colwy, float reach, float rc, const float* shalf, const unsigned* driftBits, const unsigned* maxHz,
    const float* sortZ, const int* zbin, const GBox* gb, const int* colPadStart, const int* colPadEnd,
    const float4* spos, const float4* brec, const int* slotAtom, const int* inv, const int* exStart, const int* exSlot,
    const int2* exGroup, const unsigned long long* exBloom, int* list, Mask* lexcl, int* llen, int* overflow, bool half,
    const int* when, unsigned long long* counter, int* work, int* govf = nullptr) {
    // govf flags groups whose candidates or list overflowed; groupForcesT computes their pairs directly. After the
    // per-group flags, govf[ngroups] is the count followed by the group ids, and govf[2 ngroups + 1] the largest room
    // wanted (the host grows the list at a check). Cleared at each build by groupBoxes.
    if (when && !*when) return;
    colwx = PC.colw[0]; colwy = PC.colw[1]; reach = PC.reach;   // the arguments hold capture-time values
    if (PH == 2 && counter && blockIdx.x == 0 && threadIdx.x == 0) *counter += 1;
    // the column search widened by the largest drift of any atom since the atoms were sorted into columns
    const float slack = __uint_as_float(*driftBits);
    __shared__ float4 gp[BW][GS];   // group atoms; w = cutoff + the atom's half skin
    // per-role extra reach of each group atom: PC.dR if it has LJ, else 0
    __shared__ float ga[BW][GS];
    __shared__ int rEnd[BW][32], rS0[BW][32], rN0[BW][32], rS1[BW][32];   // phase 1: each lane's runs, packed
    // phase 2: atoms that passed the box test, buffered until there is a full warp of them
    __shared__ float4 cbuf[PH == 2 ? BW : 1][64]; __shared__ int cent[PH == 2 ? BW : 1][64];
    // Candidate groups live in global memory (gcand), written by phase 1 and read by phase 2; in shared memory they
    // would limit occupancy.
    const int wl = threadIdx.x >> 5, l = threadIdx.x & 31;
    // With work, warps take groups from a counter (*work, zeroed before launch) on a grid sized to what the device
    // holds, so a step with nothing to rebuild retires few blocks and a rebuild stays balanced. Without it (for grids
    // that fit on the device at once anyway), each warp handles one group.
    bool once = false;
    for (;;) {
    int g = 0;
    if (work) { if (l == 0) g = atomicAdd(work, 1); g = __shfl_sync(0xffffffffu, g, 0); }
    else { if (once) break; once = true; g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; }
    if (g >= ngroups) break;
    __syncwarp();
    int* candG = gcand + (size_t)g * GCAP;
    float4 c = gb[g].c, h = gb[g].h;
    if (c.w < 0) { if (l == 0) { llen[g] = 0; gnc[g] = 0; } continue; }
    // With per-role reach (PC.dR > 0) the base reach is the Coulomb cutoff rc - dR; a pair of two LJ atoms adds dR.
    const float dR = PC.dR;
    if (l < GS) {
        const float4 b = brec[g * GS + l]; const bool r = b.w >= ROLE_MARK;
        gp[wl][l] = b.w >= 0.f ? make_float4(b.x, b.y, b.z, rc - dR + (r ? b.w - ROLE_MARK : b.w))
                               : make_float4(1e30f, 1e30f, 1e30f, 0.f);
        ga[wl][l] = r ? dR : 0.f;
    }
    __syncwarp();
    const float r2max = reach * reach, r2c = (reach - dR) * (reach - dR);   // r2c: group pairs not both with LJ
    const bool glj = c.w > 1.5f;   // this group has an atom with LJ (groupBoxes)
    int nc = 0;
    if (PH == 1) {
        // Reach in fractional x and y: the sphere plus the group box's corners (in a triclinic box f_x also depends
        // on y and z).
        const float rfx = (reach + slack) * PC.gfx + h.x * PC.invL[0] + h.y * fabsf(PC.m10) + h.z * fabsf(PC.m20),
                    rfy = (reach + slack) * PC.gfy + h.y * PC.invL[1] + h.z * fabsf(PC.m21);
        int mx = (int)ceilf(rfx * ncx) + 1, my = (int)ceilf(rfy * ncy) + 1;   // columns either side worth visiting
        float3 fc = fractional(c.x, c.y, c.z);
        fc.x -= floorf(fc.x);
        fc.y -= floorf(fc.y);
        int ccx = min(ncx - 1, max(0, (int)(fc.x * ncx))), ccy = min(ncy - 1, max(0, (int)(fc.y * ncy)));
        // Phase 1, one lane per neighbouring column. A column's groups are in z order (slots are z-sorted at the
        // re-sort), so the groups whose z can reach this box form one or two runs, found from the group centres
        // (padded by the largest half extent and the drift); only those are box-tested. Each column is visited once;
        // if the reach spans the box, every column is taken.
        const int sidex = min(2 * mx + 1, ncx), sidey = min(2 * my + 1, ncy), ncand = sidex * sidey;
        const int x0 = 2 * mx + 1 >= ncx ? 0 : ccx - mx, y0 = 2 * my + 1 >= ncy ? 0 : ccy - my;
        const float invSidey = 1.f / sidey;
        // A group in reach now has its centre within reach + both half heights of ours, and its centre at the re-sort
        // within that plus the drift since. sortZ is from the re-sort, so it is monotonic along the column.
        const float zreach = reach + h.z + __uint_as_float(*maxHz) + slack;
        for (int c0 = 0; c0 < ncand; c0 += 32) {
            int ci = c0 + l, found = 0, qs[2] = {0, 0}, qe[2] = {0, 0};
            int col = -1;
            if (ci < ncand) {
                // ci / sidey, exact for these small values, without an integer division
                const int qx = (int)((ci + 0.5f) * invSidey);
                int cx = x0 + qx, cy = y0 + ci - qx * sidey;
                cx += cx < 0 ? ncx : (cx >= ncx ? -ncx : 0);
                cy += cy < 0 ? ncy : (cy >= ncy ? -ncy : 0);
                bool near;
                if (!PC.tric) {   // rectangular box: distance from the column to the group box in x y
                    float rx = (cx + 0.5f) * colwx, ry = (cy + 0.5f) * colwy;
                    float dx = fmaxf(0.f, fabsf(wrap(rx - c.x, 0)) - h.x - 0.5f * colwx - slack),
                          dy = fmaxf(0.f, fabsf(wrap(ry - c.y, 1)) - h.y - 0.5f * colwy - slack);
                    near = dx * dx + dy * dy < r2max;
                } else {   // triclinic: rectangle test in fractional x and y
                    const float ux = (cx + 0.5f) / ncx - fc.x, uy = (cy + 0.5f) / ncy - fc.y;
                    near = fabsf(ux - rintf(ux)) - 0.5f / ncx < rfx && fabsf(uy - rintf(uy)) - 0.5f / ncy < rfy;
                }
                if (near) {
                    col = cx * ncy + cy;
                    int g0 = colPadStart[col] / GS, g1 = colPadEnd[col] / GS;
                    // A half list takes groups from g on, so skip columns that end before g.
                    if (!half || g1 > g) {
                        auto lower = [&](float z) {   // first group of the z bin, then forward to sortZ >= z
                            int bb = min(NZB - 1, max(0, (int)(z * PC.invL[2] * NZB)));
                            int a = zbin[col * NZB + bb];
                            while (a < g1 && sortZ[a] < z) a++;
                            return a;
                        };
                        float lo = c.z - zreach, hi = c.z + zreach;
                        if (hi - lo >= PC.L[2]) {
                            qs[0] = g0;
                            qe[0] = g1;
                            found = 1;
                        } else {
                            float a_ = lo - PC.L[2] * floorf(lo * PC.invL[2]),
                                  b_ = hi - PC.L[2] * floorf(hi * PC.invL[2]);
                            if (a_ <= b_) {
                                qs[0] = lower(a_);
                                qe[0] = lower(b_);
                                found = 1;
                            } else {
                                qs[0] = g0;
                                qe[0] = lower(b_);
                                qs[1] = lower(a_);
                                qe[1] = g1;
                                found = 2;
                            }
                        }
                    }
                }
            }
            // A half list wants only groups from g on: clamp the runs.
            if (half)
                for (int rr = 0; rr < 2; rr++) {
                    qs[rr] = max(qs[rr], g);
                    qe[rr] = max(qe[rr], qs[rr]);
                }
            // Pack the warp's runs end to end and take 32 groups per pass regardless of run lengths, keeping all lanes
            // busy.
            const int n0 = found > 0 ? qe[0] - qs[0] : 0, n1 = found > 1 ? qe[1] - qs[1] : 0;
            int inc = n0 + n1;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (l >= o) inc += v; }
        const int all = __shfl_sync(0xffffffffu, inc, 31);
        __syncwarp();
        rEnd[wl][l] = inc; rS0[wl][l] = qs[0]; rN0[wl][l] = n0; rS1[wl][l] = qs[1];
        __syncwarp();
        // Prefetch the next pass's boxes into registers the current pass is not reading.
        auto look = [&](const int base, int& qq, bool& has, GBox& rec) {
                    const int i = base + l;
                    has = i < all;
                    qq = 0;
                    if (has) {
                        int o = 0;   // lane whose runs hold item i: the first end past i
#pragma unroll
                        for (int step = 16; step; step >>= 1)
                            if (rEnd[wl][o + step - 1] <= i) o += step;
                        const int off = i - (o ? rEnd[wl][o - 1] : 0), k0 = rN0[wl][o];
                        qq = off < k0 ? rS0[wl][o] + off : rS1[wl][o] + off - k0;
                    }
                    rec.c = __ldg(&gb[qq].c);
                    rec.h = __ldg(&gb[qq].h);
        };
        auto test = [&](const int qq, const bool has, const GBox& rec) {
            bool keep = false;
            const float4 d = rec.c, e = rec.h;
            if (has && d.w >= 0) {
                float ux = d.x - c.x, uy = d.y - c.y, uz = d.z - c.z; wrap3(ux, uy, uz);
                float ex = fmaxf(0.f, fabsf(ux) - h.x - e.x), ey = fmaxf(0.f, fabsf(uy) - h.y - e.y),
                      ez = fmaxf(0.f, fabsf(uz) - h.z - e.z);
                keep = ex * ex + ey * ey + ez * ez < (glj && d.w > 1.5f ? r2max : r2c);
            }
            unsigned b = __ballot_sync(0xffffffffu, keep);
            if (keep) { int at = nc + __popc(b & ((1u << l) - 1)); if (at < GCAP) candG[at] = qq; }
            nc += __popc(b);
        };
        int qA, qB; bool hA, hB; GBox rA, rB;
        if (all > 0) look(0, qA, hA, rA);
        for (int base = 0; base < all; base += 64) {
            look(base + 32, qB, hB, rB); test(qA, hA, rA);
            if (base + 32 < all) { look(base + 64, qA, hA, rA); test(qB, hB, rB); }
        }
        __syncwarp();
    }
    if (nc > GCAP) {
        if (l == 0) {
            if (atomicExch(govf + g, 1) == 0) govf[ngroups + 1 + atomicAdd(govf + ngroups, 1)] = g;
        }
        nc = GCAP;
    }
    __syncwarp();
    if (l == 0) gnc[g] = nc;
    continue;
    } else {
        nc = gnc[g];
    }
    // Phase 2, software-pipelined two passes deep: a pass's candidate groups are loaded two passes ahead and its atoms'
    // records (position, half skin, validity, exception filter) one pass ahead. Nothing is inspected until its own
    // pass, so loads have a full pass to arrive. Past the last candidate the loads repeat it (cached) with lanes off.
    int count = 0;
    if (nc == 0) { if (l == 0) llen[g] = 0; continue; }
    constexpr int GPP = 32 / GS;       // candidate groups per pass (one lane per atom)
    const int sub = l & (GS - 1), gq = l / GS;
    const unsigned long long gbit = 1ull << (g & 63);
    int* const lg = list + (size_t)g * PC.lcap; Mask* const mg = lexcl + (size_t)g * PC.lcap; const int room = PC.lcap;
    unsigned sN = (unsigned)__ldg(candG + min(gq, nc - 1)) * GS + sub;
    int cN = __ldg(candG + min(GPP + gq, nc - 1));
    float4 pN = __ldg(brec + sN); unsigned long long bN = __ldg(exBloom + sN);
    // Two register sets, each pass loading into the one it is not reading, so the compiler cannot pull the wait for a
    // just-issued load into the current pass.
    unsigned sM = 0; float4 pM = pN; unsigned long long bM = 0;
    // Two stages, with atoms that pass the first packed into full warps for the second (cbuf, cent), since many
    // candidate atoms are out of reach of the group's box: (1) the atom's image and the box test, into the buffer;
    // (2) from the buffer, 32 at a time, the 8 atom tests, the exceptions and the entry. Order (by candidate, then
    // atom) is preserved.
    // If the group's box, widened by the reach and the drift since the sort, lies inside the cell, any atom within
    // reach is already at its nearest image and no image search is needed (most groups of a large box).
    const float rin = reach + slack;
    const bool inner = !PC.tric && c.x - h.x > rin && c.x + h.x + rin < PC.L[0] && c.y - h.y > rin &&
        c.y + h.y + rin < PC.L[1] && c.z - h.z > rin && c.z + h.z + rin < PC.L[2];
    int fill = 0, head = 0;
    auto stage2 = [&](const int nv) {
        bool keep = false; uint32_t im = 0; int ent = 0;
        if (l < nv) {
            const float4 p = cbuf[wl][(head + l) & 63]; ent = cent[wl][(head + l) & 63];
            // decode the role mark set by groupBoxes
            float hj = fabsf(p.w); const bool rj = hj >= ROLE_MARK; if (rj) hj -= ROLE_MARK;
            const unsigned s = (unsigned)ent >> ENTRY_BITS;
            const bool mayEx = __float_as_uint(p.w) >> 31;   // exception filter: a partner's group may be this one
            const int4* eg = reinterpret_cast<const int4*>(exGroup + (size_t)s * EXG);
            // load issued before the tests, read after them
            int4 v0 = make_int4(-1, 0, -1, 0); if (mayEx) v0 = __ldg(eg);
#pragma unroll
            for (int a = 0; a < GS; a++) {
                float4 q = gp[wl][a];
                float dx = q.x - p.x, dy = q.y - p.y, dz = q.z - p.z;
                // pair reach: cutoff (plus dR if both have LJ) plus both half skins
                const float rr = q.w + hj + (rj ? ga[wl][a] : 0.f);
                if (dx * dx + dy * dy + dz * dz < rr * rr) im |= 1u << a;
            }
            if (im) {
                uint32_t e = 0;
                // exclude itself (and, in a half list, the lower group atoms, so each pair appears once)
                if (s / GS == (unsigned)g) e |= half ? ((2u << (s % GS)) - 1) : (1u << (s % GS));
                if (mayEx) {
                    if (v0.x == -2) {   // too many partner groups for the table: walk the partners
                        const int at = slotAtom[s];
                        for (int k = exStart[at], k1 = exStart[at + 1]; k < k1; k++) {
                            const int ps = exSlot[k];
                            if (ps / GS == g) e |= 1u << (ps % GS);
                        }
                    } else {
#pragma unroll
                    for (int t = 0; t < EXG / 2; t++) {
                        const int4 v = t ? __ldg(eg + t) : v0;
                        if (v.x == g) e |= (uint32_t)v.y;
                        if (v.z == g) e |= (uint32_t)v.w;
                        if (v.z < 0) break;
                    }
                    }
                }
                im &= ~(uint32_t)e;
                keep = im != 0;
            }
        }
        const unsigned b = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            const int at = count + __popc(b & ((1u << l) - 1));
            if (at < room) { lg[at] = ent; mg[at] = (Mask)im; }
        }
        count += __popc(b);
    };
    auto pass = [&](const int k0, const unsigned s, float4 p, const unsigned long long bl, unsigned& sX, float4& pX,
                    unsigned long long& bX) {
        sX = (unsigned)cN * GS + sub;
        pX = __ldg(brec + sX);
        bX = __ldg(exBloom + sX);
        cN = __ldg(candG + min(k0 + 2 * GPP + gq, nc - 1));
        const float hj = p.w;
        bool in = false;
        int code = ENTRY_NOSHIFT;
        if (k0 + gq < nc && hj >= 0.f) {
            if (!inner) {
                // Image of j nearest the group's centre, using OpenMM's reduction order (as wrap3) in integers.
                float dx = p.x - c.x, dy = p.y - c.y, dz = p.z - c.z;
                const int sz = -(int)rintf(dz * PC.invL[2]);
                dz += sz * PC.L[2];
                dy += sz * PC.cy;
                dx += sz * PC.cx;
                const int sy = -(int)rintf(dy * PC.invL[1]);
                dx += sy * PC.bx;
                const int sx = max(-3, min(3, -(int)rintf(dx * PC.invL[0])));
                // Only an atom more than half a box outside its cell exceeds these; clamp so the code stays in range.
                const int syc = max(-2, min(2, sy));
                const int szc = max(-1, min(1, sz));   // the shift tables hold ENTRY_CODES entries
                const float3 t = lattice(sx, syc, szc);
                p.x += t.x;
                p.y += t.y;
                p.z += t.z;
                code = entryCode(sx, syc, szc);
            }
            // test against the group's box
            const float bx_ = fmaxf(0.f, fabsf(p.x - c.x) - h.x), by_ = fmaxf(0.f, fabsf(p.y - c.y) - h.y),
                        bz_ = fmaxf(0.f, fabsf(p.z - c.z) - h.z);
            in = bx_ * bx_ + by_ * by_ + bz_ * bz_ < (glj ? r2max : r2c);
        }
        const unsigned b = __ballot_sync(0xffffffffu, in);
        if (in) {
            // ring buffer: nothing moves when a warp's worth is taken
            const int at = (head + fill + __popc(b & ((1u << l) - 1))) & 63;
            cbuf[wl][at] = make_float4(p.x, p.y, p.z,
                __uint_as_float(__float_as_uint(hj) |
                    ((bl & gbit) ? 0x80000000u : 0u)));   // sign bit carries the exception filter
            cent[wl][at] = (int)(s << ENTRY_BITS) | code;
        }
        fill += __popc(b);
        __syncwarp();
        if (fill >= 32) {
            stage2(32);
            head += 32;
            fill -= 32;
            __syncwarp();
        }
    };
    for (int k0 = 0; k0 < nc; k0 += 2 * GPP) {
        pass(k0, sN, pN, bN, sM, pM, bM);
        if (k0 + GPP < nc) pass(k0 + GPP, sM, pM, bM, sN, pN, bN);
    }
    if (fill) stage2(fill);
    if (l == 0) { llen[g] = min(count, PC.lcap);
        if (count > PC.lcap) {
            atomicMax(govf + 2 * ngroups + 1, count);
            if (atomicExch(govf + g, 1) == 0) govf[ngroups + 1 + atomicAdd(govf + ngroups, 1)] = g;
        }
    }
    }
}

// Overflow atoms. The list holds every pair within the cutoff while each atom stays within its half skin of its
// position at the build (d_i <= h_i), since a pair's reach is rc + h_i + h_j. In large systems a few fast atoms exceed
// their half skin long before the rest. Instead of rebuilding, the integrator lists those atoms (flags[1] of them,
// from flags[2]; beyond the cap it raises the rebuild flag, flags[0]). For one step they are removed from the pair
// kernel (the sign of slj.x is flipped so their charge and LJ read as zero there) and their pairs are computed here
// directly from the columns, one warp per atom. Every other pair still satisfies the list's condition. A step that
// relists has no overflow atoms.
// Maximum overflow atoms per step; the cap in use is at most this.
constexpr int EXCAP = 8192;
__global__ void flipOverflow(const int* flags, int cap, const int* inv, float2* slj, int* zero = nullptr) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, count = flags[1];
    if (t == 0 && zero) *zero = 0;   // reset overflowForces' atom counter
    if (flags[0] || count > cap || t >= count) return;
    float2* p = slj + inv[flags[2 + t]];
    p->x = __uint_as_float(__float_as_uint(p->x) ^ 0x80000000u);
}
// Direct pairs: an atom's pairs within the cutoff, found from the columns rather than a list. Used for overflow atoms
// (above) and for atoms of a group whose list overflowed. MODE 0: overflow atom at slot si, with every partner except
// an overflow atom of lower index (which handles that pair). MODE 1: atom of overflowed group g, with partners in later
// groups and, within g, those of lower slot (the half list's rule), skipping overflow atoms. Forces go to both atoms;
// with ENERGY the pair energy goes into e. Terms match OpenMM: split Coulomb, switched Lorentz-Berthelot LJ, and
// LJPME's contribution and shift.
struct DirectArgs {
    int ncx, ncy;
    const unsigned* driftBits;
    const unsigned* maxHz;
    const float* sortZ;
    const int* zbin;
    const int* colPadStart;
    const int* colPadEnd;
    const float4* spos; const float2* slj; const int* slotAtom; const int* exStart; const int* exList; const float* sc6;
    const double4* sposD;   // positions for double kernels; the search reads spos
    const unsigned long long* exBloom;   // per slot: bit (group % 64) per exception partner's group (slotExclusions)
};
template <class R> __device__ __forceinline__ typename V4<R>::t posOf(const DirectArgs& A, int s);
template <> __device__ __forceinline__ float4 posOf<float>(const DirectArgs& A, int s) { return A.spos[s]; }
template <> __device__ __forceinline__ double4 posOf<double>(const DirectArgs& A, int s) { return A.sposD[s]; }
template <bool ENERGY, int MODE, class R = float>
__device__ void directPairs(const DirectArgs& A, int si, int (*rEnd)[32], int (*rS0)[32], int (*rN0)[32],
    int (*rS1)[32], typename V4<R>::t* force, double& e,
    // tab: LJ coefficient table by atom class (see groupForcesT's TAB)
    const float2* tab = nullptr, const int* scls = nullptr, int ncls = 0) {
    using V = typename V4<R>::t; const auto& CC = Cst<R>::c(); constexpr int NG = Cst<R>::NG, N6 = Cst<R>::N6;
    const int l = threadIdx.x & 31, wl = threadIdx.x >> 5, ncx = A.ncx, ncy = A.ncy, i = A.slotAtom[si];
    const float colwx = PC.colw[0], colwy = PC.colw[1];
    const float4 c = A.spos[si];
    const V cr = posOf<R>(A, si);
    const R qi = cr.w * CC.k_coul;
    const float2 li = A.slj[si];
    const R sgi = R(fabsf(li.x)); const R ci6 = A.sc6 ? R(A.sc6[si]) : R(0);   // sigma's sign is the overflow mark
    const int e0 = A.exStart[i], e1 = A.exStart[i + 1], g = si / GS, cli = tab ? scls[si] : 0;
    const unsigned long long exb = A.exBloom[si];
    // search reach: the LJ cutoff, the longer of the two
    const float slack = __uint_as_float(*A.driftBits), rc = sqrtf(PC.rcLJ2);
    const float rfx = (rc + slack) * PC.gfx, rfy = (rc + slack) * PC.gfy;
    const int mx = (int)ceilf(rfx * ncx) + 1, my = (int)ceilf(rfy * ncy) + 1;
    float3 fc = fractional(c.x, c.y, c.z); fc.x -= floorf(fc.x); fc.y -= floorf(fc.y);
    const int ccx = min(ncx - 1, max(0, (int)(fc.x * ncx))), ccy = min(ncy - 1, max(0, (int)(fc.y * ncy)));
    // Each column is visited once; if the reach spans the box, every column is taken.
    const int sidex = min(2 * mx + 1, ncx), sidey = min(2 * my + 1, ncy), ncand = sidex * sidey;
    const int x0 = 2 * mx + 1 >= ncx ? 0 : ccx - mx, y0 = 2 * my + 1 >= ncy ? 0 : ccy - my;
    const float zreach = rc + __uint_as_float(*A.maxHz) + slack;
    R fx = 0, fy = 0, fz = 0;
    for (int c0 = 0; c0 < ncand; c0 += 32) {
        const int ci = c0 + l;
        int q0 = 0, q1 = 0, r0 = 0, r1 = 0;
        if (ci < ncand) {
            const int qx = (int)((ci + 0.5f) / sidey);   // ci / sidey, exact for these small values
            int cx = x0 + qx, cy = y0 + ci - qx * sidey;
            cx += cx < 0 ? ncx : (cx >= ncx ? -ncx : 0); cy += cy < 0 ? ncy : (cy >= ncy ? -ncy : 0);
            bool near;
            if (!PC.tric) {
                const float dx = fmaxf(0.f, fabsf(wrap((cx + 0.5f) * colwx - c.x, 0)) - 0.5f * colwx - slack),
                            dy = fmaxf(0.f, fabsf(wrap((cy + 0.5f) * colwy - c.y, 1)) - 0.5f * colwy - slack);
                near = dx * dx + dy * dy < PC.rcLJ2;
            } else {
                const float ux = (cx + 0.5f) / ncx - fc.x, uy = (cy + 0.5f) / ncy - fc.y;
                near = fabsf(ux - rintf(ux)) - 0.5f / ncx < rfx && fabsf(uy - rintf(uy)) - 0.5f / ncy < rfy;
            }
            if (near) {
                const int col = cx * ncy + cy, g0 = A.colPadStart[col] / GS, g1 = A.colPadEnd[col] / GS;
                auto lower = [&](float z) {
                    int bb = min(NZB - 1, max(0, (int)(z * PC.invL[2] * NZB))), a = A.zbin[col * NZB + bb];
                    while (a < g1 && A.sortZ[a] < z) a++;
                    return a;
                };
                const float lo = c.z - zreach, hi = c.z + zreach;
                if (hi - lo >= PC.L[2]) { q0 = g0; q1 = g1; }
                else {
                    const float a_ = lo - PC.L[2] * floorf(lo * PC.invL[2]),
                                b_ = hi - PC.L[2] * floorf(hi * PC.invL[2]);
                    if (a_ <= b_) { q0 = lower(a_); q1 = lower(b_); }
                    else { q0 = g0; q1 = lower(b_); r0 = lower(a_); r1 = g1; }
                }
            }
        }
        // Pack the warp's runs end to end as the list search does, one lane per candidate slot.
        const int n0 = q1 - q0, n1 = r1 - r0;
        int inc = (n0 + n1) * GS;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (l >= o) inc += v; }
        const int all = __shfl_sync(0xffffffffu, inc, 31);
        __syncwarp();
        rEnd[wl][l] = inc; rS0[wl][l] = q0 * GS; rN0[wl][l] = n0 * GS; rS1[wl][l] = r0 * GS;
        __syncwarp();
        // Prefetch the next pass's slots (atom, LJ, position) into registers the current pass is not reading.
        auto look = [&](const int base, int& sl, bool& has, int& j, float2& lj, V& pj) {
            const int it = base + l; has = it < all; sl = 0;
            if (has) {
                int o = 0;
#pragma unroll
                for (int step = 16; step; step >>= 1) if (rEnd[wl][o + step - 1] <= it) o += step;
                const int off = it - (o ? rEnd[wl][o - 1] : 0), k0 = rN0[wl][o];
                sl = off < k0 ? rS0[wl][o] + off : rS1[wl][o] + off - k0;
            }
            j = A.slotAtom[sl]; lj = A.slj[sl]; pj = posOf<R>(A, sl);
        };
        auto eval = [&](const int sl, const bool has, const int j, const float2 lj, const V pj) {
            if (!has || j < 0 || j == i) return;
            if (MODE == 1 && !(sl / GS > g || (sl / GS == g && sl < si))) return;   // only the half list's pairs
            if (__float_as_uint(lj.x) >> 31) { if (MODE == 1 || j < i) return; }   // overflow partner handles it
            R dx = cr.x - pj.x, dy = cr.y - pj.y, dz = cr.z - pj.z; wrap3T<R>(dx, dy, dz);
            const R r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= CC.rcLJ2) return;   // LJ cutoff; the Coulomb real-space cutoff rc2 is no larger
            if ((exb >> ((sl / GS) & 63)) & 1ull) {   // possibly a partner's group: check the partners
                bool ex = false;
                for (int q = e0; q < e1; q++) ex |= A.exList[q] == j;
                if (ex) return;
            }
            const R ir = rsq<R>(r2), ir2 = ir * ir, u = r2 * CC.inv_rc2, qq = r2 < CC.rc2 ? qi * pj.w : R(0);
            R pgRc, dps; splitAt<NG>(CC, r2, ir, u, pgRc, dps);
            R fr = qq * (ir * ir2 + dps);
            if (ENERGY) e += (double)(qq * (ir - pgRc));
            if (tab) {
                const int clj = scls[sl];
                if (cli && clj) {
                    const float2 ab = tab[cli * ncls + clj]; const R ir6 = ir2 * ir2 * ir2;
                    R elj = (R(ab.x) * ir6 - R(ab.y)) * ir6,
                      frlj = (R(12) * R(ab.x) * ir6 - R(6) * R(ab.y)) * ir6 * ir2;
                    ljSwitchT<R>(r2, ir, elj, frlj);
                    fr += frlj;
                    if (ENERGY) e += (double)elj;
                }
            }
            const R ep24 = tab ? R(0) : R(li.y) * R(lj.y);
            if (ep24 != R(0)) {
                const R sg = sgi + R(fabsf(lj.x)), sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
                R elj = (R(1) / R(6)) * ep24 * (sr6 * sr6 - sr6), frlj = ep24 * sr6 * (R(2) * sr6 - R(1)) * ir2;
                ljSwitchT<R>(r2, ir, elj, frlj);
                fr += frlj;
                if (ENERGY) e += (double)elj;
                if (A.sc6) {   // LJPME contribution and energy shift
                    const R c6 = ci6 * R(A.sc6[sl]); fr += c6 * hornerT<N6 - 1>(CC.dp6s, u);
                    if (ENERGY) {
                        const R sc2 = sg * sg * CC.inv_rc2, s6 = sc2 * sc2 * sc2;
                        e +=
                            (double)(c6 * (hornerT<N6>(CC.p6, u) - CC.inv_rc6) - (R(1) / R(6)) * ep24 * (s6 * s6 - s6));
                    }
                }
            }
            fx += fr * dx; fy += fr * dy; fz += fr * dz;
            atomicAdd(&force[sl].x, -fr * dx); atomicAdd(&force[sl].y, -fr * dy); atomicAdd(&force[sl].z, -fr * dz);
        };
        int sA = 0, sB = 0, jA = -1, jB = -1;
        bool hA = false, hB = false;
        float2 lA = make_float2(0.f, 0.f), lB = lA;
        V pA = cr, pB = cr;
        if (all > 0) look(0, sA, hA, jA, lA, pA);
        for (int base = 0; base < all; base += 64) {
            look(base + 32, sB, hB, jB, lB, pB); eval(sA, hA, jA, lA, pA);
            if (base + 32 < all) { look(base + 64, sA, hA, jA, lA, pA); eval(sB, hB, jB, lB, pB); }
        }
        __syncwarp();
    }
    for (int o = 16; o; o >>= 1) {
        fx += __shfl_xor_sync(0xffffffffu, fx, o);
        fy += __shfl_xor_sync(0xffffffffu, fy, o);
        fz += __shfl_xor_sync(0xffffffffu, fz, o);
    }
    if (l == 0) { atomicAdd(&force[si].x, fx); atomicAdd(&force[si].y, fy); atomicAdd(&force[si].z, fz); }
}
template <class R = float>
__global__ void __launch_bounds__(128)
    overflowForces(const int* flags, int cap, DirectArgs A, const int* inv, typename V4<R>::t* force, const int* skip,
        int* work, const float2* tab = nullptr, const int* scls = nullptr, int ncls = 0) {
    if (skip && *skip) return;   // the all-pairs fallback handles this evaluation (allpairs.cuh)
    const int count = flags[1];
    __shared__ int rEnd[4][32], rS0[4][32], rN0[4][32], rS1[4][32];
    if (flags[0] || count > cap) return;
    // Warps take atoms from a counter on a grid of a few blocks per SM, so all blocks are resident at once and the
    // pair kernel launched after this one can run alongside it.
    double e = 0;
    for (;;) {
        int w = 0; if ((threadIdx.x & 31) == 0) w = atomicAdd(work, 1); w = __shfl_sync(0xffffffffu, w, 0);
        if (w >= count) break;
        directPairs<false, 0, R>(A, inv[flags[2 + w]], rEnd, rS0, rN0, rS1, force, e, tab, scls, ncls);
        __syncwarp();
    }
}

// Exception partners in slot numbers (per rebuild). Each slot's partners are also stored as up to EXG (group, mask)
// pairs (the group, and which of its 8 atoms are partners), so the list build can answer "is j excluded with any of
// group g's atoms" from j's few pairs instead of walking its partners.
// exBloom: bit (group % 64) set for each partner's group; one load rules out nearly every candidate group.
__global__ void slotExclusions(int n, const int* exStart, const int* exList, const int* inv, int* exSlot,
                               int2* exGroup, unsigned long long* exBloom, int* overflow, const int* when = nullptr) {
    if (when && !*when) return;
    int o = blockIdx.x * blockDim.x + threadIdx.x; if (o >= n) return;
    int ng = 0;
    int2 grp[EXG];
    const int s = inv[o], k1 = exStart[o + 1];
    // Take partners 8 at a time so their dependent loads overlap; the order, and so the table, is unchanged.
    for (int kb = exStart[o]; kb < k1; kb += 8) {
        int pa[8];
#pragma unroll
        for (int a = 0; a < 8; a++) pa[a] = kb + a < k1 ? exList[kb + a] : 0;
#pragma unroll
        for (int a = 0; a < 8; a++) pa[a] = kb + a < k1 ? inv[pa[a]] : 0;
#pragma unroll
        for (int a = 0; a < 8; a++) {
        const int k = kb + a; if (k >= k1) break;
        int ps = pa[a]; exSlot[k] = ps;
        int gq = ps / GS, bit = 1 << (ps % GS), t = 0;
        if (ng > EXG) continue;   // table full: only exSlot is still needed
        for (; t < ng; t++) if (grp[t].x == gq) { grp[t].y |= bit; break; }
        if (t == ng) { if (ng == EXG) { ng = EXG + 1; continue; } grp[ng++] = make_int2(gq, bit); }
        }
    }
    // Partners span more groups than the table holds (e.g. a spread-out molecule in vacuum): mark the slot (-2) so
    // the list build walks its partners itself, and set every bloom bit.
    if (ng > EXG) {
        exBloom[s] = ~0ull; exGroup[(size_t)s * EXG] = make_int2(-2, 0);   // only the mark is read
        return;
    }
    unsigned long long bloom = 0;
    for (int t = 0; t < ng; t++) bloom |= 1ull << (grp[t].x & 63);
    exBloom[s] = bloom;
    // Write only the part of the table that is read: the pairs, then end marks through the pair of entries the reader
    // loads together.
    for (int t = 0, e = min(EXG, (ng & ~1) + 2); t < e; t++)
        exGroup[(size_t)s * EXG + t] = t < ng ? grp[t] : make_int2(-1, 0);
}

// Pair kernel over the half list, transposed: lane l takes list entries l, l+32, ... and walks the group's 8 i atoms
// from shared memory (a broadcast). j's force stays in the lane; the 8 i forces accumulate per lane and are summed
// across the warp once at the end.
// FB: non-periodic systems (CutoffNonPeriodic). If atoms have spread beyond the internal box the list works in (*skip
// set), the blocks instead compute every pair within the cutoff tile by tile (allpairs.cuh), in the same launch.
// LJP: OpenMM's LJPME. Each pair inside the cutoff adds back the dispersion mesh's part, C6 g(beta r)/r^6 (C6 = c_i
// c_j; sc6 holds each slot's c), and its energy is shifted as in OpenMM (by the LB LJ and C6 / rc^6 at the cutoff;
// any switch applies to the LB LJ only).
// TAB: LJ from a table by atom class (tab: A, B of A / r^12 - B / r^6, ncls per side; scls: each slot's class, 0 for
// none) instead of Lorentz-Berthelot. This evaluates a caller's pair term of that form (e.g. CHARMM NBFIX as a
// CustomNonbondedForce) in the same pass over the list.
// PMEF: OpenMM's PME in float, with the split from erf (splitAt). A separate variant so the prolate split's register
// budget is unaffected.
template <bool ENERGY, bool FB = false, bool LJP = false, class R = float, bool TAB = false, bool PMEF = false>
// The hot variant (float, forces only) is limited to 64 registers for 8 blocks per SM.
__global__ void __launch_bounds__(128, (std::is_same<R, float>::value && !ENERGY && !FB && !LJP) ? 8 : 1)
    groupForcesT(int ngroups, int nchunk, int chunk, const int* list, const Mask* lexcl, const int* llen,
        const typename V4<R>::t* spos, const float2* slj, const int* slotAtom, typename V4<R>::t* force, double* energy,
        const int* skip, AllPairArgs ap = AllPairArgs{}, const float* sc6 = nullptr, const int* govf = nullptr,
        const DirectArgs* da = nullptr, const float2* tab = nullptr, const int* scls = nullptr, int ncls = 0) {
    // R: precision of positions, forces and constants. The list, its images and the overflow marks are float either
    // way.
    using V = typename V4<R>::t; const auto& C = Cst<R>::c(); constexpr int NG = Cst<R>::NG, N6 = Cst<R>::N6;
    if constexpr (FB) {
        if (*skip) {
            __shared__ V apP[4][32]; __shared__ float2 apL[4][32];
            const int wl = threadIdx.x >> 5; double e = 0;
            allPairBody<ENERGY, true, R, false>(
                ap, blockIdx.x * 4 + wl, (long long)gridDim.x * 4, apP[wl], apL[wl], force, e);
            if (ENERGY) {
                for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
                if ((threadIdx.x & 31) == 0) atomicAdd(energy, e);
            }
            return;
        }
    }
    __shared__ V shift[ENTRY_CODES];
    __shared__ V ip[4][GS]; __shared__ float2 il[4][GS]; __shared__ float ic6[4][GS]; __shared__ int icl[4][GS];
    const int wl = threadIdx.x >> 5, l = threadIdx.x & 31;
    for (int k = threadIdx.x; k < ENTRY_CODES; k += blockDim.x) {   // image shift per code: sx a + sy b + sz c
        R tx, ty, tz; latticeT<R>(R(k / 15 - 3), R(k / 3 % 5 - 2), R(k % 3 - 1), tx, ty, tz);
        shift[k] = V4<R>::make(tx, ty, tz, R(0));
    }
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, g = w / nchunk, c0 = (w % nchunk) * chunk;
    // Issue the block's initial loads together (list length, first entries and their j atoms, alongside the group's
    // own atoms) so they do not wait on each other.
    const int* L_ = list + (size_t)g * PC.lcap; const Mask* E_ = lexcl + (size_t)g * PC.lcap;
    int k = c0 + l, len = 0, ent = 0, gov = 0; unsigned exn = 0u;
    if (g < ngroups) {
        len = min(llen[g], c0 + chunk);
        gov = govf ? govf[g] : 0;
        if (k < PC.lcap) {
            ent = __ldg(L_ + k);
            exn = __ldg(E_ + k);
        }
    }
    if (k >= len || gov) { ent = 0; exn = 0u; }
    V pjn = ldgV(spos + (ent >> ENTRY_BITS));
    float2 ljn = __ldg(slj + (ent >> ENTRY_BITS));
    float cjn = LJP ? __ldg(sc6 + (ent >> ENTRY_BITS)) : 0.f;
    int cln = TAB ? __ldg(scls + (ent >> ENTRY_BITS)) : 0;
    if (g < ngroups && l < GS) {
        V p = spos[g * GS + l]; p.w *= C.k_coul; float2 q = slj[g * GS + l];
        // overflow atom: its pairs are computed by overflowForces
        if (__float_as_uint(q.x) >> 31) { p.w = R(0); q.y = 0.f; }
        ip[wl][l] = p; il[wl][l] = q;
        if (LJP) ic6[wl][l] = sc6[g * GS + l];
        if (TAB) icl[wl][l] = (__float_as_uint(q.x) >> 31) ? 0 : scls[g * GS + l];   // overflow atom: no class here
    }
    __syncthreads();
    if (g >= ngroups) return;
    if (gov) {   // list overflowed: the group's first warp computes its half-list pairs from the columns;
                 // the host grows the list at the next check
        __shared__ int rE[4][32], rS0[4][32], rN0[4][32], rS1[4][32];
        if (c0 == 0) {
            double ed = 0;
            for (int a = 0; a < GS; a++) {
                const int si = g * GS + a;
                // overflow atom: handled by overflowForces
                if (slotAtom[si] < 0 || (__float_as_uint(slj[si].x) >> 31)) continue;
                directPairs<ENERGY, 1, R>(*da, si, rE, rS0, rN0, rS1, force, ed, TAB ? tab : nullptr, scls, ncls);
            }
            if (ENERGY) {
                for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o);
                if (l == 0) atomicAdd(energy, ed);
            }
        }
        return;
    }
    if (c0 >= len) return;
    R fi[GS][3];
#pragma unroll
    for (int a = 0; a < GS; a++) fi[a][0] = fi[a][1] = fi[a][2] = R(0);
    R e = 0;
    // Load the next entry's j before computing this one to hide the gather latency.
    for (; k < len; k += 32) {
        const int sj = ent >> ENTRY_BITS; const V sh = shift[ent & ENTRY_MASK];
        V pj = pjn; float2 lj = ljn; float cj = cjn; const unsigned ex = exn; int cl = cln;
        if (k + 32 < len) {
            ent = __ldg(L_ + k + 32);
            exn = __ldg(E_ + k + 32);
            pjn = ldgV(spos + (ent >> ENTRY_BITS));
            ljn = __ldg(slj + (ent >> ENTRY_BITS));
            if (LJP) cjn = __ldg(sc6 + (ent >> ENTRY_BITS));
            if (TAB) cln = __ldg(scls + (ent >> ENTRY_BITS));
        }
        pj.x += sh.x; pj.y += sh.y; pj.z += sh.z;          // j's image near the group
        // overflow atom: its pairs are computed by overflowForces
        if (__float_as_uint(lj.x) >> 31) { pj.w = R(0); lj.y = 0.f; cj = 0.f; cl = 0; }
        R gx = 0, gy = 0, gz = 0;
#pragma unroll
        for (int a = 0; a < GS; a++) {
            // Branch-free: every lane computes all 8 pairs, with out-of-range or excluded pairs given a zero factor,
            // so the compiler can interleave the 8 independent computations. The only branch left (whether the group's
            // atom has LJ) is uniform.
            const V pi = ip[wl][a];
            const R dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
            const R r2 = dx * dx + dy * dy + dz * dz;
            // Two cutoffs: LJ (rcLJ2, the force's) and Coulomb real space (rc2, at most rcLJ2; shorter only if
            // Nonbonded::rcC is). Beyond rc2 Coulomb comes from the mesh alone (qq = 0, and the polynomial at u > 1 is
            // finite).
            const bool on = ((ex >> a) & 1u) && r2 < C.rcLJ2;
            const R rs = on ? r2 : C.rcLJ2;                     // a safe argument where off
            const R ir = rsq<R>(rs), ir2 = ir * ir, u = rs * C.inv_rc2;
            const R qq = on && r2 < C.rc2 ? pi.w * pj.w : R(0);
            R pgRc, dps; splitAt<NG, PMEF ? 1 : 0>(C, rs, ir, u, pgRc, dps);   // dps: dPg/du with 2/rc^3 folded in
            R fr = qq * (ir * ir2 + dps);
            if (ENERGY) e += qq * (ir - pgRc);
            if constexpr (TAB) {
                const int ci = icl[wl][a];
                // uniform: the group's atom has a class (not a water hydrogen)
                if (ci != 0) {
                    const float2 ab = __ldg(tab + ci * ncls + cl);
                    const R ir6 = ir2 * ir2 * ir2, A_ = on ? R(ab.x) : R(0), B_ = on ? R(ab.y) : R(0);
                    R elj = (A_ * ir6 - B_) * ir6, frlj = (R(12) * A_ * ir6 - R(6) * B_) * ir6 * ir2;
                    ljSwitchT<R>(rs, ir, elj, frlj);
                    if (ENERGY) e += elj;
                    fr += frlj;
                }
            } else {
            const float2 li = il[wl][a];
            // uniform: the group's atom has LJ (not a water hydrogen)
            if (li.y != 0.f) {
                const R ep24 = on ? R(li.y) * R(lj.y) : R(0);  // 24 eps (each atom holds sqrt(24 eps))
                const R sg = R(li.x) + R(lj.x), sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
                R elj = (R(1) / R(6)) * ep24 * (sr6 * sr6 - sr6), frlj = ep24 * sr6 * (R(2) * sr6 - R(1)) * ir2;
                ljSwitchT<R>(rs, ir, elj, frlj);
                if (ENERGY) e += elj;
                fr += frlj;
                if (LJP) {
                    const R c6 = on ? R(ic6[wl][a]) * R(cj) : R(0);
                    fr += c6 * hornerT<N6 - 1>(C.dp6s, u);
                    if (ENERGY) {
                        const R sc2 = sg * sg * C.inv_rc2, s6 = sc2 * sc2 * sc2;
                        e += c6 * (hornerT<N6>(C.p6, u) - C.inv_rc6) - (R(1) / R(6)) * ep24 * (s6 * s6 - s6);
                    }
                }
            }
            }
            fi[a][0] += fr * dx; fi[a][1] += fr * dy; fi[a][2] += fr * dz;
            gx += fr * dx; gy += fr * dy; gz += fr * dz;
        }
        if (gx != R(0) || gy != R(0) || gz != R(0)) {
            atomicAdd(&force[sj].x, -gx);
            atomicAdd(&force[sj].y, -gy);
            atomicAdd(&force[sj].z, -gz);
        }
    }
#pragma unroll
    for (int a = 0; a < GS; a++)
#pragma unroll
        for (int c = 0; c < 3; c++) {
            R v = fi[a][c];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            fi[a][c] = v;
        }
    if (l < GS) {
        R vx = 0, vy = 0, vz = 0;
#pragma unroll
        for (int a = 0; a < GS; a++) if (a == l) { vx = fi[a][0]; vy = fi[a][1]; vz = fi[a][2]; }
        atomicAdd(&force[g * GS + l].x, vx); atomicAdd(&force[g * GS + l].y, vy); atomicAdd(&force[g * GS + l].z, vz);
    }
    if (ENERGY) {
        double ed = e;
        for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o);
        if (l == 0) atomicAdd(energy, ed);
    }
}

}  // namespace omm
