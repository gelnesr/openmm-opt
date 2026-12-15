// Every pair, no periodic images: OpenMM's NoCutoff (Coulomb qq/r and Lennard-Jones, Lorentz-Berthelot, over all pairs
// but the exceptions, whose own terms are the exception kernel's: shortrange.cuh, with no mesh) - and, with CUT, the
// pairs within the cutoff with the reaction field's polynomial and the LJ switch (PC): CutoffNonPeriodic's fallback,
// taken for an evaluation that finds its atoms spread past the internal box the list works in (Nonbonded::fallback) -
// inside the list's own pair kernel (groupForcesT, FB), its blocks striding over the tile pairs instead.
//
// Atoms in system order, 32 to a tile; a warp a tile pair (ti <= tj), the warps striding over them. Lane l holds atom
// i = 32 ti + l; the tile's j atoms are in shared memory, lane l taking atom (l + k) & 31 at step k, and the j forces
// rotate round the warp by a shuffle a step - after 32 steps each is back in the lane whose atom it is. A diagonal tile
// takes each pair once (i before j). An excluded pair (every exception: OpenMM's exceptions replace the pair) is masked
// inside the tile, never computed and subtracted: an exception between bonded atoms has an LJ of ~1e6 kJ/mol at 0.1 nm,
// and the difference of two such float sums is the size of the answer's error budget. The masks (bit jl of lane l's
// word: the pair (32 ti + l, 32 tj + jl) excluded) are built on the host, 32 words a tile pair that has any, found
// through excIdx[ti * T + tj] (-1: none). Forces land at inv[i] (a slot) or, without inv, at i.
#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include "shortrange.cuh"

namespace omm {

struct AllPairArgs {
    int n, T;
    const float4* pos;
    const float2* lj;
    const int* excIdx;
    const unsigned* excMask;
    const int* inv;
    const double4* posD = nullptr;
    int S = 1;
    FixedOut fo = FixedOut{};
    // (q: the charges apart, pos's w unread - OpenMM's own positions read directly)
    const float* q = nullptr;
};
// QS: the charges from q, not pos's w (OpenMM's positions read where they are) - a variant of its own, compiled only
// into the all-pairs kernels: a runtime test in every position read, inlined into the list kernel's fallback too, cost
// whole DHFR CutoffNonPeriodic 5% and the all-pairs kernel on 23,558 atoms 2%
template <class R, bool QS = false> __device__ __forceinline__ typename V4<R>::t apPos(const AllPairArgs& A, int i);
template <> __device__ __forceinline__ float4 apPos<float, false>(const AllPairArgs& A, int i) { return A.pos[i]; }
template <> __device__ __forceinline__ float4 apPos<float, true>(const AllPairArgs& A, int i) {
    float4 p = A.pos[i];
    p.w = A.q[i];
    return p;
}
template <> __device__ __forceinline__ double4 apPos<double, false>(const AllPairArgs& A, int i) { return A.posD[i]; }
// the pairs of the tile pairs this warp takes (warp w of nw, striding), their energy into e. smp/sml: the warp's 32 j
// atoms in shared memory (a lane reads atom (l + k) & 31 at step k: distinct, no conflicts), so only the j forces
// rotate round the warp (3 shuffles a step, not 9) TILES: the cutoff's tile paths - a tile pair wholly past the cutoff
// skipped, and a common tile with only the distance tested; off in the list kernel's fallback (groupForcesT's FB,
// rarely taken), whose registers they would otherwise be: whole DHFR CutoffNonPeriodic under omm's integrator 1550 ->
// 1460-1490 ns/day with them in, inlined or called
template <bool ENERGY, bool CUT, class R = float, bool TILES = true, bool QS = false>
__device__ __forceinline__ void allPairBody(const AllPairArgs& A, long long w, long long nw, typename V4<R>::t* smp,
    float2* sml, typename V4<R>::t* force, double& e) {
    using V = typename V4<R>::t; const auto& C = Cst<R>::c(); constexpr int NG = Cst<R>::NG;
    const int l = threadIdx.x & 31, T = A.T, n = A.n;
    // A work item is a run of up to S tile pairs along one row (ti, tj..tj+S-1, tj >= ti): the i forces stay in
    // registers over the run and land once (a force atomic a tile was 8 of a 28 us call on 2,500 atoms, more on
    // 23,000). S = 1: the tile pairs ti <= tj numbered row by row, each warp straight to one (walking T x T and
    // skipping the lower half left half the warps idle on a small system); S > 1 (a large one, warps to spare): items
    // over T x ceil(T/S), those wholly below the diagonal skipped.
    const int S = A.S, NS = (T + S - 1) / S;
    const long long nitem = S == 1 ? (long long)T * (T + 1) / 2 : (long long)T * NS;
    for (long long p = w; p < nitem; p += nw) {
        int ti, tjA, tjB;
        if (S == 1) {
            const double b = 2.0 * T + 1;
            ti = (int)((b - sqrt(b * b - 8.0 * (double)p)) * 0.5);
            auto rowStart = [&](long long r) { return r * (2LL * T - r + 1) / 2; };
            while (ti > 0 && rowStart(ti) > p) ti--;
            while (ti + 1 < T && rowStart(ti + 1) <= p) ti++;
            tjA = ti + (int)(p - rowStart(ti)); tjB = tjA + 1;
        } else {
            ti = (int)(p / NS); const int k = (int)(p % NS);
            tjA = max(ti, k * S); tjB = min(T, k * S + S);
            if (tjA >= tjB) continue;
        }
        const int i = ti * 32 + l;
        const bool iv = i < n;
        V pi = iv ? apPos<R, QS>(A, i) : V4<R>::make(0, 0, 0, 0);
        const float2 li = iv ? A.lj[i] : make_float2(0.f, 0.f);
        pi.w *= C.k_coul;
        // (with a cutoff: the i tile's bounding box, so a j tile wholly past the cutoff from it is skipped -
        // warp-uniform)
        R ilo[3], ihi[3];
        if (CUT && TILES) {
            const R c[3] = {pi.x, pi.y, pi.z};
            for (int d = 0; d < 3; d++) {
                R lo = iv ? c[d] : R(3e38), hi = iv ? c[d] : R(-3e38);
                for (int o = 16; o; o >>= 1) {
                    lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
                    hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
                }
                ilo[d] = lo; ihi[d] = hi;
            }
        }
        R fix = 0, fiy = 0, fiz = 0;
        for (int tj = tjA; tj < tjB; tj++) {
        const int j0 = tj * 32 + l; const bool jv = j0 < n;
        __syncwarp();
        smp[l] = jv ? apPos<R, QS>(A, j0) : V4<R>::make(0, 0, 0, 0); sml[l] = jv ? A.lj[j0] : make_float2(0.f, 0.f);
        __syncwarp();
        if (CUT && TILES) {
            const V pj = smp[l]; const R c[3] = {pj.x, pj.y, pj.z}; R g2 = 0;
            for (int d = 0; d < 3; d++) {
                R lo = jv ? c[d] : R(3e38), hi = jv ? c[d] : R(-3e38);
                for (int o = 16; o; o >>= 1) {
                    lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
                    hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
                }
                const R gap = max(R(0), max(lo - ihi[d], ilo[d] - hi)); g2 += gap * gap;
            }
            // (no pair of the two tiles within the cutoff: nothing to add, no force to land)
            if (g2 >= C.rc2) continue;
        }
        const int ex = A.excIdx[(size_t)ti * T + tj];
        const unsigned mask = ex >= 0 ? A.excMask[(size_t)ex * 32 + l] : 0u;
        const unsigned jvalid = __ballot_sync(0xffffffffu, jv);   // (a padded j is never computed)
        R fjx = 0, fjy = 0, fjz = 0;
        if (CUT && TILES && ex < 0 && ti != tj && jvalid == 0xffffffffu && iv) {
            // (the same tile within a cutoff: only the distance tested - the reaction field's polynomial, the LJ
            // switch)
            for (int k = 0; k < 32; k++) {
                const int jl = (l + k) & 31;
                const V pj = smp[jl]; const float2 lq = sml[jl];
                const R dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z, d2 = dx * dx + dy * dy + dz * dz;
                const bool on = d2 < C.rc2;
                const R r2 = on ? d2 : R(1), ir = rsq<R>(r2), ir2 = ir * ir, qq = on ? pi.w * pj.w : R(0),
                        u = r2 * C.inv_rc2;
                R pgRc, dps; splitAt<NG, 0>(C, r2, ir, u, pgRc, dps);   // (no mesh here: Pg is the reaction field's)
                R fr = qq * (ir * ir2 + dps);
                if (ENERGY) e += (double)(qq * (ir - pgRc));
                const R ep24 = on ? R(li.y) * R(lq.y) : R(0);
                const R sg = R(li.x) + R(lq.x), sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
                R elj = (R(1) / R(6)) * ep24 * (sr6 * sr6 - sr6), frlj = ep24 * sr6 * (R(2) * sr6 - R(1)) * ir2;
                ljSwitchT<R>(r2, ir, elj, frlj);
                if (ENERGY) e += (double)elj;
                fr += frlj;
                fix += fr * dx; fiy += fr * dy; fiz += fr * dz; fjx -= fr * dx; fjy -= fr * dy; fjz -= fr * dz;
                const int src = (l + 1) & 31;
                fjx = __shfl_sync(0xffffffffu, fjx, src);
                fjy = __shfl_sync(0xffffffffu, fjy, src);
                fjz = __shfl_sync(0xffffffffu, fjz, src);
            }
        } else
        if (!CUT && ex < 0 && ti != tj && jvalid == 0xffffffffu && iv) {
            // (the common tile: off the diagonal, no exclusion, every atom real - no per-pair test at all)
            for (int k = 0; k < 32; k++) {
                const int jl = (l + k) & 31;
                const V pj = smp[jl]; const float2 lq = sml[jl];
                const R dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
                const R ir = rsq<R>(dx * dx + dy * dy + dz * dz), ir2 = ir * ir, qq = pi.w * pj.w;
                const R sg = R(li.x) + R(lq.x), sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2, ep24 = R(li.y) * R(lq.y);
                const R fr = (qq * ir + ep24 * sr6 * (R(2) * sr6 - R(1))) * ir2;
                if (ENERGY) e += (double)(qq * ir + (R(1) / R(6)) * ep24 * (sr6 * sr6 - sr6));
                fix += fr * dx; fiy += fr * dy; fiz += fr * dz; fjx -= fr * dx; fjy -= fr * dy; fjz -= fr * dz;
                const int src = (l + 1) & 31;
                fjx = __shfl_sync(0xffffffffu, fjx, src);
                fjy = __shfl_sync(0xffffffffu, fjy, src);
                fjz = __shfl_sync(0xffffffffu, fjz, src);
            }
        } else
        for (int k = 0; k < 32; k++) {
            // the j atom this lane takes now (its force rotates with it)
            const int jl = (l + k) & 31;
            const V pj = smp[jl]; const float2 lq = sml[jl];
            const R dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z, d2 = dx * dx + dy * dy + dz * dz;
            const bool on =
                iv && ((jvalid >> jl) & 1u) && !((mask >> jl) & 1u) && (ti != tj || l < jl) && (!CUT || d2 < C.rc2);
            const R r2 = on ? d2 : R(1);
            const R ir = rsq<R>(r2), ir2 = ir * ir;
            const R qq = on ? pi.w * pj.w : R(0);
            R fr;
            if (CUT) {
                const R u = r2 * C.inv_rc2;
                R pgRc, dps; splitAt<NG, 0>(C, r2, ir, u, pgRc, dps);
                fr = qq * (ir * ir2 + dps);
                if (ENERGY) e += (double)(qq * (ir - pgRc));
            } else {
                fr = qq * ir * ir2;
                if (ENERGY) e += (double)(qq * ir);
            }
            const R ep24 = on ? R(li.y) * R(lq.y) : R(0);
            if (ep24 != R(0)) {
                const R sg = R(li.x) + R(lq.x), sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
                R elj = (R(1) / R(6)) * ep24 * (sr6 * sr6 - sr6), frlj = ep24 * sr6 * (R(2) * sr6 - R(1)) * ir2;
                if (CUT) ljSwitchT<R>(r2, ir, elj, frlj);
                if (ENERGY) e += (double)elj;
                fr += frlj;
            }
            fix += fr * dx; fiy += fr * dy; fiz += fr * dz; fjx -= fr * dx; fjy -= fr * dy; fjz -= fr * dz;
            // the j force on to the lane that takes that atom next (lane l takes lane l + 1's)
            const int src = (l + 1) & 31;
            fjx = __shfl_sync(0xffffffffu, fjx, src);
            fjy = __shfl_sync(0xffffffffu, fjy, src);
            fjz = __shfl_sync(0xffffffffu, fjz, src);
        }
        if (jv) {
            if (A.fo.f) addFixed(A.fo.f, A.fo.map ? A.fo.map[j0] : j0, A.fo.pad, fjx, fjy, fjz);
            else {
                const int b = A.inv ? A.inv[j0] : j0;
                atomicAdd(&force[b].x, fjx);
                atomicAdd(&force[b].y, fjy);
                atomicAdd(&force[b].z, fjz);
            }
        }
        }
        if (iv) {
            if (A.fo.f) addFixed(A.fo.f, A.fo.map ? A.fo.map[i] : i, A.fo.pad, fix, fiy, fiz);
            else {
                const int a = A.inv ? A.inv[i] : i;
                atomicAdd(&force[a].x, fix);
                atomicAdd(&force[a].y, fiy);
                atomicAdd(&force[a].z, fiz);
            }
        }
    }
}
template <bool ENERGY, bool CUT, class R = float, bool QS = false>
__global__ void __launch_bounds__(128) allPairForces(AllPairArgs A, typename V4<R>::t* force, double* energy) {
    __shared__ typename V4<R>::t smp[4][32]; __shared__ float2 sml[4][32];
    const int wl = threadIdx.x >> 5;
    double e = 0;   // (in double: a whole system's energy, ~1e5 kJ/mol over ~1e8 pairs)
    allPairBody<ENERGY, CUT, R, true, QS>(A, blockIdx.x * 4 + wl, (long long)gridDim.x * 4, smp[wl], sml[wl], force, e);
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, e);
    }
}

// the tile masks from the exceptions (host)
inline void allPairMasks(int n, const std::vector<int>& ei, const std::vector<int>& ej, std::vector<int>& idx,
    std::vector<unsigned>& masks) {
    const int T = (n + 31) / 32;
    idx.assign((size_t)T * T, -1); masks.clear();
    auto mark = [&](int a, int b) {          // the pair with a in tile row ti <= tj
        if (a / 32 > b / 32 || (a / 32 == b / 32 && a > b)) std::swap(a, b);
        const int t1 = a / 32, t2 = b / 32; int& x = idx[(size_t)t1 * T + t2];
        if (x < 0) { x = (int)(masks.size() / 32); masks.resize(masks.size() + 32, 0u); }
        masks[(size_t)x * 32 + a % 32] |= 1u << (b % 32);
        if (t1 == t2) masks[(size_t)x * 32 + b % 32] |= 1u << (a % 32);   // (a diagonal tile asks either way round)
    };
    for (size_t e = 0; e < ei.size(); e++) mark(ei[e], ej[e]);
}

}  // namespace omm
