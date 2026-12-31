// All-pairs nonbonded forces with no periodic images. Without CUT this is OpenMM's NoCutoff: Coulomb qq/r plus
// Lennard-Jones with Lorentz-Berthelot mixing over every pair except the exceptions, whose terms come from the
// exception kernel in shortrange.cuh. With CUT it is CutoffNonPeriodic: pairs within the cutoff, with the reaction
// field polynomial and the LJ switch. The neighbour-list kernel (groupForcesT, FB) also uses this body as a fallback
// when the atoms spread past the list's internal box.
//
// Atoms are in system order, 32 to a tile, and each warp takes a tile pair (ti <= tj). Lane l holds atom i = 32 ti + l;
// the j tile sits in shared memory and lane l reads atom (l + k) & 31 at step k. The j forces rotate round the warp by
// one shuffle per step, so after 32 steps each is back in its own lane. A diagonal tile takes each pair once.
// Excluded pairs (every exception) are masked inside the tile rather than computed and subtracted, because a bonded
// exception's LJ is ~1e6 kJ/mol and the difference of two such float sums would swamp the error budget. The masks are
// built on the host: 32 words per tile pair, bit jl of word l excluding the pair (32 ti + l, 32 tj + jl), located via
// excIdx[ti * T + tj] (-1 if none). Forces land at inv[i] if inv is set, otherwise at i.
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
    // Charges, used instead of pos.w when QS is set.
    const float* q = nullptr;
};
// QS reads charges from q instead of pos.w, so OpenMM's positions can be read in place. It is a template parameter
// rather than a runtime test so the list kernel's inlined fallback does not pay for it.
template <class R, bool QS = false> __device__ __forceinline__ typename V4<R>::t apPos(const AllPairArgs& A, int i);
template <> __device__ __forceinline__ float4 apPos<float, false>(const AllPairArgs& A, int i) { return A.pos[i]; }
template <> __device__ __forceinline__ float4 apPos<float, true>(const AllPairArgs& A, int i) {
    float4 p = A.pos[i];
    p.w = A.q[i];
    return p;
}
template <> __device__ __forceinline__ double4 apPos<double, false>(const AllPairArgs& A, int i) { return A.posD[i]; }
// Computes the pairs of the tile pairs this warp takes (warp w of nw, striding) and adds their energy to e. smp/sml
// hold the warp's 32 j atoms in shared memory (conflict-free reads), so only the j forces need shuffling.
// TILES enables the cutoff's tile shortcuts: skip a tile pair wholly beyond the cutoff, and test only the distance in a
// common tile. They are off in the list kernel's rarely taken fallback to save registers.
template <bool ENERGY, bool CUT, class R = float, bool TILES = true, bool QS = false>
__device__ __forceinline__ void allPairBody(const AllPairArgs& A, long long w, long long nw, typename V4<R>::t* smp,
    float2* sml, typename V4<R>::t* force, double& e) {
    using V = typename V4<R>::t; const auto& C = Cst<R>::c(); constexpr int NG = Cst<R>::NG;
    const int l = threadIdx.x & 31, T = A.T, n = A.n;
    // A work item is a run of up to S tile pairs along one row (ti, tj..tj+S-1, tj >= ti), so the i forces stay in
    // registers over the run and are written once. With S = 1 the tile pairs ti <= tj are numbered row by row and each
    // warp maps straight to one. With S > 1 items span T x ceil(T/S) and those wholly below the diagonal are skipped.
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
        // With a cutoff, the i tile's bounding box lets the warp skip j tiles wholly beyond the cutoff.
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
            // No pair of the two tiles is within the cutoff.
            if (g2 >= C.rc2) continue;
        }
        const int ex = A.excIdx[(size_t)ti * T + tj];
        const unsigned mask = ex >= 0 ? A.excMask[(size_t)ex * 32 + l] : 0u;
        const unsigned jvalid = __ballot_sync(0xffffffffu, jv);   // a padded j is never computed
        R fjx = 0, fjy = 0, fjz = 0;
        if (CUT && TILES && ex < 0 && ti != tj && jvalid == 0xffffffffu && iv) {
            // Common tile within the cutoff: only the distance is tested.
            for (int k = 0; k < 32; k++) {
                const int jl = (l + k) & 31;
                const V pj = smp[jl]; const float2 lq = sml[jl];
                const R dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z, d2 = dx * dx + dy * dy + dz * dz;
                const bool on = d2 < C.rc2;
                const R r2 = on ? d2 : R(1), ir = rsq<R>(r2), ir2 = ir * ir, qq = on ? pi.w * pj.w : R(0),
                        u = r2 * C.inv_rc2;
                R pgRc, dps; splitAt<NG, 0>(C, r2, ir, u, pgRc, dps);   // no mesh here: Pg is the reaction field's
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
            // Common tile: off the diagonal, no exclusions, all atoms real, so no per-pair tests.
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
            // The j atom this lane takes now; its force rotates with it.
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
            // Pass the j force to the lane that takes that atom next (lane l takes lane l + 1's).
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
    double e = 0;   // double: a whole system's energy summed over ~1e8 pairs
    allPairBody<ENERGY, CUT, R, true, QS>(A, blockIdx.x * 4 + wl, (long long)gridDim.x * 4, smp[wl], sml[wl], force, e);
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, e);
    }
}

// Builds the exclusion tile masks from the exceptions (host).
inline void allPairMasks(int n, const std::vector<int>& ei, const std::vector<int>& ej, std::vector<int>& idx,
    std::vector<unsigned>& masks) {
    const int T = (n + 31) / 32;
    idx.assign((size_t)T * T, -1); masks.clear();
    auto mark = [&](int a, int b) {   // orders the pair so a's tile row ti <= tj
        if (a / 32 > b / 32 || (a / 32 == b / 32 && a > b)) std::swap(a, b);
        const int t1 = a / 32, t2 = b / 32; int& x = idx[(size_t)t1 * T + t2];
        if (x < 0) { x = (int)(masks.size() / 32); masks.resize(masks.size() + 32, 0u); }
        masks[(size_t)x * 32 + a % 32] |= 1u << (b % 32);
        if (t1 == t2) masks[(size_t)x * 32 + b % 32] |= 1u << (a % 32);   // a diagonal tile is queried either way round
    };
    for (size_t e = 0; e < ei.size(); e++) mark(ei[e], ej[e]);
}

}  // namespace omm
