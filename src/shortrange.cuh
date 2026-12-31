// Constants read by every short-range kernel, shared device helpers, and the exception kernel. The pair list and pair
// kernel are in pairlist.cuh.
//
// Short-range Coulomb: qq (1 - g(s))/r = qq (1/r - Pg(u)/rc), with s = r/rc, u = s^2 and g(s) = s Pg(u);
// force/r = qq (1/r^3 + 2 Pg'(u)/rc^3). Pg is a polynomial in u (see prolate.h) evaluated by Horner's rule in fp32.
#pragma once
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <type_traits>

namespace omm {
// OpenMM's 1/(4 pi eps0) in kJ nm / (mol e^2): ONE_4PI_EPS0 from CODATA 2018 (SimTKOpenMMRealType.h, OpenMM 8.1 and
// later). Used by every Coulomb term.
constexpr double K_COUL = 138.93545764438198;

// Terms of LJPME's direct-space dispersion g(beta r)/r^6 as a polynomial in u. Degree 11 holds it and its derivative
// to ~1e-5 of the largest value in fp32 for beta rc up to ~2.7.
constexpr int NP6 = 12;
// Terms of Pg (degree 7 in u). A compile-time count lets Horner unroll; degree 7 is as accurate as fp32 allows.
constexpr int NPG = 8;

struct PairConsts {
    float rc, rc2, inv_rc, two_inv_rc3, k_coul;   // k_coul = K_COUL
    // Box diagonal (a_x, b_y, c_z) and its inverse.
    float L[3], invL[3];
    // Off-diagonal of OpenMM's reduced triclinic box: a = (ax, 0, 0), b = (bx, by, 0), c = (cx, cy, cz).
    // All zero for a rectangular box.
    float bx, cx, cy;
    // Off-diagonal of the fractional transform: f_x = x/ax + y m10 + z m20, f_y = y/by + z m21, f_z = z/cz.
    float m10, m20, m21;
    // |grad f_x| and |grad f_y|: how far a distance reaches in fractional x and y (for the columns).
    float gfx, gfy;
    int tric;                                     // nonzero if the box has off-diagonal terms
    // LJPME: dispersion long range on a second mesh, with geometric C6 = c_i c_j.
    int ljpme;
    // A pair inside the cutoff adds C6 g(beta r)/r^6 = C6 p6(u); dp6s = -2/rc^2 dp6/du gives the force over r.
    float p6[NP6], dp6s[NP6];
    // 1/rc^6, for OpenMM's LJPME energy shift at the cutoff (its LB LJ and C6/rc^6 there).
    float inv_rc6;
    float pg[NPG], dpg[NPG];                      // Pg and dPg/du, lowest power first
    float inv_rc2, dpgs[NPG];                     // 1/rc^2; dPg/du * 2/rc^3 (the pair kernel's force term)
    // The list's reach: the cutoff plus the larger skin. Read at run time because a barostat can shrink the skins
    // under a captured graph.
    float reach;
    int lcap;                                     // a group's list capacity in entries (the list's stride); see setSkins
    // Column widths along x and y. They follow the box (setBox) and are read at run time so a captured graph survives
    // a box change.
    float colw[2];
    // OpenMM's LJ switching function: enabled, switching distance, and invSw = 1 / (rc - rsw).
    int swOn; float rsw, invSw;
    // Nonzero when a mesh holds the long range (prolate split or PME); an exception then gives back the mesh's share
    // of its pair. Zero means a reaction field: Pg is its polynomial and an exception is its own term alone.
    int meshOn;
    int excPBC;   // 1: exceptions use the nearest image (OpenMM's setExceptionsUsePeriodicBoundaryConditions);
                  // 0: the atoms' own positions
    // The user's LJ cutoff squared. rc above is the Coulomb real-space cutoff (Nonbonded::rcC), which may be shorter.
    float rcLJ2;
    // A pair of two LJ atoms reaches the LJ cutoff; any other pair the Coulomb cutoff, dR = rcLJ - rcC shorter.
    float dR;
    // OpenMM PME: alpha and 2 alpha / sqrt(pi). When nonzero the float kernels compute the split with erf directly
    // (splitAt) instead of Pg's polynomial; 0 means the polynomial.
    float pmeA, pmeG;
};
__constant__ PairConsts PC;

// The same constants in double, for the double-precision force kernels (a double context, or a tolerance float cannot
// reach). Polynomials go to degree 20 (~1e-13 of their largest value). The pair list stays in float and reads PC: it
// only decides which pairs are near, with a skin's slack.
constexpr int NPGD = 21, NP6D = 21;
struct PairConstsD {
    double rc, rc2, inv_rc, inv_rc2, k_coul;
    double L[3], invL[3], bx, cx, cy;
    double pg[NPGD], dpgs[NPGD];
    int swOn; double rsw, invSw;
    int ljpme; double p6[NP6D], dp6s[NP6D], inv_rc6;
    int meshOn, excPBC;
    double rcLJ2;   // the LJ cutoff squared; rc is the Coulomb cutoff
    double pmeA, pmeG;   // OpenMM's PME alpha and 2 alpha / sqrt(pi); 0 for the prolate split
};
__constant__ PairConstsD PCD;
// The constants a precision's kernels read, and their polynomial lengths.
template <class R> struct Cst;
template <> struct Cst<float> {
    static constexpr int NG = NPG, N6 = NP6;
    __device__ static const PairConsts& c() { return PC; }
};
template <> struct Cst<double> {
    static constexpr int NG = NPGD, N6 = NP6D;
    __device__ static const PairConstsD& c() { return PCD; }
};
__device__ __forceinline__ float4 ldgV(const float4* p) { return __ldg(p); }
__device__ __forceinline__ double4 ldgV(const double4* p) {
    const double2* q = reinterpret_cast<const double2*>(p);
    const double2 a = __ldg(q), b = __ldg(q + 1);
    return make_double4(a.x, a.y, b.x, b.y);
}
template <class R> struct V4;   // the 4-vector type of a precision
template <> struct V4<float> {
    using t = float4;
    __device__ static float4 make(float a, float b, float c, float d) { return make_float4(a, b, c, d); }
};
template <> struct V4<double> {
    using t = double4;
    __device__ static double4 make(double a, double b, double c, double d) { return make_double4(a, b, c, d); }
};
template <class R> __device__ __forceinline__ R rsq(R x);
// Flush-to-zero rsqrt: rsqrtf adds a denormal fixup that a squared distance never needs. OpenMM builds with fast math,
// which drops it the same way.
template <> __device__ __forceinline__ float rsq<float>(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
template <> __device__ __forceinline__ double rsq<double>(double x) { return 1.0 / sqrt(x); }
template <int N, class R> __device__ __forceinline__ R hornerT(const R* c, R u) {
    R s = c[N - 1];
#pragma unroll
    for (int j = N - 2; j >= 0; j--) s = s * u + c[j];
    return s;
}
// PME's real-space split at r^2 = r2 (ir = 1/r, g = 2 alpha / sqrt(pi)): pgRc = erf(alpha r)/r and
// dps = (1/r) d/dr erf(alpha r)/r, using R's erf. Matches OpenMM's exclusion term at any distance; below
// alpha r = 1e-6 it takes the limit 2 alpha / sqrt(pi), as OpenMM does.
template <class R>
__device__ __forceinline__ void erfSplit(R alpha, R g, R r2, R ir, R& pgRc, R& dps) {
    const R x = alpha * r2 * ir, ef = erf(x), ex = g * exp(-x * x);
    const bool z = !(x > R(1e-6));
    pgRc = z ? g : ef * ir;
    dps = z ? R(0) : (ex - ef * ir) * ir * ir;
}
// The split's two terms for a pair at r^2 = r2 (ir = 1/r, u = r2/rc^2): pgRc = Pg(u)/rc for the energy
// qq (1/r - pgRc), and dps = dPg/du 2/rc^3 for the force over r, qq (1/r^3 + dps).
// For OpenMM PME in float (C.pmeA > 0) it uses erff instead, because the degree-7 polynomial holds the erf split only
// to 6e-5 of 1/r while erff is accurate to float rounding, as in OpenMM's own kernel. PMEM: 0 polynomial, 1 erf,
// 2 decided by C (a uniform branch). The double kernels always use their degree-20 polynomial, accurate to 1e-13.
template <int NG, int PMEM = 2, class R, class CT>
__device__ __forceinline__ void splitAt(const CT& C, R r2, R ir, R u, R& pgRc, R& dps) {
    if constexpr (std::is_same<R, float>::value && PMEM != 0) {
        if (PMEM == 1 || C.pmeA > 0.f) { erfSplit<float>(C.pmeA, C.pmeG, r2, ir, pgRc, dps); return; }
    }
    pgRc = hornerT<NG>(C.pg, u) * C.inv_rc;
    dps = hornerT<NG - 1>(C.dpgs, u);
}
// OpenMM's minimum-image reduction (wrap3) and the lattice vector i a + j b + k c, at precision R.
template <class R> __device__ __forceinline__ void wrap3T(R& dx, R& dy, R& dz) {
    const auto& C = Cst<R>::c();
    R s = rint(dz * C.invL[2]); dz -= s * C.L[2]; dy -= s * C.cy; dx -= s * C.cx;
    s = rint(dy * C.invL[1]); dy -= s * C.L[1]; dx -= s * C.bx;
    s = rint(dx * C.invL[0]); dx -= s * C.L[0];
}
template <class R> __device__ __forceinline__ void latticeT(R i, R j, R k, R& x, R& y, R& z) {
    const auto& C = Cst<R>::c(); x = i * C.L[0] + j * C.bx + k * C.cx; y = j * C.L[1] + k * C.cy; z = k * C.L[2];
}
// OpenMM's switching function at precision R (see ljSwitch).
template <class R> __device__ __forceinline__ void ljSwitchT(R r2, R ir, R& elj, R& frlj) {
    const auto& C = Cst<R>::c();
    if (!C.swOn) return;
    const R r = r2 * ir; if (r <= C.rsw) return;
    const R x = (r - C.rsw) * C.invSw, S = R(1) + x * x * x * (R(-10) + x * (R(15) - R(6) * x)),
            dS = x * x * (R(-30) + x * (R(60) - R(30) * x)) * C.invSw;
    frlj = frlj * S - elj * dS * ir; elj *= S;
}

template <int N> __device__ __forceinline__ float horner(const float* c, float u) {
    float s = c[N - 1];
#pragma unroll
    for (int j = N - 2; j >= 0; j--) s = fmaf(s, u, c[j]);
    return s;
}
// OpenMM's switching function on a pair's LJ (NonbondedForce.setUseSwitchingFunction): past rsw the energy is scaled by
// S = 1 - 10 x^3 + 15 x^4 - 6 x^5, x = (r - rsw) / (rc - rsw), and the force over r becomes fr S - E S' / r. ir = 1/r.
__device__ __forceinline__ void ljSwitch(float r2, float ir, float& elj, float& frlj) {
    if (!PC.swOn) return;
    const float r = r2 * ir; if (r <= PC.rsw) return;
    const float x = (r - PC.rsw) * PC.invSw, S = 1.f + x * x * x * (-10.f + x * (15.f - 6.f * x)),
                dS = x * x * (-30.f + x * (60.f - 30.f * x)) * PC.invSw;
    frlj = frlj * S - elj * dS * ir; elj *= S;
}
// Nearest image along one axis of a rectangular box.
__device__ __forceinline__ float wrap(float d, int k) { return d - PC.L[k] * rintf(d * PC.invL[k]); }
// A displacement's nearest image as OpenMM takes it in a reduced triclinic box: by c along z, then b along y, then a
// along x. Each lattice vector's last nonzero component is its own, so each step settles one axis. Works for any box.
__device__ __forceinline__ void wrap3(float& dx, float& dy, float& dz) {
    float s = rintf(dz * PC.invL[2]); dz -= s * PC.L[2]; dy -= s * PC.cy; dx -= s * PC.cx;
    s = rintf(dy * PC.invL[1]); dy -= s * PC.L[1]; dx -= s * PC.bx;
    s = rintf(dx * PC.invL[0]); dx -= s * PC.L[0];
}
// A position's fractional coordinates (r = f_x a + f_y b + f_z c).
__device__ __forceinline__ float3 fractional(float x, float y, float z) {
    return make_float3(x * PC.invL[0] + y * PC.m10 + z * PC.m20, y * PC.invL[1] + z * PC.m21, z * PC.invL[2]);
}
// The lattice vector i a + j b + k c.
__device__ __forceinline__ float3 lattice(float i, float j, float k) {
    return make_float3(i * PC.L[0] + j * PC.bx + k * PC.cx, j * PC.L[1] + k * PC.cy, k * PC.L[2]);
}

// Adds a force straight into OpenMM's force buffer: 32.32 fixed point, with the x, y and z blocks pad apart, at
// OpenMM's atom index k. Used by the all-pairs path, which has no sorted slots to gather from afterwards.
__device__ __forceinline__ void addFixed(unsigned long long* out, int k, int pad, double x, double y, double z) {
    atomicAdd(out + k, (unsigned long long)__double2ll_rn(x * 4294967296.0));
    atomicAdd(out + k + pad, (unsigned long long)__double2ll_rn(y * 4294967296.0));
    atomicAdd(out + k + 2 * pad, (unsigned long long)__double2ll_rn(z * 4294967296.0));
}
// map: a system atom's OpenMM index (identity if null).
struct FixedOut { unsigned long long* f = nullptr; const int* map = nullptr; int pad = 0; };

// Exceptions: each adds its own Coulomb (full 1/r) and LJ. With a mesh it also subtracts the mesh's long-range share of
// the pair, qi qj g(s)/r = qi qj Pg(u)/rc (all of qi qj/r past the cutoff). Everything is evaluated at one displacement,
// as OpenMM does: the nearest image with excPBC, else the atoms' own positions (spos + img L, OpenMM's default).
// Indices are original atom numbers; forces land in sorted order through inv. With LJPME (sc6 holds each slot's c),
// the dispersion mesh's share c_i c_j g(beta r)/r^6 is given back the same way, using the polynomial inside the cutoff
// and the exact function beyond it (beta = ljBeta).
template <class R = float>
__global__ void exceptionForces(int nexc, const int* ei, const int* ej, const float4* eprm, const int* inv,
    const typename V4<R>::t* spos, const int4* img, typename V4<R>::t* force, double* energy,
    const float* sc6 = nullptr, float ljBeta = 0.f, FixedOut fo = FixedOut{}) {
    const auto& C = Cst<R>::c(); constexpr int NG = Cst<R>::NG, N6 = Cst<R>::N6;
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    R en = 0;
    if (e < nexc) {
        int a = inv[ei[e]], b = inv[ej[e]];
        const auto pa = spos[a], pb = spos[b]; const float4 pr = eprm[e];   // pr: chargeProd, sigma, epsilon
        R dx = pa.x - pb.x, dy = pa.y - pb.y, dz = pa.z - pb.z;
        if (C.excPBC) wrap3T<R>(dx, dy, dz);
        else {
            const int4 ia = img[a], ib = img[b];
            R tx, ty, tz;
            latticeT<R>(R(ia.x - ib.x), R(ia.y - ib.y), R(ia.z - ib.z), tx, ty, tz);
            dx += tx;
            dy += ty;
            dz += tz;
        }
        // Two atoms on one point contribute nothing (avoids 0 * inf).
        const R r2 = dx * dx + dy * dy + dz * dz, ir = r2 > R(0) ? rsq<R>(r2) : R(0), ir2 = ir * ir;
        const R qe = C.k_coul * R(pr.x);
        R fr = qe * ir * ir2, ee = qe * ir;
        if (pr.z != 0.f) {
            const R sg = R(pr.y), sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
            ee += R(4) * R(pr.z) * (sr6 * sr6 - sr6); fr += R(24) * R(pr.z) * (R(2) * sr6 * sr6 - sr6) * ir2;
        }
        if (C.meshOn) {
            const R qm = C.k_coul * R(pa.w) * R(pb.w);
            if (r2 < C.rc2) {
                const R u = r2 * C.inv_rc2;
                // -d/dr(-qm Pg/rc) = +qm 2r Pg'/rc^3
                R pgRc, dps; splitAt<NG>(C, r2, ir, u, pgRc, dps);
                ee -= qm * pgRc; fr += qm * dps;
            } else if (C.pmeA > 0) {   // OpenMM PME: erf at any distance, as its exclusion term
                R pgRc, dps; erfSplit<R>(R(C.pmeA), R(C.pmeG), r2, ir, pgRc, dps);
                ee -= qm * pgRc; fr += qm * dps;
            } else { ee -= qm * ir; fr -= qm * ir * ir2; }   // past the cutoff g = 1: the mesh holds all of qm/r
        }
        if (sc6) {   // LJPME: give back the dispersion mesh's share of the pair
            const R c6 = R(sc6[a]) * R(sc6[b]);
            if (c6 != R(0)) {
                if (r2 < C.rc2) {
                    const R u = r2 * C.inv_rc2;
                    ee += c6 * hornerT<N6>(C.p6, u);
                    fr += c6 * hornerT<N6 - 1>(C.dp6s, u);
                } else {   // g/r^6, g = 1 - e^-x (1 + x + x^2/2), x = (beta r)^2: no cancellation this far out
                    const R x = R(ljBeta) * R(ljBeta) * r2, ex = exp(-x), ir6 = ir2 * ir2 * ir2,
                            g = R(1) - ex * (R(1) + x + R(0.5) * x * x);
                    // -d/dr(g/r^6)/r = (6 g - x^3 e^-x) / r^8
                    ee += c6 * g * ir6; fr += c6 * ir6 * ir2 * (R(6) * g - ex * x * x * x);
                }
            }
        }
        const R fx = fr * dx, fy = fr * dy, fz = fr * dz;
        en = ee;
        if (fo.f) {
            addFixed(fo.f, fo.map ? fo.map[ei[e]] : ei[e], fo.pad, fx, fy, fz);
            addFixed(fo.f, fo.map ? fo.map[ej[e]] : ej[e], fo.pad, -fx, -fy, -fz);
        } else {
            atomicAdd(&force[a].x, fx); atomicAdd(&force[a].y, fy); atomicAdd(&force[a].z, fz);
            atomicAdd(&force[b].x, -fx); atomicAdd(&force[b].y, -fy); atomicAdd(&force[b].z, -fz);
        }
    }
    if (energy) {
        double ed = en;
        for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, ed);
    }
}

}  // namespace omm
