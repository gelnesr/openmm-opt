// Fused integration step (stepUnits) for OpenMM's LangevinMiddleIntegrator, plus a Nose-Hoover two-pass variant.
// Positions and velocities are double; forces float (or double in the D kernels). Constraints per unit: SETTLE for
// water (Miyamoto & Kollman 1992), SHAKE for a star of up to 3 bonds, velocities solved exactly.
// Noise: stateless Philox-4x32-10 on (seed, atom, step), so a captured graph replays correctly.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace omm {

// water: atom[0] is O, atom[1..2] H, dOH and dHH its distances (SETTLE); otherwise SHAKE.
// d2 is double: a float target limits SHAKE to ~3e-8 relative accuracy.
struct Cluster { int atom[4]; int na, nc; int ca[3], cb[3]; double d2[3]; int water; double dOH, dHH; };

__device__ __forceinline__ uint4 philox(uint4 ctr, uint2 key) {
#pragma unroll
    for (int r = 0; r < 10; r++) {
        unsigned long long p0 = (unsigned long long)0xD2511F53u * ctr.x, p1 = (unsigned long long)0xCD9E8D57u * ctr.z;
        uint4 n = make_uint4(
            (unsigned)(p1 >> 32) ^ ctr.y ^ key.x, (unsigned)p1, (unsigned)(p0 >> 32) ^ ctr.w ^ key.y, (unsigned)p0);
        ctr = n; key.x += 0x9E3779B9u; key.y += 0xBB67AE85u;
    }
    return ctr;
}
// Three standard normals by Box-Muller in single precision (double log/sin would dominate the step kernel).
__device__ __forceinline__ double3 gauss3(unsigned seed, int atom, unsigned long long step) {
    uint4 r = philox(
        make_uint4((unsigned)atom, (unsigned)step, (unsigned)(step >> 32), 0x6f6d6du), make_uint2(seed, 0x5eedu));
    const float s = 2.3283064365386963e-10f;    // 2^-32
    float u1 = (r.x + 0.5f) * s, u2 = (r.y + 0.5f) * s, u3 = (r.z + 0.5f) * s, u4 = (r.w + 0.5f) * s;
    float m1 = sqrtf(-2.f * __logf(u1)), m2 = sqrtf(-2.f * __logf(u3)), s1, c1, s2, c2;
    sincospif(2.f * u2, &s1, &c1); sincospif(2.f * u4, &s2, &c2);
    return make_double3(m1 * c1, m1 * s1, m2 * c2);
}

// off: a triclinic box's b_x, c_x, c_y.
// a = exp(-gamma dt); bn = sqrt(kT (1 - a^2)), the noise scale before an atom's sqrt(1/m).
struct IntegratorConsts {
    double dt, inv_dt, a, kT, L[3], invL[3]; unsigned seed; float tol; double off[3]; double bn;
};
__constant__ IntegratorConsts IC;

// A displacement's nearest image by OpenMM's z, then y, then x reduction (triclinic).
__device__ __forceinline__ double3 wrapv(double x, double y, double z) {
    double s = rint(z * IC.invL[2]); z -= s * IC.L[2]; y -= s * IC.off[2]; x -= s * IC.off[1];
    s = rint(y * IC.invL[1]); y -= s * IC.L[1]; x -= s * IC.off[0];
    return make_double3(x - IC.L[0] * rint(x * IC.invL[0]), y, z);
}

// SETTLE (GROMACS's csettle) on a water's registers (stepUnits): x0 the old positions, w the inverse masses, xq in/out.
__device__ void settleLocal(const Cluster& C, const double3* x0, const double* w, double3* xq) {
    const double mO = 1 / w[0], mH = 1 / w[1], M = mO + 2 * mH;
    const double rc = 0.5 * C.dHH, h = sqrt(C.dOH * C.dOH - rc * rc), ra = 2 * mH * h / M, rb = h - ra;
    auto sub = [](double3 p, double3 q) { return make_double3(p.x - q.x, p.y - q.y, p.z - q.z); };
    auto add = [](double3 p, double3 q) { return make_double3(p.x + q.x, p.y + q.y, p.z + q.z); };
    auto crs = [](double3 p, double3 q) {
        return make_double3(p.y * q.z - p.z * q.y, p.z * q.x - p.x * q.z, p.x * q.y - p.y * q.x);
    };
    auto dt3 = [](double3 p, double3 q) { return p.x * q.x + p.y * q.y + p.z * q.z; };
    auto nrm = [&](double3 p) { double l = rsqrt(dt3(p, p)); return make_double3(p.x * l, p.y * l, p.z * l); };
    auto wr = [](double3 p) { return wrapv(p.x, p.y, p.z); };
    double3 b0 = wr(sub(x0[1], x0[0])), c0 = wr(sub(x0[2], x0[0]));
    double3 A1 = xq[0], b1 = wr(sub(xq[1], A1)), c1 = wr(sub(xq[2], A1));
    // the hydrogens' periodic image shifts, so a water split by the box stays split the same way
    const double3 sB = sub(sub(xq[1], A1), b1), sC = sub(sub(xq[2], A1), c1);
    double3 com = make_double3((mH * (b1.x + c1.x)) / M, (mH * (b1.y + c1.y)) / M, (mH * (b1.z + c1.z)) / M);
    double3 a1 = make_double3(-com.x, -com.y, -com.z), bb1 = sub(b1, com), cc1 = sub(c1, com);
    double3 ez = nrm(crs(b0, c0)), ex = nrm(crs(a1, ez)), ey = crs(ez, ex);
    double xb0d = dt3(ex, b0), yb0d = dt3(ey, b0), xc0d = dt3(ex, c0), yc0d = dt3(ey, c0);
    double za1d = dt3(ez, a1), xb1d = dt3(ex, bb1), yb1d = dt3(ey, bb1), zb1d = dt3(ez, bb1), xc1d = dt3(ex, cc1),
           yc1d = dt3(ey, cc1), zc1d = dt3(ez, cc1);
    double sinphi = za1d / ra, cosphi = sqrt(fmax(0.0, 1 - sinphi * sinphi));
    double sinpsi = (zb1d - zc1d) / (2 * rc * cosphi), cospsi = sqrt(fmax(0.0, 1 - sinpsi * sinpsi));
    double ya2d = ra * cosphi, xb2d = -rc * cospsi, t1 = -rb * cosphi, t2 = rc * sinpsi * sinphi;
    double yb2d = t1 - t2, yc2d = t1 + t2;
    double alpha = xb2d * (xb0d - xc0d) + yb0d * yb2d + yc0d * yc2d;
    double beta = xb2d * (yc0d - yb0d) + xb0d * yb2d + xc0d * yc2d;
    double gamma = xb0d * yb1d - xb1d * yb0d + xc0d * yc1d - xc1d * yc0d;
    double al2be2 = alpha * alpha + beta * beta;
    double sintheta = (alpha * gamma - beta * sqrt(fmax(0.0, al2be2 - gamma * gamma))) / al2be2,
           costheta = sqrt(fmax(0.0, 1 - sintheta * sintheta));
    double xa3d = -ya2d * sintheta, ya3d = ya2d * costheta, za3d = za1d;
    double xb3d = xb2d * costheta - yb2d * sintheta, yb3d = xb2d * sintheta + yb2d * costheta, zb3d = zb1d;
    double xc3d = -xb2d * costheta - yc2d * sintheta, yc3d = -xb2d * sintheta + yc2d * costheta, zc3d = zc1d;
    auto back = [&](double xd, double yd, double zd) {
        return make_double3(A1.x + com.x + ex.x * xd + ey.x * yd + ez.x * zd,
            A1.y + com.y + ex.y * xd + ey.y * yd + ez.y * zd, A1.z + com.z + ex.z * xd + ey.z * yd + ez.z * zd);
    };
    xq[0] = back(xa3d, ya3d, za3d); xq[1] = add(back(xb3d, yb3d, zb3d), sB); xq[2] = add(back(xc3d, yc3d, zc3d), sC);
}

// A unit is a water (O, H, H: SETTLE), a star (centre atom 0 and up to three bonded atoms: SHAKE), or a single atom.
// Per step: v -= P_prev/M (centre-of-mass removal); v += dt f/m; velocity constraints; drift and thermostat; SETTLE or
// SHAKE; v += (x'_c - x'_u)/dt; store x, v and the float copy; sum momentum into P_next; set relist and drift flags.
// The thermostatted v is kept: v = (x' - x)/dt would cool the system to half its temperature.
// All array indices are compile-time constants; runtime indices would push the arrays into local memory.
// shape indexes a small cached table (one entry per water type or star geometry); the kernel is bandwidth-bound.
struct Unit { int atom[4]; int shape; };   // atoms past the unit's count repeat the first: loaded, not used
// m: masses (0 where w is 0); sw: sqrt(w).
struct UnitShape { int na, nc, water; double d2[3]; double dOH, dHH, w[4], m[4], sw[4]; };
struct StepArgs {
    int nunits; const Unit* units; const UnitShape* shapes; double3 *x, *v; const float4 *f, *fslot; const int* slotOf;
    float4* posq;
    const float4* ref;
    float limit2;
    int* moved;
    const double* Pprev;
    double* Pnext;
    double invM;
    const unsigned long long* step;
    const float4* sortRef; unsigned* driftBits;     // the largest drift since the atoms were sorted into columns
    int ovCap;                                      // maximum overflow atoms per step (beyond it: a relist)
    // D kernels: slot forces and positions in double; fD, if set, replaces f.
    const double4* fslotD = nullptr; double4* posqD = nullptr; const double4* fD = nullptr;
    // Nose-Hoover passes (stepUnitsKick, stepUnitsRest): velocity scale and kinetic-energy bins
    const double* nhScale = nullptr; double* keBins = nullptr;
    // Slot of thread t's atom (units[t >> 2].atom[t & 3]), so the slot force load depends on no other load;
    // null means use slotOf[i].
    const int* laneSlot = nullptr;
    // A position that is not finite or farther than sqrt(far2) from the list reference sets *blown and is replaced
    // by the reference position.
    int* blown = nullptr; float far2 = 3e38f;
};
// the bond pairs of a shape: water (0,1) (0,2) (1,2); star (0,1) (0,2) (0,3)
template <bool WATER> __device__ __forceinline__ int pa(int c) { return WATER ? (c == 2 ? 1 : 0) : 0; }
template <bool WATER> __device__ __forceinline__ int pb(int c) { return WATER ? (c == 2 ? 2 : c + 1) : c + 1; }
template <bool WATER, int NC>
__device__ __forceinline__ void velocityConstraints(const double3* x0, double3* v0, const double* w_) {
    // In double: float relative vectors (here and in SETTLE) cause energy drift without a thermostat.
    double3 r[NC]; double rhs[NC], M_[NC][NC], w[4];
#pragma unroll
    for (int a = 0; a < 4; a++) w[a] = w_[a];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const int p = pa<WATER>(c), q = pb<WATER>(c);
        r[c] = wrapv(x0[p].x - x0[q].x, x0[p].y - x0[q].y, x0[p].z - x0[q].z);
        rhs[c] = -(r[c].x * (v0[p].x - v0[q].x) + r[c].y * (v0[p].y - v0[q].y) + r[c].z * (v0[p].z - v0[q].z));
    }
#pragma unroll
    for (int a = 0; a < NC; a++)
#pragma unroll
        for (int b = 0; b < NC; b++) {
            const int pk = pa<WATER>(a), qk = pb<WATER>(a), pl = pa<WATER>(b), ql = pb<WATER>(b);
            const double spk = (pk == pl ? 1 : 0) - (pk == ql ? 1 : 0), sqk = (qk == pl ? 1 : 0) - (qk == ql ? 1 : 0);
            M_[a][b] = (r[a].x * r[b].x + r[a].y * r[b].y + r[a].z * r[b].z) * (w[pk] * spk - w[qk] * sqk);
        }
    double g[NC];
    if (NC == 1) g[0] = rhs[0] / M_[0][0];
    else if (NC == 2) { double d = M_[0][0] * M_[1][1] - M_[0][1] * M_[1][0];
        g[0] = (rhs[0] * M_[1][1] - M_[0][1] * rhs[NC - 1]) / d;
        g[NC - 1] = (M_[0][0] * rhs[NC - 1] - rhs[0] * M_[NC - 1][0]) / d;
    } else {
        const double (*m)[NC] = M_;
        auto det3 = [&](int k) {   // the determinant with column k replaced by rhs
            double a00 = k == 0 ? rhs[0] : m[0][0], a01 = k == 1 ? rhs[0] : m[0][NC > 1 ? 1 : 0],
                   a02 = k == 2 ? rhs[0] : m[0][NC > 2 ? 2 : 0];
            double a10 = k == 0 ? rhs[NC > 1 ? 1 : 0] : m[NC > 1 ? 1 : 0][0],
                   a11 = k == 1 ? rhs[NC > 1 ? 1 : 0] : m[NC > 1 ? 1 : 0][NC > 1 ? 1 : 0],
                   a12 = k == 2 ? rhs[NC > 1 ? 1 : 0] : m[NC > 1 ? 1 : 0][NC > 2 ? 2 : 0];
            double a20 = k == 0 ? rhs[NC > 2 ? 2 : 0] : m[NC > 2 ? 2 : 0][0],
                   a21 = k == 1 ? rhs[NC > 2 ? 2 : 0] : m[NC > 2 ? 2 : 0][NC > 1 ? 1 : 0],
                   a22 = k == 2 ? rhs[NC > 2 ? 2 : 0] : m[NC > 2 ? 2 : 0][NC > 2 ? 2 : 0];
            return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
        };
        double d = det3(-1);
#pragma unroll
        for (int k = 0; k < NC; k++) g[k] = det3(k) / d;
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const int p = pa<WATER>(c), q = pb<WATER>(c);
        v0[p].x += w[p] * g[c] * r[c].x; v0[p].y += w[p] * g[c] * r[c].y; v0[p].z += w[p] * g[c] * r[c].z;
        v0[q].x -= w[q] * g[c] * r[c].x; v0[q].y -= w[q] * g[c] * r[c].y; v0[q].z -= w[q] * g[c] * r[c].z;
    }
}
// SHAKE on a star of NC bonds (0, k+1)
template <int NC>
__device__ __forceinline__ void shakeStar(const Cluster& C, const double3* x0, const double* w, double3* pr) {
    double3 r0[NC];
#pragma unroll
    for (int k = 0; k < NC; k++) r0[k] = wrapv(x0[0].x - x0[k + 1].x, x0[0].y - x0[k + 1].y, x0[0].z - x0[k + 1].z);
    for (int it = 0; it < 200; it++) {
        bool done = true;
#pragma unroll
        for (int k = 0; k < NC; k++) {
            const double3 rv_ = wrapv(pr[0].x - pr[k + 1].x, pr[0].y - pr[k + 1].y, pr[0].z - pr[k + 1].z);
            double rx = rv_.x, ry = rv_.y, rz = rv_.z;
            double diff = C.d2[k] - (rx * rx + ry * ry + rz * rz);
            if (fabs(diff) > 2.0 * IC.tol * C.d2[k]) done = false;
            double g = diff / (2.0 * (rx * r0[k].x + ry * r0[k].y + rz * r0[k].z) * (w[0] + w[k + 1]));
            pr[0].x += g * w[0] * r0[k].x; pr[0].y += g * w[0] * r0[k].y; pr[0].z += g * w[0] * r0[k].z;
            pr[k + 1].x -= g * w[k + 1] * r0[k].x;
            pr[k + 1].y -= g * w[k + 1] * r0[k].y;
            pr[k + 1].z -= g * w[k + 1] * r0[k].z;
        }
        if (done) break;
    }
}
// PH 0: the whole Langevin step. Nose-Hoover runs two passes with the chain between them: PH 1 kicks, constrains and
// sums kinetic energy into keBins; PH 2 does the rest, scaling v by *nhScale instead of friction and noise.
// With L = 4, lane a of a unit handles atom a and the lanes share positions and velocities by shuffles, each running
// the same constraint solve; this hides latency better than one thread per unit.
__device__ __forceinline__ double3 shfl3(double3 p, int src) {
    return make_double3(
        __shfl_sync(0xffffffffu, p.x, src), __shfl_sync(0xffffffffu, p.y, src), __shfl_sync(0xffffffffu, p.z, src));
}
__device__ __forceinline__ double3 pick4(const double3* p, int a) {   // p[a] without a local-memory index
    double3 r = p[0];
#pragma unroll
    for (int k = 1; k < 4; k++) if (a == k) r = p[k];
    return r;
}
// L = 1 (see stepLanes): one thread handles all four atoms. Per-atom arithmetic is identical; only the order of the
// momentum and kinetic-energy sums differs.
template <int PH, bool DBL = false, int L = 4>
__device__ __forceinline__ void stepUnitsBody(StepArgs& A) {
    constexpr int NA = L == 4 ? 1 : 4;   // atoms per thread
    const int t = blockIdx.x * blockDim.x + threadIdx.x, u = L == 4 ? t >> 2 : t, a0 = L == 4 ? t & 3 : 0,
              g0 = (threadIdx.x & 31) & ~3;
    // a unit's four lanes agree; lanes past the last unit load the last one and store nothing
    const bool live = u < A.nunits;
    double px = 0, py = 0, pz = 0, ke = 0; bool mv = false; float drift = 0.f;
    const Unit* up = A.units + (live ? u : A.nunits - 1);
    const UnitShape S = A.shapes[up->shape];
    const double cx = A.Pprev[0] * A.invM, cy = A.Pprev[1] * A.invM, cz = A.Pprev[2] * A.invM;
    const unsigned long long st = *A.step;
    int ia[NA]; bool own[NA]; double wa[NA], ma[NA], swa[NA]; double3 x0a[NA], v0a[NA]; float4 r0[NA], r1[NA];
#pragma unroll
    for (int j = 0; j < NA; j++) {
        const int a = a0 + j;
        const int i = up->atom[a];
        ia[j] = i; own[j] = live && a < S.na;
        wa[j] = ma[j] = swa[j] = 0;   // S.w[a] by selects, since a runtime index would put S in local memory
#pragma unroll
        for (int k = 0; k < 4; k++) if (own[j] && a == k) { wa[j] = S.w[k]; ma[j] = S.m[k]; swa[j] = S.sw[k]; }
        x0a[j] = A.x[i]; v0a[j] = A.v[i];
        float4 fg = make_float4(0, 0, 0, 0); int so = 0;
        if (PH != 2) {
            fg = A.f[i];
            so = A.laneSlot ? A.laneSlot[live ? 4 * u + a : 4 * (A.nunits - 1) + a] : A.slotOf[i];
        }
        r0[j] = r1[j] = make_float4(0, 0, 0, 0);
        if (PH != 1 && A.ref) { r0[j] = A.ref[i]; r1[j] = A.sortRef[i]; }   // ref.w is the atom's half skin
        double fd[3] = {0, 0, 0};
        if (PH != 2 && !DBL) { const float4 h = A.fslot[so]; fg.x += h.x; fg.y += h.y; fg.z += h.z; }
        if (PH != 2 && DBL) {
            const double4 h = A.fslotD[so];
            double4 b = make_double4(fg.x, fg.y, fg.z, 0);
            if (A.fD) b = A.fD[i];
            fd[0] = b.x + h.x;
            fd[1] = b.y + h.y;
            fd[2] = b.z + h.z;
        }
        if (!own[j]) x0a[j] = v0a[j] = make_double3(0, 0, 0);
        else if (PH != 2) {
            double3 vv = v0a[j];
            if (wa[j] != 0) { vv.x -= cx; vv.y -= cy; vv.z -= cz; }
            if (DBL) { vv.x += IC.dt * fd[0] * wa[j]; vv.y += IC.dt * fd[1] * wa[j]; vv.z += IC.dt * fd[2] * wa[j]; }
            // w = 0 gives no force
            else { vv.x += IC.dt * fg.x * wa[j]; vv.y += IC.dt * fg.y * wa[j]; vv.z += IC.dt * fg.z * wa[j]; }
            v0a[j] = vv;
        }
    }
    Cluster C; C.na = S.na; C.nc = S.nc; C.water = S.water; C.dOH = S.dOH; C.dHH = S.dHH;
#pragma unroll
    for (int k = 0; k < 3; k++) C.d2[k] = S.d2[k];
    double3 x0[4], v0[4]; double w[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        if (L == 4) { x0[k] = shfl3(x0a[0], g0 + k); v0[k] = shfl3(v0a[0], g0 + k); }
        else { x0[k] = x0a[k % NA]; v0[k] = v0a[k % NA]; }   // L = 1: the thread's own four atoms
        w[k] = live && k < S.na ? S.w[k] : 0;
    }
    if (PH != 2 && live) {
        if (C.water) velocityConstraints<true, 3>(x0, v0, w);
        else if (C.nc == 1) velocityConstraints<false, 1>(x0, v0, w);
        else if (C.nc == 2) velocityConstraints<false, 2>(x0, v0, w);
        else if (C.nc == 3) velocityConstraints<false, 3>(x0, v0, w);
    }
    double3 vm[NA];
#pragma unroll
    for (int j = 0; j < NA; j++) vm[j] = L == 4 ? pick4(v0, a0) : v0[j % 4];
    if (PH == 1) {
#pragma unroll
        for (int j = 0; j < NA; j++) if (own[j]) {
            A.v[ia[j]] = vm[j];
            ke += 0.5 * (vm[j].x * vm[j].x + vm[j].y * vm[j].y + vm[j].z * vm[j].z) * ma[j];   // m is 0 where w is 0
        }
        for (int o = 16; o; o >>= 1) ke += __shfl_xor_sync(0xffffffffu, ke, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(A.keBins + ((t >> 5) & (PBINS - 1)), ke);
        return;
    }
    const double hdt = 0.5 * IC.dt;
    double3 xpa[NA], vq[NA];
#pragma unroll
    for (int j = 0; j < NA; j++) {
        xpa[j] = vq[j] = make_double3(0, 0, 0);
        if (own[j]) {   // drift and thermostat
            double3 p = x0a[j], vv = vm[j];
            if (wa[j] != 0) {
                p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
                if (PH == 2) { const double sc = *A.nhScale; vv.x *= sc; vv.y *= sc; vv.z *= sc; }
                else {
                double3 gn = gauss3(IC.seed, ia[j], st);
                const double b = IC.bn * swa[j];
                vv.x = IC.a * vv.x + b * gn.x; vv.y = IC.a * vv.y + b * gn.y; vv.z = IC.a * vv.z + b * gn.z;
                }
                p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
            }
            // The velocity correction (xp - xu)/dt: subtract xu/dt now, add xp/dt after the constraints.
            xpa[j] = p; vq[j] = make_double3(vv.x - p.x * IC.inv_dt, vv.y - p.y * IC.inv_dt, vv.z - p.z * IC.inv_dt);
        }
    }
    double3 xp[4];
#pragma unroll
    for (int k = 0; k < 4; k++) xp[k] = L == 4 ? shfl3(xpa[0], g0 + k) : xpa[k % NA];
    if (live) {
        if (C.water) settleLocal(C, x0, w, xp);
        else if (C.nc == 1) shakeStar<1>(C, x0, w, xp);
        else if (C.nc == 2) shakeStar<2>(C, x0, w, xp);
        else if (C.nc == 3) shakeStar<3>(C, x0, w, xp);
    }
#pragma unroll
    for (int j = 0; j < NA; j++) {
        if (!own[j]) continue;
        const int i = ia[j];
        const double3 xq = L == 4 ? pick4(xp, a0) : xp[j % 4];
        const double3 vv =
            make_double3(vq[j].x + xq.x * IC.inv_dt, vq[j].y + xq.y * IC.inv_dt, vq[j].z + xq.z * IC.inv_dt);
        A.x[i] = xq; A.v[i] = vv;
        float3 pf = make_float3((float)xq.x, (float)xq.y, (float)xq.z);
        float4* q4 = A.posq + i; q4->x = pf.x; q4->y = pf.y; q4->z = pf.z;
        if (DBL) { double4* qd = A.posqD + i; qd->x = xq.x; qd->y = xq.y; qd->z = xq.z; }
        const double m = ma[j]; px += m * vv.x; py += m * vv.y; pz += m * vv.z;
        if (A.ref) {   // pair-list bookkeeping; none in the sorted layout
            float dx = pf.x - r0[j].x, dy = pf.y - r0[j].y, dz = pf.z - r0[j].z;
            // a blown run: a NaN or a far position would index past the engine's arrays
            if (!(dx * dx + dy * dy + dz * dz < A.far2)) {
                markBlown(A.blown, i, pf.x, pf.y, pf.z, r0[j].x, r0[j].y, r0[j].z);
                pf = make_float3(r0[j].x, r0[j].y, r0[j].z);
                q4->x = pf.x;
                q4->y = pf.y;
                q4->z = pf.z;
                dx = dy = dz = 0.f;
                if (DBL) { double4* qd = A.posqD + i; qd->x = pf.x; qd->y = pf.y; qd->z = pf.z; }
            }
            // past its half skin: an overflow atom next step (moved[1] counts them, listed from moved[2])
            if (dx * dx + dy * dy + dz * dz > r0[j].w * r0[j].w) {
                const int k = atomicAdd(A.moved + 1, 1);             // or a relist beyond ovCap
                if (k < A.ovCap) A.moved[2 + k] = i; else mv = true;
            }
            const float ex = pf.x - r1[j].x, ey = pf.y - r1[j].y, ez = pf.z - r1[j].z;
            drift = fmaxf(drift, ex * ex + ey * ey + ez * ez);
        }
    }
    for (int o = 16; o; o >>= 1) {
        px += __shfl_xor_sync(0xffffffffu, px, o);
        py += __shfl_xor_sync(0xffffffffu, py, o);
        pz += __shfl_xor_sync(0xffffffffu, pz, o);
    }
    // into one of PBINS bins, to avoid every warp contending on the same three addresses
    if ((threadIdx.x & 31) == 0) {
        double* q = A.Pnext + 4 * ((t >> 5) & (PBINS - 1));
        atomicAdd(q, px);
        atomicAdd(q + 1, py);
        atomicAdd(q + 2, pz);
    }
    if (__any_sync(0xffffffffu, mv) && (threadIdx.x & 31) == 0) atomicOr(A.moved, 1);
    for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
    if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
}
template <int L = 4> __global__ void stepUnits(StepArgs A) { stepUnitsBody<0, false, L>(A); }
template <int L = 4> __global__ void stepUnitsKick(StepArgs A) { stepUnitsBody<1, false, L>(A); }
template <int L = 4> __global__ void stepUnitsRest(StepArgs A) { stepUnitsBody<2, false, L>(A); }
template <int L = 4> __global__ void stepUnitsD(StepArgs A) { stepUnitsBody<0, true, L>(A); }
template <int L = 4> __global__ void stepUnitsKickD(StepArgs A) { stepUnitsBody<1, true, L>(A); }
template <int L = 4> __global__ void stepUnitsRestD(StepArgs A) { stepUnitsBody<2, true, L>(A); }
// Lanes per unit: 4 when the 4-lane grid fits in one wave of resident threads (perSM per SM), else 1.
inline int stepLanes(int nunits, int nSM, int perSM) { return 4LL * nunits <= (long long)perSM * nSM ? 4 : 1; }


}  // namespace omm
