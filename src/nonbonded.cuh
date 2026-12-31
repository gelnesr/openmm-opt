// The nonbonded force: the pair list (pairlist.cuh), the pair and exception kernels (shortrange.cuh) and the prolate
// mesh (mesh.cuh) as one object a driver owns. Host side holds the parameters, device buffers and cuFFT plans.
//
// Atom order: atoms keep their system order everywhere outside this object. Inside, they live in SLOTS (the column
// layout) set at each rebuild. gather() copies the system-order positions into the slots each step, minus the periodic
// image fixed at the rebuild, so a slot's position is continuous between rebuilds and the list's image codes stay valid
// until an atom has moved half the skin (checked by displacement()). forces() writes slot-order forces; addForces()
// adds them into a system-order array.
#pragma once
#include "prolate.h"
#include "system.h"
#include "shortrange.cuh"
#include "pairlist.cuh"
#include "mesh.cuh"
#include "sorted.cuh"
#include "allpairs.cuh"
constexpr int SPREAD_CG = 1;   // columns per side of a spread tile
#include <cub/cub.cuh>
#include <cufft.h>
#include <cuda.h>
#include <vector>
#include <cstdlib>
#include <string>
#include <memory>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <cstdio>
#include <cstdarg>
#include <stdexcept>

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) omm::fail("%s:%d %s: %s", __FILE__, __LINE__, #x, cudaGetErrorString(e_));              \
    } while (0)

namespace omm {

// Engine errors (a limit exceeded, a failed CUDA call) are thrown as exceptions; the OpenMM plugin rethrows them as
// OpenMM exceptions.
[[noreturn]] inline void fail(const char* fmt, ...) {
    char b[1024]; va_list a; va_start(a, fmt); vsnprintf(b, sizeof b, fmt, a); va_end(a); throw std::runtime_error(b);
}

constexpr int PBINS = 256;   // momentum bins (integrate.cuh)
// Records a blown run (a non-finite position, or one half a box from its list reference). blown[0] is set and the first
// atom to set it is kept for the error message (Nonbonded::checkFlags): blown[1] is its system index and blown[2..7]
// its position and reference, as floats.
constexpr int BLOWN_INTS = 8;
__device__ __forceinline__ void markBlown(
    int* blown, int atom, float x, float y, float z, float rx, float ry, float rz) {
    if (!blown || atomicCAS(blown, 0, 1) != 0) return;
    blown[1] = atom;
    float* f = (float*)(blown + 2);
    f[0] = x; f[1] = y; f[2] = z; f[3] = rx; f[4] = ry; f[5] = rz;
}

// The step's bookkeeping, done by one thread. clear holds the relist flag and the overflow count.
struct StepStart {
    int* clear;
    unsigned long long* step;
    double* Ptot;
    int* work = nullptr;
    double* Pbins = nullptr;
    int* work2 = nullptr;
    int cmFreq = 1;
};
// Per step: copies the system-order positions into the slots minus the image fixed at the rebuild, and zeroes the slot
// forces, a system-order force array and the mesh, all in one kernel.
__global__ void gatherSlots(int nslots, const int* slotAtom, const int4* img, const float4* posq, float4* spos,
                            float4* fslot, int n, float4* f, int ngrid, float* grid, StepStart ss) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    // The last block does the step's bookkeeping and momentum sum. It is launched one block past those needed for the
    // slots, mesh and forces, so it runs beside them instead of delaying a block's own slots.
    const bool book = blockIdx.x == gridDim.x - 1;
    unsigned long long step0 = 0;   // step count before this step; thread 0 of the last block adds 1
    if (book && threadIdx.x == 0) {
        if (ss.work) ss.work[0] = ss.work[1] = 0;   // the list kernels' group counters, for a relist this step
        if (ss.work2) ss.work2[0] = ss.work2[1] = ss.work2[2] = 0;   // the caller's own counters (bonded kernels)
        if (ss.step) { ss.clear[0] = ss.clear[1] = 0; step0 = *ss.step; *ss.step = step0 + 1; }
    }
    if (ss.Pbins && book) {   // last step's momentum: bins summed (one thread per bin) and zeroed for this step
        __shared__ double sh[8][3];
        double3 b = make_double3(0, 0, 0);
        if (threadIdx.x < PBINS) {
            double* q = ss.Pbins + 4 * threadIdx.x;
            b = make_double3(q[0], q[1], q[2]);
            q[0] = q[1] = q[2] = 0;
        }
        for (int o = 16; o; o >>= 1) {
            b.x += __shfl_xor_sync(0xffffffffu, b.x, o);
            b.y += __shfl_xor_sync(0xffffffffu, b.y, o);
            b.z += __shfl_xor_sync(0xffffffffu, b.z, o);
        }
        if ((threadIdx.x & 31) == 0) {
            sh[threadIdx.x >> 5][0] = b.x;
            sh[threadIdx.x >> 5][1] = b.y;
            sh[threadIdx.x >> 5][2] = b.z;
        }
        __syncthreads();
        if (threadIdx.x == 0)
            for (int k = 0; k < 3; k++) {
                double t = 0;
                for (int w = 0; w < 8; w++) t += sh[w][k];
                ss.Ptot[k] = t;
            }
        // cmFreq: momentum is removed only on steps whose count is a multiple of it (OpenMM CMMotionRemover's frequency).
        if (threadIdx.x == 0 && ss.cmFreq > 1 && ss.step && step0 % ss.cmFreq != 0)
            ss.Ptot[0] = ss.Ptot[1] = ss.Ptot[2] = 0;
    }
    if (s < n && f) f[s] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (s < ngrid && grid) grid[s] = 0.f;
    if (s >= nslots) return;
    if (fslot) fslot[s] = make_float4(0.f, 0.f, 0.f, 0.f);
    int a = slotAtom[s]; if (a < 0) return;
    float4 p = posq[a]; int4 m = img[s]; const float3 t = lattice(m.x, m.y, m.z);
    spos[s] = make_float4(p.x - t.x, p.y - t.y, p.z - t.z, p.w);
}
// Double precision: copies the positions into the slots in double (posqD is the caller's, in system order) and zeroes
// the slot forces.
__global__ void gatherD(
    int nslots, const int* slotAtom, const int4* img, const double4* posqD, double4* sposD, double4* fslotD) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    fslotD[s] = make_double4(0, 0, 0, 0);
    const int a = slotAtom[s]; if (a < 0) return;
    const double4 p = posqD[a]; const int4 m = img[s]; double tx, ty, tz; latticeT<double>(m.x, m.y, m.z, tx, ty, tz);
    sposD[s] = make_double4(p.x - tx, p.y - ty, p.z - tz, p.w);
}
// Records each atom's reference position. With hs, the atom's half skin goes into ref.w, so a kernel that checks an atom
// against its reference finds it there.
__global__ void recordRef(
    int n, const float4* posq, float4* ref, const int* when, unsigned* zero, const float* hs = nullptr) {
    if (when && !*when) return;
    int a = blockIdx.x * blockDim.x + threadIdx.x; if (a < n) { float4 p = posq[a]; if (hs) p.w = hs[a]; ref[a] = p; }
    if (a == 0 && zero) *zero = 0;
}
// imax receives the largest |m_y| and |m_z| over the images. A pair's slots across the box differ by these multiples of b
// and c, which a flexible barostat's shear moves (see the bound in OmmBarostat.cuh).
__global__ void recordImages(int nslots, const int* slotAtom, const float4* posq, int4* img, float4* ref,
    const int* when = nullptr, const float* hs = nullptr, int* imax = nullptr) {
    if (when && !*when) return;
    const int s = blockIdx.x * blockDim.x + threadIdx.x; int v = 0;
    const int a = s < nslots ? slotAtom[s] : -1;
    if (a >= 0) {
        float4 p = posq[a]; const float3 f = fractional(p.x, p.y, p.z);
        const int4 m = make_int4((int)floorf(f.x), (int)floorf(f.y), (int)floorf(f.z), 0);
        img[s] = m; v = max(abs(m.y), abs(m.z));
        if (hs) p.w = hs[a];
        ref[a] = p;
    }
    if (imax) {
        for (int o = 16; o; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
        if ((threadIdx.x & 31) == 0 && v > 0) atomicMax(imax, v);
    }
}
// Copies new LJ parameters into the slots' copy (laid out by placeSlots at a rebuild), keeping its sign bit, which marks
// the overflow path.
__global__ void slotLJ(int n, const int* inv, const float2* lj, float2* slj) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n) return;
    float2* p = slj + inv[a]; const float2 v = lj[a];
    p->x = __uint_as_float(__float_as_uint(v.x) | (__float_as_uint(p->x) & 0x80000000u)); p->y = v.y;
}
// Sets flag if any atom has moved more than sqrt(limit2) since the rebuild, meaning the list is stale.
__global__ void displacementCheck(int n, const float4* posq, const float4* ref, float limit2, int* flag) {
    int a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n) return;
    float4 p = posq[a], r = ref[a];
    float dx = p.x - r.x, dy = p.y - r.y, dz = p.z - r.z;
    if (dx * dx + dy * dy + dz * dz > limit2) atomicOr(flag, 1);
}
__global__ void addSlotForces(int nslots, const int* slotAtom, const float4* fslot, float4* f) {
    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    int a = slotAtom[s]; if (a < 0) return;
    float4 g = fslot[s], h = f[a];
    f[a] = make_float4(h.x + g.x, h.y + g.y, h.z + g.z, 0.f);
}

struct NonbondedParams {
    double c = 9.99;   // prolate split shape parameter c
    int degree = 7;       // Pg's degree (must be NPG - 1)
    double skin = 0.05;   // list skin in nm past the cutoff between two heavy atoms
    // Skin between two hydrogens; a pair takes the mean of its atoms' skins. Hydrogens move about 3.5x as fast as heavy
    // atoms, and an atom triggers a rebuild at half its own skin.
    double skinH = 0.15;

    double colw = 0.45;   // column width, nm
    int P = 5;   // window points per dimension (5 or 6)
    double c1 = 12.0;   // window shape parameter c1
    // Mesh points along each axis; 0 means ceil(c L_k / (pi rc)) per axis, rounded up to a 2,3,5,7-smooth size.
    int nf = 0;
    bool sorted = false;   // no pair list: columns are re-sorted every step and pairs found from them (sorted.cuh)
    double switchDist = -1;   // OpenMM's LJ switching function starts here (nm); negative means none
    // No mesh: the Coulomb uses OpenMM's reaction field (CutoffPeriodic).
    bool reactionField = false; double rfDielectric = 78.3;
    bool excPBC = true;   // exceptions' own terms at the nearest image (OpenMM's default is false)
    // Every pair, no cutoff, no images (OpenMM's NoCutoff; allpairs.cuh): no list, no mesh, no box.
    bool allPairs = false;
    // All pairs within the cutoff with the reaction field (a small CutoffNonPeriodic system, no list).
    bool allPairsCut = false;
    // Double-precision force arithmetic (positions, pairs, exceptions, mesh); the list stays in float.
    bool dbl = false;
    // OpenMM's LJPME: dispersion long range on a second mesh, with Ewald's split at beta (1/nm).
    bool ljpme = false; double ljBeta = 0;
    // Energy shift C6 g(beta rc)/rc^6 (OpenMM's at a given beta); otherwise C6/rc^6 (its limit).
    bool ljShiftAtBeta = false;
    // Coulomb real-space cutoff (nm) when shorter than the force's cutoff: the split and mesh are sized for it while LJ
    // keeps the force's cutoff. 0 means one cutoff. Used only where splitApplies; the plugin chooses it, and a mesh that
    // holds the accuracy, from the system.
    double rcC = 0;
    // With rcC, the list's reach depends on the pair (PC.dR): a pair reaches the LJ cutoff only if both atoms have LJ
    // (epsilon nonzero, or an offset that may make it so: Nonbonded::ljSticky), otherwise rcC. Off when anything else
    // reads the list for its own pairs (e.g. a CustomNonbondedForce); the plugin decides.
    bool roles = false;
    // A non-periodic system (CutoffNonPeriodic) placed in an internal box that no image comes within the cutoff of.
    // The caller sets fallback (device) for an evaluation whose atoms have spread past that box; the pairs then come
    // from allPairForces using sysPos (the system-order positions).
    bool internalBox = false;
    // OpenMM's PME instead of the prolate split: Ewald's Gaussian split at alpha (1/nm), the order-5 B-spline window and
    // a mesh of pmeN points per axis, giving the same sum as OpenMM's PME kernel. The plugin derives the parameters as
    // OpenMM does (NonbondedForceImpl::calcPMEParameters and the platform's legal FFT sizes). Requires P = 5, one cutoff
    // and no LJPME.
    bool pme = false; double pmeAlpha = 0; int pmeN[3] = {0, 0, 0};
};
// The Coulomb cutoff may be shorter than the LJ cutoff only when a mesh holds the rest of the Coulomb (not a reaction
// field or no cutoff), LJPME's split is not tied to it, the layout has a pair list, and the engine is in float.
inline bool splitApplies(const NonbondedParams& p) {
    return p.rcC > 0 && !p.reactionField && !p.allPairs && !p.allPairsCut && !p.ljpme && !p.sorted && !p.internalBox &&
        !p.dbl && !p.pme;
}

// A box held on the device: B is the diagonal (a_x, b_y, c_z) then the off-diagonal (b_x, c_x, c_y). Used for barostat
// moves inside a graph, where the host's values are those at capture. Returns the fractional transform M (lower
// triangular: M00 = 1/ax; M10, M11; M20, M21, M22) and the inverse volume.
__device__ __forceinline__ void boxTransform(
    const double* B, double& M00, double& M10, double& M11, double& M20, double& M21, double& M22, double& invV) {
    M00 = 1 / B[0]; M11 = 1 / B[1]; M22 = 1 / B[2];
    M10 = -B[3] / (B[0] * B[1]); M20 = (B[3] * B[5] - B[1] * B[4]) / (B[0] * B[1] * B[2]); M21 = -B[5] / (B[1] * B[2]);
    invV = 1 / (B[0] * B[1] * B[2]);
}
// A rectangular box's influence function is even in each mesh frequency (as are |k| and the window's transform), so only
// a quarter of the wavevectors are computed (x and y up to half their counts) and each is written to its mirrors.
template <class T>
__device__ __forceinline__ void influenceMirror(T* G, T g, int x, int y, int z, int nx, int ny, int nh) {
    const int mx = (nx - x) % nx, my = (ny - y) % ny;
    if (mx != x) G[((size_t)mx * ny + y) * nh + z] = g;
    if (my != y) G[((size_t)x * ny + my) * nh + z] = g;
    if (mx != x && my != y) G[((size_t)mx * ny + my) * nh + z] = g;
}
// Writes the constants that follow the box where the kernels read them (setBox's job, done on the device at the
// symbols' addresses, so a later kernel of the same graph reads what this one wrote).
__global__ void boxConsts(const double* B, PairConsts* pc, PairConstsD* pcd, MeshConsts* mc, MeshConstsD* mcd, int ncx,
    int ncy, int n0, int n1, int n2) {
    double M00, M10, M11, M20, M21, M22, invV; boxTransform(B, M00, M10, M11, M20, M21, M22, invV);
    for (int k = 0; k < 3; k++) { pc->L[k] = (float)B[k]; pc->invL[k] = (float)(1 / B[k]); }
    pc->colw[0] = (float)(B[0] / ncx); pc->colw[1] = (float)(B[1] / ncy);
    pc->bx = (float)B[3]; pc->cx = (float)B[4]; pc->cy = (float)B[5]; pc->tric = B[3] != 0 || B[4] != 0 || B[5] != 0;
    pc->m10 = (float)M10; pc->m20 = (float)M20; pc->m21 = (float)M21;
    pc->gfx = (float)sqrt(M00 * M00 + M10 * M10 + M20 * M20); pc->gfy = (float)sqrt(M11 * M11 + M21 * M21);
    if (pcd) {
        for (int k = 0; k < 3; k++) {
            pcd->L[k] = B[k];
            pcd->invL[k] = 1 / B[k];
        }
        pcd->bx = B[3];
        pcd->cx = B[4];
        pcd->cy = B[5];
    }
    if (mc) {
        mc->tm[0] = (float)(n0 * M00);
        mc->tm[1] = (float)(n0 * M10);
        mc->tm[2] = (float)(n1 * M11);
        mc->tm[3] = (float)(n0 * M20);
        mc->tm[4] = (float)(n1 * M21);
        mc->tm[5] = (float)(n2 * M22);
    }
    if (mcd) {
        mcd->tm[0] = n0 * M00;
        mcd->tm[1] = n0 * M10;
        mcd->tm[2] = n1 * M11;
        mcd->tm[3] = n0 * M20;
        mcd->tm[4] = n1 * M21;
        mcd->tm[5] = n2 * M22;
    }
}
// LJPME's dispersion mesh: E = -1/2 sum_ij c_i c_j sum_images g(beta r)/r^6 in reciprocal space is 1/2 sum_k G6 |B|^2,
// with G6 = -(pi^3/2 beta^3 / V) f(|k| / 2 beta) / (W_x W_y W_z)^2 and
// f(b) = ((1 - 2 b^2) e^-b^2 + 2 b^3 sqrt(pi) erfc(b)) / 3. k = 0 is included (f = 1/3 gives OpenMM's
// -pi^3/2 beta^3 / 6V (sum c)^2).
template <class T>
__global__ void influence6(int nx, int ny, int nz, double M00, double M10, double M11, double M20, double M21,
    double M22, double beta, double invV, const double* w1, T* G, const double* B = nullptr) {
    const int nh = nz / 2 + 1, i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nx * ny * nh) return;
    if (B) boxTransform(B, M00, M10, M11, M20, M21, M22, invV);
    const int z = i % nh, y = (i / nh) % ny, x = i / (nh * ny);
    // A rectangular box computes a quarter of the wavevectors; see influenceMirror.
    const bool rect = M10 == 0 && M20 == 0 && M21 == 0; if (rect && (x > nx / 2 || y > ny / 2)) return;
    const int fx = x <= nx / 2 ? x : x - nx, fy = y <= ny / 2 ? y : y - ny;
    const double kx = M00 * fx, ky = M10 * fx + M11 * fy, kz = M20 * fx + M21 * fy + M22 * z,
                 k = 2 * M_PI * sqrt(kx * kx + ky * ky + kz * kz);
    const double b = k / (2 * beta), f = ((1 - 2 * b * b) * exp(-b * b) + 2 * b * b * b * sqrt(M_PI) * erfc(b)) / 3;
    const double Wk = w1[x] * w1[nx + y] * w1[nx + ny + z];
    const T g = (T)(-pow(M_PI, 1.5) * beta * beta * beta * invV * f / (Wk * Wk));
    G[i] = g; if (rect) influenceMirror(G, g, x, y, z, nx, ny, nh);
}
// LJPME's direct-space term g(beta r)/r^6, with g = 1 - e^-x (1 + x + x^2/2) and x = (beta r)^2, as a polynomial in
// u = r^2/rc^2. Fitted by Chebyshev interpolation in u and returned as monomials. It is evaluated as
// g/r^6 = beta^6 e^-x sum_{k>=3} x^(k-3)/k!, which avoids cancellation at small x.
inline std::vector<double> fitP6(double beta, double rc, int K = NP6) {
    auto f = [&](double u) {
        const double x = beta * beta * rc * rc * u;
        double t = 1.0 / 6, sum = 0;
        for (int j = 0; j < 80; j++) {
            sum += t;
            t *= x / (j + 4);
        }
        return std::pow(beta, 6) * std::exp(-x) * sum;
    };
    std::vector<double> fv(K), ch(K, 0.0), a(K, 0.0), T0(K, 0.0), T1(K, 0.0), T2(K);
    for (int j = 0; j < K; j++) fv[j] = f(0.5 * (std::cos(M_PI * (j + 0.5) / K) + 1));
    for (int m = 0; m < K; m++) {
        double s = 0;
        for (int j = 0; j < K; j++) s += fv[j] * std::cos(M_PI * m * (j + 0.5) / K);
        ch[m] = s * (m == 0 ? 1.0 : 2.0) / K;
    }
    T0[0] = 1; T1[0] = -1; T1[1] = 2;
    for (int j = 0; j < K; j++) a[j] += ch[0] * T0[j] + ch[1] * T1[j];
    for (int m = 2; m < K; m++) {
        for (int j = 0; j < K; j++) T2[j] = -2 * T1[j] - T0[j] + (j ? 4 * T1[j - 1] : 0);
        for (int j = 0; j < K; j++) a[j] += ch[m] * T2[j];
        T0 = T1;
        T1 = T2;
    }
    return a;
}
// PME's real-space split in the engine's form, Pg(u) = erf(beta sqrt u) / sqrt u with u = r^2/rc^2 and beta = alpha rc,
// so the pair term qq (1/r - Pg/rc) = qq erfc(alpha r)/r. Fitted by Chebyshev interpolation in u on [0, 1] and returned
// as monomials. The double kernels use it (degree 20 reaches double rounding). The float kernels compute erf directly
// (splitAt) and keep this fit only as a placeholder.
inline std::vector<double> fitErfSplit(double beta, int K) {
    auto f = [&](double u) {
        if (u < 1e-14) return 2 * beta / std::sqrt(M_PI);
        const double r = std::sqrt(u); return std::erf(beta * r) / r;
    };
    std::vector<double> fv(K), ch(K, 0.0), a(K, 0.0), T0(K, 0.0), T1(K, 0.0), T2(K);
    for (int j = 0; j < K; j++) fv[j] = f(0.5 * (std::cos(M_PI * (j + 0.5) / K) + 1));
    for (int m = 0; m < K; m++) {
        double s = 0;
        for (int j = 0; j < K; j++) s += fv[j] * std::cos(M_PI * m * (j + 0.5) / K);
        ch[m] = s * (m == 0 ? 1.0 : 2.0) / K;
    }
    T0[0] = 1; T1[0] = -1; T1[1] = 2;
    for (int j = 0; j < K; j++) a[j] += ch[0] * T0[j] + (K > 1 ? ch[1] * T1[j] : 0);
    for (int m = 2; m < K; m++) {
        for (int j = 0; j < K; j++) T2[j] = -2 * T1[j] - T0[j] + (j ? 4 * T1[j - 1] : 0);
        for (int j = 0; j < K; j++) a[j] += ch[m] * T2[j];
        T0 = T1;
        T1 = T2;
    }
    return a;
}
// OpenMM's B-spline moduli along an axis of n points: the squared magnitude of the discrete transform of the order-5
// B-spline at the integers 1..4, with any value under 1e-7 replaced by the mean of its neighbours. This is PME's W^2, as
// in CommonCalcNonbondedForceKernel.
inline std::vector<double> bsplineModuli(int n) {
    const double b[5] = {0, 1.0 / 24, 11.0 / 24, 11.0 / 24, 1.0 / 24};
    std::vector<double> m(n);
    for (int i = 0; i < n; i++) {
        double sc = 0, ss = 0;
        for (int j = 0; j < 5 && j < n; j++) {
            const double arg = 2 * M_PI * (double)i * j / n;
            sc += b[j] * std::cos(arg); ss += b[j] * std::sin(arg);
        }
        m[i] = sc * sc + ss * ss;
    }
    for (int i = 0; i < n; i++)
        if (m[i] < 1e-7) m[i] = (m[(i - 1 + n) % n] + m[(i + 1) % n]) * 0.5;
    return m;
}
// Copies each atom's LJPME coefficient (c = 2 sqrt(eps) sigma^3, system order) into its slot.
__global__ void slotC6(int n, const int* inv, const float* c6, float* sc6, const int* when = nullptr) {
    if (when && !*when) return;
    const int a = blockIdx.x * blockDim.x + threadIdx.x; if (a < n) sc6[inv[a]] = c6[a];
}
// The influence function at a box: G = k_coul 4 pi / k^2 chihat(|k| rc) / (V (W_x W_y W_z)^2), zero at k = 0. W is the
// window's transform along each mesh axis in mesh units (w1 = (P/2) chihat), and k = 2 pi M m for mesh frequency m (for
// a rectangular box, k = 2 pi m / L). The split's transform uses its quadrature: quad holds weights times psi / mass,
// then the nodes. INFL lanes share each wavevector, splitting the quadrature nodes and summing across lanes, which keeps
// the per-thread chain of double cosines short.
constexpr int INFL = 8;
template <class T>
__global__ void influence(int nx, int ny, int nz, double M00, double M10, double M11, double M20, double M21,
    double M22, double rc, double invV, const double* quad, int nq, const double* w1, T* G, const double* B = nullptr,
    double ewA = 0) {
    // A wavevector's lanes are in one warp (256 threads per block).
    const int t = blockIdx.x * blockDim.x + threadIdx.x, sub = t % INFL, nh = nz / 2 + 1, i = t / INFL;
    if (B) boxTransform(B, M00, M10, M11, M20, M21, M22, invV);
    const int z = i % nh, y = (i / nh) % ny, x = i / (nh * ny);
    const bool rect = M10 == 0 && M20 == 0 && M21 == 0;
    // PME uses OpenMM's frequencies, with an even mesh's Nyquist point at -n/2 (k < (n+1)/2 ? k : k - n, as in pme.cc);
    // a triclinic box's |k| depends on the sign. The prolate split uses +n/2.
    const int fx = ewA > 0 ? (x < (nx + 1) / 2 ? x : x - nx) : (x <= nx / 2 ? x : x - nx),
              fy = ewA > 0 ? (y < (ny + 1) / 2 ? y : y - ny) : (y <= ny / 2 ? y : y - ny),
              fz = ewA > 0 && z >= (nz + 1) / 2 ? z - nz : z;
    const double kx = M00 * fx, ky = M10 * fx + M11 * fy, kz = M20 * fx + M21 * fy + M22 * fz,
                 k2 = 4 * M_PI * M_PI * (kx * kx + ky * ky + kz * kz);
    // Every lane reaches the shuffle below; a wavevector past the mesh, or a mirrored one in a rectangular box (see
    // influenceMirror), adds nothing and writes nothing.
    const bool live = i < nx * ny * nh && !(rect && (x > nx / 2 || y > ny / 2));
    const double kr = sqrt(k2) * rc; double ch = 0;
    // PME (ewA is alpha): the Gaussian's transform exp(-k^2 / 4 alpha^2) on lane 0, with no quadrature.
    if (live && k2 != 0) {
        if (ewA > 0) { if (sub == 0) ch = exp(-k2 / (4 * ewA * ewA)); }
        else for (int q = sub; q < nq; q += INFL) ch += quad[q] * cos(kr * quad[nq + q]);
    }
    for (int o = 1; o < INFL; o <<= 1) ch += __shfl_xor_sync(0xffffffffu, ch, o);
    if (sub || !live) return;
    if (k2 == 0) { G[i] = 0.f; return; }   // x = y = z = 0: no mirror
    const double Wk = w1[x] * w1[nx + y] * w1[nx + ny + z];
    const T g = (T)(K_COUL * 4 * M_PI / k2 * ch * invV / (Wk * Wk));
    G[i] = g; if (rect) influenceMirror(G, g, x, y, z, nx, ny, nh);
}

// Diagnostic hook (the plugin's OPENMM_OPT_DEBUG_CTX), called at each step of an engine's teardown and setup to find
// which CUDA call leaves another context current (an exclusive-process GPU refuses the device's primary context).
inline void (*ctxProbe)(const char*) = nullptr;
inline void* ctxExpected = nullptr;   // the context the probe compares with; the plugin sets it to the engine's own
inline void probe(const char* where) { if (ctxProbe) ctxProbe(where); }
// Keeps the CUDA context current around a cuFFT plan's creation or destruction. cufftDestroy (CUDA 11.8's cuFFT) can
// leave the device's primary context current instead of OpenMM's. On an exclusive-process GPU the next runtime call then
// fails ("busy or unavailable"); elsewhere a second context is created on the device. The destructor restores the
// context and clears the runtime error it caused.
struct KeepContext {
    CUcontext c = nullptr;
    KeepContext() { cuCtxGetCurrent(&c); }
    ~KeepContext() {
        CUcontext now = nullptr;
        cuCtxGetCurrent(&now);
        if (now != c) {
            cuCtxSetCurrent(c);
            cudaGetLastError();
        }
    }
};
struct Nonbonded {
    // Every device allocation except the lists (allocLists frees and remakes those), freed with the engine. An OpenMM
    // force builds a new engine when a non-periodic system outgrows its internal box.
    std::vector<void*> allocs;
    template <class T> cudaError_t dmalloc(T** p, size_t bytes) {
        const cudaError_t e = cudaMalloc(p, bytes);
        if (e == cudaSuccess) allocs.push_back((void*)*p);
        return e;
    }
    Nonbonded() = default; Nonbonded(const Nonbonded&) = delete; Nonbonded& operator=(const Nonbonded&) = delete;
    ~Nonbonded() {
        probe("~Nonbonded begins");
        for (void* p : allocs) cudaFree(p);
        if (list) cudaFree(list); if (lexcl) cudaFree(lexcl);
        probe("~Nonbonded: device memory freed");
        if (hPC) cudaFreeHost(hPC);
        if (hMC) cudaFreeHost(hMC);
        if (hPCD) cudaFreeHost(hPCD);
        if (hMCD) cudaFreeHost(hMCD);
        probe("~Nonbonded: pinned memory freed");
        { KeepContext keep; if (fwd) cufftDestroy(fwd); if (inv_) cufftDestroy(inv_); }
        probe("~Nonbonded: cuFFT plans destroyed");
        for (cudaStream_t q : {sMesh, sExc, sOvf}) if (q) cudaStreamDestroy(q);
        for (cudaEvent_t e : {evFork, evMesh, evExc, evFlip, evOvf}) if (e) cudaEventDestroy(e);
        probe("~Nonbonded: streams and events destroyed");
    }
    NonbondedParams prm;
    int* ovWork = nullptr; int ovBlocks = 0;   // overflowForces' atom counter and grid (4 blocks per SM)
    // The list kernels' grids (as many blocks as the device holds) and their group counters.
    int lb1 = 0, lb2 = 0; int* work = nullptr; bool fetch = false;
    int nm[3] = {0, 0, 0}; size_t ngrid = 0;
    // The window and the split; setBox recomputes the influence function from them.
    std::unique_ptr<Prolate> winP, splitP;
    double* dQuad = nullptr; double* dW1 = nullptr; int nquad = 0; double qsum = 0;
    // The constants (PC, MC) as this engine has them, in pinned memory. Every change is made here and uploaded from here
    // asynchronously, so the memory must outlive the copy. uploadConsts() re-uploads them at the start of each evaluation
    // for an engine that shares a CUDA context's constants with another (two such forces in one OpenMM context).
    PairConsts* hPC = nullptr; MeshConsts* hMC = nullptr;
    PairConstsD* hPCD = nullptr; MeshConstsD* hMCD = nullptr;   // the double kernels' constants, uploaded with PC and MC
    // Set when the box's constants have been written on the device (by a graph's barostat moves: boxConstsFrom) since
    // the host mirrors last had the box (setBox). Uploading the mirrors then would put an older box back under the
    // positions the moves scaled, leaving pair images and columns from one box and positions from another. So every
    // upload first copies the box's constants from the device into the mirrors (mirrorDeviceBox). The owner sets this
    // when it launches moves.
    bool deviceBox = false;
    void mirrorDeviceBox(cudaStream_t st) {
        if (!deviceBox) return;
        cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs));
        if (cs != cudaStreamCaptureStatusNone)
            omm::fail("openmm-opt: the pair constants uploaded inside a capture while a graph's barostat moves hold the "
                      "box on the device");
        CK(cudaDeviceSynchronize());
        PairConsts d; CK(cudaMemcpyFromSymbol(&d, PC, sizeof d));
        for (int k = 0; k < 3; k++) { hPC->L[k] = d.L[k]; hPC->invL[k] = d.invL[k]; }
        hPC->colw[0] = d.colw[0]; hPC->colw[1] = d.colw[1];
        hPC->bx = d.bx; hPC->cx = d.cx; hPC->cy = d.cy; hPC->tric = d.tric;
        hPC->m10 = d.m10; hPC->m20 = d.m20; hPC->m21 = d.m21; hPC->gfx = d.gfx; hPC->gfy = d.gfy;
        if (prm.dbl) {
            PairConstsD e; CK(cudaMemcpyFromSymbol(&e, PCD, sizeof e));
            for (int k = 0; k < 3; k++) { hPCD->L[k] = e.L[k]; hPCD->invL[k] = e.invL[k]; }
            hPCD->bx = e.bx; hPCD->cx = e.cx; hPCD->cy = e.cy;
        }
        if (meshOn()) {
            MeshConsts m; CK(cudaMemcpyFromSymbol(&m, MC, sizeof m));
            for (int k = 0; k < 6; k++) hMC->tm[k] = m.tm[k];
            if (prm.dbl) {
                MeshConstsD md; CK(cudaMemcpyFromSymbol(&md, MCD, sizeof md));
                for (int k = 0; k < 6; k++) hMCD->tm[k] = md.tm[k];
            }
        }
        deviceBox = false;
    }
    void uploadPC(cudaStream_t st) {
        mirrorDeviceBox(st);
        CK(cudaMemcpyToSymbolAsync(PC, hPC, sizeof(PairConsts), 0, cudaMemcpyHostToDevice, st));
    }
    void uploadConsts(cudaStream_t st) {
        uploadPC(st);
        CK(cudaMemcpyToSymbolAsync(MC, hMC, sizeof(MeshConsts), 0, cudaMemcpyHostToDevice, st));
        if (prm.dbl) uploadD(st);
    }
    void uploadD(cudaStream_t st) {
        mirrorDeviceBox(st);
        CK(cudaMemcpyToSymbolAsync(PCD, hPCD, sizeof(PairConstsD), 0, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyToSymbolAsync(MCD, hMCD, sizeof(MeshConstsD), 0, cudaMemcpyHostToDevice, st));
    }
    // Double-precision buffers: slot positions and forces, the meshes, their spectra and influence functions.
    double4 *sposD = nullptr, *fslotD = nullptr; const double4* sysPosD = nullptr;
    double *gridD = nullptr, *GD = nullptr, *grid6D = nullptr, *G6D = nullptr;
    cufftDoubleComplex *specD = nullptr, *spec6D = nullptr;
    std::vector<double> hostW1, chiW;
    int ncx = 0, ncy = 0;                      // columns along x and y
    int n = 0, nexc = 0, ncols = 0, maxSlots = 0, maxGroups = 0, nspec = 0, Wsub = 0, margin = 0, ngc = 0, tileW = 0;
    size_t tileBytes = 0;
    // slabs: the staged spread's z slabs per column, each slabH points high; smark: each slot's slabs.
    // spreadOne: spreadTile's one-pass staging. tileless: spread without tiles (spreadDirect).
    bool tileless = false, spreadOne = false;
    int slabs = 1, slabH = 0;
    unsigned char* smark =
        nullptr;
    int lcap = 0;   // a group's list capacity (PC.lcap); see setSkins
    void allocLists() {
        if (list) {
            CK(cudaFree(list));
            list = nullptr;
            CK(cudaFree(lexcl));
            lexcl = nullptr;
        }
        const size_t m = prm.sorted ? 1 : (size_t)maxGroups * lcap;
        CK(cudaMalloc(&list, m * 4));
        CK(cudaMalloc(&lexcl, m * sizeof(Mask)));
    }
    float colwx = 0, colwy = 0, reach = 0;   // reach: cutoff plus the largest skin (the searches' bound)
    // Half skin per atom, the same by slot, and the slots' build records (groupBoxes).
    std::vector<float> halfSkinH; float* halfSkin = nullptr; float* shalf = nullptr; float4* brec = nullptr;
    // off: the triclinic box's b_x, c_x, c_y.
    double box[3] = {0, 0, 0}, off[3] = {0, 0, 0}, rc = 0, eSelf = 0, eBg = 0, chi0 = 0;
    // With PC.dR: each atom's role, 1 if it has LJ (groupBoxes marks its build record).
    unsigned char* arole = nullptr;
    // Roles on the host. ljSticky (set by the caller before setup) marks atoms that an offset gives epsilon.
    std::vector<unsigned char> roleH, ljSticky;
    // Sets each atom's role from its epsilon (or an offset that may give it one). Returns true if any atom gained LJ,
    // since the list's reach for its pairs is then too short and the lists must be rebuilt (listsStale).
    bool rolesFrom(const std::vector<double>& eps) {
        if (!arole) return false;
        bool grown = false; roleH.resize(n);
        for (int i = 0; i < n; i++) {
            const unsigned char r = (eps[i] != 0 || (i < (int)ljSticky.size() && ljSticky[i])) ? 1 : 0;
            grown |= r > roleH[i]; roleH[i] = r;
        }
        CK(cudaMemcpy(arole, roleH.data(), n, cudaMemcpyHostToDevice));
        return grown;
    }
    // Coulomb real-space cutoff (the split's and the mesh's), from prm.rcC: at most rc, the user's LJ cutoff, and equal
    // to rc unless the split applies (splitApplies).
    double rcC = 0;
    // The fractional transform's off-diagonal, and the box's widths between opposite faces (L for a rectangular box).
    double m10() const { return -off[0] / (box[0] * box[1]); }
    double m20() const { return (off[0] * off[2] - box[1] * off[1]) / (box[0] * box[1] * box[2]); }
    double m21() const { return -off[2] / (box[1] * box[2]); }
    double width(int k) const {
        return k == 0 ? 1 / std::sqrt(1 / (box[0] * box[0]) + m10() * m10() + m20() * m20())
            : k == 1  ? 1 / std::sqrt(1 / (box[1] * box[1]) + m21() * m21())
                      : box[2];
    }
    bool triclinic() const { return off[0] != 0 || off[1] != 0 || off[2] != 0; }
    // Device buffers.
    float2* lj = nullptr;
    float4* eprm = nullptr;
    int *ei = nullptr, *ej = nullptr, *exStart = nullptr, *exList = nullptr;
    int *idx = nullptr, *order = nullptr, *inv = nullptr;
    // slotOff: each sorted atom's slot within its column.
    unsigned *ckey = nullptr, *cskey = nullptr; int* slotOff = nullptr;
    int *colCount = nullptr, *colPad = nullptr, *colStart = nullptr, *colPadStart = nullptr, *colPadEnd = nullptr,
        *colCursor = nullptr;
    // A rebuild's layout before it is committed (layoutCommit). layGood[0] means taken and [1] not taken (see
    // relistIfNotTaken).
    int *colPadStartN = nullptr, *colPadEndN = nullptr, *layGood = nullptr;
    void relistIfNotTaken(const float4* posq, cudaStream_t st) {
        if (!sorted && !prm.allPairs) relist(posq, st, layGood + 1, nullptr);
    }
    unsigned* bkey = nullptr;
    int* border = nullptr;
    int* exSlot = nullptr;
    int2* exGroup = nullptr;
    unsigned long long* exBloom = nullptr;
    // The list build's candidate groups (phase 1 -> phase 2).
    int *gcand = nullptr, *gnc = nullptr, *zbin = nullptr;
    // Positions at the last re-sort, and the largest drift since then (as float bits).
    float4* sortRef = nullptr; unsigned* driftBits = nullptr; unsigned* maxHz = nullptr; float* sortZ = nullptr;
    int *slotAtom = nullptr, *list = nullptr, *llen = nullptr, *ovf = nullptr, *spov = nullptr, *moved = nullptr;
    // Set by the caller's kernel that hands positions in when one was not finite or was far from where the list has it;
    // checkFlags then fails.
    int* blown = nullptr;
    Mask* lexcl = nullptr;
    // A flexible barostat's owner points this at a device int: the slots' largest image in b and c (recordImages).
    int* imgMax = nullptr;
    int4* img = nullptr; float4 *spos = nullptr, *fslot = nullptr, *ref = nullptr; GBox* gbox = nullptr;
    float2* slj = nullptr;
    float *grid = nullptr, *G = nullptr; cufftComplex* spec = nullptr; cufftHandle fwd = 0, inv_ = 0;
    // The mesh transform: cuFFT's forward and inverse plans with applyInfluence between them.
    void meshTransform(float* g, cufftComplex* sp, const float* G_, bool withEnergy) {
        cufftExecR2C(fwd, g, sp);
        if (withEnergy) applyInfluence<true><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G_, sp, energy);
        else applyInfluence<false><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G_, sp, energy);
        cufftExecC2R(inv_, sp, g);
    }
    double* energy = nullptr;
    void* tmp = nullptr; size_t tmpb = 0;
    cudaStream_t sMesh = nullptr, sExc = nullptr, sOvf = nullptr;
    cudaEvent_t evFork = nullptr, evMesh = nullptr, evExc = nullptr, evFlip = nullptr, evOvf = nullptr;
    std::function<void(cudaStream_t)> extra;   // more work for the exception stream (e.g. bonded forces)
    // A caller's work forked from the pairs' stream just before the pair kernel (after the relist) and joined by
    // afterPairs.
    std::function<void(cudaStream_t, bool)> besidePairs;
    // Run on the main stream after the mesh and exception branches have forked and before the pairs (a step's relist),
    // so its kernels overlap the mesh instead of holding it up.
    std::function<void(cudaStream_t)> beforePairs;
    // A caller's own pair terms over the list, run after the pair kernel on its stream; the flag requests energy.
    std::function<void(cudaStream_t, bool)> afterPairs;
    // A caller's kernel run in place of the plain float pair kernel, with the same pairs and terms plus its own.
    // Returns true when it ran.
    std::function<bool(cudaStream_t, bool)> ownPairs;
    // A caller's LJ table by atom class, used in the pair kernel's own pass (groupForcesT's TAB): the table, each slot's
    // class, and the number of classes per side. Null means none.
    const float2* ljTab = nullptr; const int* ljCls = nullptr; int ljNc = 0;
    // Run the relist ahead of the fork, with the mesh and exceptions waiting for it (forces(), single precision). The
    // pairs then start sooner and the mesh runs beside them. This helps when the caller's bonded work waits for the
    // relist anyway, and not when the bonded terms run on the exception stream.
    bool relistFirst = false;
    // A step's flags (relist, count, overflow atoms; see pairlist.cuh). When set, overflow atoms leave the pair kernel
    // for overflowForces this step.
    const int* overflow = nullptr;
    // At most this many overflow atoms per step (EXCAP is the ceiling); 0 relists at the first. The caller tunes it.
    int ovCap = 4096;
    // The sorted layout (sorted.cuh): a column's slot capacity, the column reach of the pair search, the counts, the
    // inboxes, the second slot -> atom buffer (the sort writes one from the other), the per-atom and per-slot exclusion
    // masks, and the z index.
    bool sorted = false; int cap = 0, Rcol = 0;
    int *colN = nullptr, *inbox = nullptr, *inboxN = nullptr, *slotAtomB = nullptr, *szbin = nullptr;
    unsigned long long *exm = nullptr, *sexm = nullptr;
    void sortStep(const float4* posq, cudaStream_t st) {
        sortOut<<<(maxSlots + 255) / 256, 256, 0, st>>>(
            maxSlots, cap, ncx, ncy, colN, slotAtom, posq, inbox, inboxN, ovf);
        sortIn<<<ncols, 256, 0, st>>>(cap, ncx, ncy, colN, slotAtom, slotAtomB, posq, lj, exm, inbox, inboxN, spos, slj,
            sexm, inv, fslot, szbin, colPadStart, colPadEnd, ovf);
        // Copied back rather than swapped: a captured graph keeps the pointers it was captured with, and a sort outside
        // it (e.g. a report's force evaluation) would leave the two out of step.
        CK(cudaMemcpyAsync(slotAtom, slotAtomB, (size_t)maxSlots * 4, cudaMemcpyDeviceToDevice, st));
    }
    bool meshOn() const { return !prm.reactionField && !prm.allPairs; }   // the long range is on a mesh
    // All pairs: tiles per side, the grid, the exclusion masks (allpairs.cuh).
    int T = 0, apGrid = 0, apRun = 1; int* excIdx = nullptr; unsigned* excMask = nullptr;
    // internalBox: the caller's fallback flag and its system-order positions.
    int* fallback = nullptr; const float4* sysPos = nullptr;
    // Groups whose list overflowed its capacity (their pairs are computed directly; see pairlist.cuh) and the capacity
    // they wanted, and the direct path's arguments (on the device, since the pair kernel takes a pointer).
    int* govf = nullptr; DirectArgs* dDirect = nullptr;
    DirectArgs directArgs() const {
        return DirectArgs{ncx, ncy, driftBits, maxHz, sortZ, zbin, colPadStart, colPadEnd, spos, slj, slotAtom, exStart,
            exList, sc6, sposD, exBloom};
    }
    // LJPME: each atom's c (system order) and each slot's, the second mesh, its influence function and its self energy.
    float *c6 = nullptr, *sc6 = nullptr, *grid6 = nullptr, *G6 = nullptr;
    cufftComplex* spec6 = nullptr;
    double eSelf6 = 0;
    std::vector<float> hostC6;
    // Fills hostC6 with each atom's c and computes the self energy.
    void c6Totals(const std::vector<double>& sig, const std::vector<double>& eps) {
        hostC6.resize(n); double s2 = 0;
        for (int i = 0; i < n; i++) {
            const double c = 2 * std::sqrt(eps[i]) * sig[i] * sig[i] * sig[i];
            hostC6[i] = (float)c;
            s2 += c * c;
        }
        // The mesh's self interaction, -c^2 beta^6 / 12 per atom, given back.
        eSelf6 = std::pow(prm.ljBeta, 6) / 12 * s2;
    }
    void allPairSetup(const HostSystem& hs) {
        T = (n + 31) / 32;
        std::vector<int> xi;
        std::vector<unsigned> xm;
        allPairMasks(n, hs.ei, hs.ej, xi, xm);
        if (xm.empty()) xm.push_back(0u);
        CK(dmalloc(&excIdx, xi.size() * 4)); CK(cudaMemcpy(excIdx, xi.data(), xi.size() * 4, cudaMemcpyHostToDevice));
        CK(dmalloc(&excMask, xm.size() * 4)); CK(cudaMemcpy(excMask, xm.data(), xm.size() * 4, cudaMemcpyHostToDevice));
        int dev = 0, sms = 0, occ = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, allPairForces<false, false>, 128, 0));
        // One warp per tile pair, at most what the device holds at once.
        apGrid = std::max(1, std::min(sms * occ, (int)(((long long)T * (T + 1) / 2 + 3) / 4)));
        // Each warp takes a run of apRun tile pairs along a row when there are at least eight runs per warp, which saves
        // force atomics for the i atoms; otherwise one tile pair per warp, so a small system still fills the device.
        apRun = 1;
        for (int S : {8, 4, 2}) if ((long long)T * ((T + S - 1) / S) / 2 >= 8LL * apGrid * 4) { apRun = S; break; }
        CK(dmalloc(&fallback, 4)); CK(cudaMemset(fallback, 0, 4));
    }
    // false: the caller computes the exceptions (e.g. by atom, with the bonded terms).
    bool exceptionsHere = true;
    // Another engine shares this CUDA context's constants (see uploadConsts).
    bool sharedConsts = false;

    // Counts the slots a layout of these positions (system order, x y z) leaves empty by closing groups early at z gaps
    // (layoutColumn's rule), with each column padded to whole groups. Setup allocates for twice this; this host-side
    // check tells whether a layout still fits. czOut receives each column's z values if wanted.
    long earlySlots(const std::vector<double>& pos, std::vector<std::vector<float>>* czOut = nullptr) const {
        std::vector<std::vector<float>> cz(ncols);
        for (int i = 0; i < n; i++) {   // fractional, as in columnKeys
            const double x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
            if (!(std::isfinite(x) && std::isfinite(y) && std::isfinite(z)))
                omm::fail("openmm-opt: particle %d's position is not a number (%g %g %g)", i, x, y,
                    z);   // a NaN would give an out-of-range column index
            double f[3] = {x / box[0] + y * m10() + z * m20(), y / box[1] + z * m21(), z / box[2]};
            for (int k = 0; k < 3; k++) f[k] -= std::floor(f[k]);
            int cx = std::min(ncx - 1, (int)(f[0] * ncx)), cy = std::min(ncy - 1, (int)(f[1] * ncy));
            cz[cx * ncy + cy].push_back((float)(f[2] * box[2]));
        }
        long early = 0;
        for (auto& v : cz) {
            // layoutColumn's rule
            std::sort(v.begin(), v.end()); int k = 0; float z0 = 0, zp = 0; const float zspan = zspanFor((float)box[2]);
            for (float z : v) {
                if (k == GS) k = 0;
                else if (k > 0 && (z - zp > ZGAP || z - z0 > zspan)) {
                    early += GS - k;
                    k = 0;
                }
                if (k == 0) z0 = z;
                zp = z;
                k++;
            }
        }
        if (czOut) *czOut = std::move(cz);
        return early;
    }
    // whether these positions' layout fits the slots (and no column is past the sort's COLMAX)
    bool layoutFits(const std::vector<double>& pos) const {
        std::vector<std::vector<float>> cz; const long early = earlySlots(pos, &cz);
        for (auto& v : cz) if (v.size() > COLMAX) return false;
        return n + (long)(GS - 1) * ncols + early <= maxSlots;
    }
    void setup(const HostSystem& hs, const NonbondedParams& p) {
        prm = p; n = hs.n; nexc = hs.nexc; rc = hs.cutoff;
        rcC = splitApplies(p) && p.rcC < rc ? p.rcC : rc;
        // OpenMM's reduced form: a along x, b in the x-y plane.
        for (int k = 0; k < 3; k++) { box[k] = hs.box[k]; off[k] = hs.boxOff[k]; }
        if (p.sorted && triclinic()) { omm::fail("openmm-opt: the sorted layout takes a rectangular box"); }

        if (p.pme && (p.P != 5 || p.ljpme || p.pmeAlpha <= 0 || rcC != rc))
            omm::fail("openmm-opt: PME takes 5 window points, one cutoff, alpha > 0 and no LJPME");
        if (!(p.P == 5 || p.P == 6 || (p.dbl && (p.P == 8 || p.P == 10))))
            omm::fail("openmm-opt: the window takes 5 or 6 points (8 or 10 in double), not %d", p.P);
        // The float split has a smooth edge (m = 1); double precision uses a degree-20 prolate split, set below.
        Prolate S = smoothSplit(p.c, p.dbl ? 0 : 1, p.degree);
        auto pg = p.pme ? fitErfSplit(p.pmeAlpha * rcC, NPG) : S.pg();
        if ((int)pg.size() != NPG) { omm::fail("openmm-opt: --degree must be %d (the kernels' NPG - 1)", NPG - 1); }
        PairConsts pc{};
        pc.rc = rcC;
        pc.rc2 = rcC * rcC;
        pc.inv_rc = 1 / rcC;
        pc.two_inv_rc3 = 2 / (rcC * rcC * rcC);
        pc.k_coul = (float)K_COUL;
        pc.rcLJ2 = (float)(rc * rc);
        pc.dR = p.roles && rcC < rc ? (float)(rc - rcC) : 0.f;
        if (pc.dR > 0) { CK(dmalloc(&arole, n)); roleH.assign(n, 0); rolesFrom(hs.eps); }
        if (p.switchDist >= 0) {
            if (p.switchDist >= rc) {
                omm::fail("openmm-opt: the switching distance %.4f nm is not under the cutoff %.4f", p.switchDist, rc);
            }
            pc.swOn = 1; pc.rsw = (float)p.switchDist; pc.invSw = (float)(1 / (rc - p.switchDist));
        }
        for (int k = 0; k < 3; k++) { pc.L[k] = hs.box[k]; pc.invL[k] = 1 / hs.box[k]; }
        // A reaction field in the same form: qq (1/r + krf r^2 - crf) = qq (1/r - Pg(u)/rc) with
        // Pg = rc crf - krf rc^3 u.
        if (p.reactionField) {
            const double er = p.rfDielectric, krf = (er - 1) / ((2 * er + 1) * rc * rc * rc),
                         crf = 1 / rc + krf * rc * rc;
            std::fill(pg.begin(), pg.end(), 0.0); pg[0] = rc * crf; pg[1] = -krf * rc * rc * rc;
        }
        pc.meshOn = meshOn(); pc.excPBC = p.excPBC && !p.allPairs;
        pc.pmeA = p.pme ? (float)p.pmeAlpha : 0.f; pc.pmeG = p.pme ? (float)(2 * p.pmeAlpha / std::sqrt(M_PI)) : 0.f;
        if (p.ljpme) {
            const auto a6 = fitP6(p.ljBeta, rc);
            // p6 at u = 1 is g(beta rc)/rc^6.
            pc.ljpme = 1; double p1 = 0; for (int j = NP6 - 1; j >= 0; j--) p1 = p1 * 1 + a6[j];
            pc.inv_rc6 = (float)(p.ljShiftAtBeta ? p1 : std::pow(rc, -6));
            for (int j = 0; j < NP6; j++) {
                pc.p6[j] = (float)a6[j];
                if (j) pc.dp6s[j - 1] = (float)(-2 / (rc * rc) * j * a6[j]);
            }
        }
        for (int j = 0; j < NPG; j++) {
            pc.pg[j] = pg[j];
            if (j) {
                pc.dpg[j - 1] = j * pg[j];
                pc.dpgs[j - 1] = (float)(j * pg[j] * 2 / (rcC * rcC * rcC));
            }
        }
        pc.inv_rc2 = 1 / (rcC * rcC);
        CK(cudaMallocHost(&hPC, sizeof(PairConsts))); CK(cudaMallocHost(&hMC, sizeof(MeshConsts))); *hMC = MeshConsts{};
        *hPC = pc; uploadPC(0); CK(cudaStreamSynchronize(0));
        CK(cudaMallocHost(&hPCD, sizeof(PairConstsD)));
        CK(cudaMallocHost(&hMCD, sizeof(MeshConstsD)));
        *hPCD = PairConstsD{};
        *hMCD = MeshConstsD{};
        // Double-kernel constants: the split (or reaction field) and LJPME's term, to degree 20.
        if (p.dbl) {
            PairConstsD& d = *hPCD;
            d.rc = rcC;
            d.rc2 = rcC * rcC;
            d.inv_rc = 1 / rcC;
            d.inv_rc2 = 1 / (rcC * rcC);
            d.k_coul = K_COUL;
            d.rcLJ2 = rc * rc;
            std::vector<double> g2;
            if (p.reactionField) {
                const double er = p.rfDielectric, krf = (er - 1) / ((2 * er + 1) * rc * rc * rc),
                             crf = 1 / rc + krf * rc * rc;
                g2.assign(NPGD, 0.0);
                g2[0] = rc * crf;
                g2[1] = -krf * rc * rc * rc;
            } else if (p.pme) {
                g2 = fitErfSplit(p.pmeAlpha * rcC, NPGD);
            } else {
                Prolate S2(p.c, 64, NPGD - 1);
                g2 = S2.pg();
            }
            for (int j = 0; j < NPGD; j++) {
                d.pg[j] = g2[j];
                d.dpgs[j] = j + 1 < NPGD ? (j + 1) * g2[j + 1] * 2 / (rcC * rcC * rcC) : 0;
            }
            d.swOn = pc.swOn; d.rsw = p.switchDist; d.invSw = pc.swOn ? 1 / (rc - p.switchDist) : 0;
            d.meshOn = pc.meshOn; d.excPBC = pc.excPBC;
            d.pmeA = p.pme ? p.pmeAlpha : 0; d.pmeG = p.pme ? 2 * p.pmeAlpha / std::sqrt(M_PI) : 0;
            if (p.ljpme) {
                const auto a6 = fitP6(p.ljBeta, rc, NP6D);
                double p1 = 0;
                for (int j = NP6D - 1; j >= 0; j--) p1 += a6[j];
                d.ljpme = 1; d.inv_rc6 = p.ljShiftAtBeta ? p1 : std::pow(rc, -6);
                for (int j = 0; j < NP6D; j++) {
                    d.p6[j] = a6[j];
                    d.dp6s[j] = j + 1 < NP6D ? -2 / (rc * rc) * (j + 1) * a6[j + 1] : 0;
                }
            }
        }

        std::vector<float2> hlj(n);
        // Stored as (sigma/2, sqrt(24 eps)), so a pair's sigma is the sum and its 24 eps the product, which is the pair
        // kernel's LJ prefactor directly.
        for (int i = 0; i < n; i++) hlj[i] = make_float2(0.5 * hs.sig[i], std::sqrt(24 * hs.eps[i]));
        std::vector<float4> heprm(nexc);
        for (int e = 0; e < nexc; e++) heprm[e] = make_float4(hs.eqq[e], hs.esig[e], hs.eeps[e], 0);
        std::vector<int> exS(n + 1, 0), exL(2 * (size_t)nexc);
        for (int e = 0; e < nexc; e++) { exS[hs.ei[e] + 1]++; exS[hs.ej[e] + 1]++; }
        for (int i = 0; i < n; i++) exS[i + 1] += exS[i];
        { std::vector<int> fill(exS.begin(), exS.end() - 1);
          for (int e = 0; e < nexc; e++) { exL[fill[hs.ei[e]]++] = hs.ej[e]; exL[fill[hs.ej[e]]++] = hs.ei[e]; } }
        auto up = [this](auto*& d, const auto& v) {
            CK(dmalloc(&d, v.size() * sizeof(v[0])));
            CK(cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice));
        };
        up(lj, hlj); up(eprm, heprm); up(ei, hs.ei); up(ej, hs.ej); up(exStart, exS); up(exList, exL);
        if (p.ljpme) {
            if (p.sorted || p.allPairs || p.internalBox) {
                omm::fail("openmm-opt: LJPME takes the periodic pair list");
            }
            c6Totals(hs.sig, hs.eps);
            up(c6, hostC6);
        }
        // All pairs: one slot per atom, in system order, at its own position (no image), so the exception kernel and
        // the step's gather work unchanged; the pairs come from allPairForces.
        if (p.allPairs) {
            maxSlots = n; T = (n + 31) / 32;
            std::vector<int> id(n); for (int i = 0; i < n; i++) id[i] = i;
            up(inv, id); up(slotAtom, id);
            CK(dmalloc(&img, n * sizeof(int4))); CK(cudaMemset(img, 0, n * sizeof(int4)));
            CK(dmalloc(&spos, n * sizeof(float4))); CK(dmalloc(&fslot, n * sizeof(float4))); CK(dmalloc(&energy, 8));
            for (int** q : {&ovf, &spov, &moved, &blown}) {
                const size_t b = q == &blown ? 4 * BLOWN_INTS : 4;
                CK(dmalloc(q, b)); CK(cudaMemset(*q, 0, b));
            }
            allPairSetup(hs);
            CK(cudaMemset(fslot, 0, n * sizeof(float4)));
            if (p.dbl) {
                CK(dmalloc(&sposD, n * sizeof(double4)));
                CK(dmalloc(&fslotD, n * sizeof(double4)));
                CK(cudaMemset(fslotD, 0, n * sizeof(double4)));
                uploadD(0);
            }
            {
                int lo, hi;
                CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
                CK(cudaStreamCreateWithPriority(&sMesh, cudaStreamNonBlocking, hi));
            }
            CK(cudaStreamCreateWithFlags(&sExc, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&sOvf, cudaStreamNonBlocking));
            for (cudaEvent_t* e : {&evFork, &evMesh, &evExc, &evFlip, &evOvf})
                CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
            chargeTotals(hs.q); CK(cudaDeviceSynchronize());
            return;
        }

        // Columns are p.colw wide: wider if the box would exceed the sort key's 65536 columns, narrower if the fullest
        // column at the start holds over half of COLMAX (e.g. a box ~100 nm tall at 0.45 nm).
        { double cw = p.colw;
            auto layoutOf = [&](double w) {
                ncx = std::max(1, (int)(box[0] / w));
                ncy = std::max(1, (int)(box[1] / w));
                colwx = box[0] / ncx;
                colwy = box[1] / ncy;
                ncols = ncx * ncy;
            };
            layoutOf(cw);
            while (ncols > 65536) {
                cw *= 1.05;
                layoutOf(cw);
            }
          for (int it = 0;; it++) {
              std::vector<std::vector<float>> cz;
              earlySlots(hs.pos, &cz);
              size_t most = 0;
              for (auto& v : cz) most = std::max(most, v.size());
              if (most <= COLMAX / 2) break;
              layoutOf(cw * 0.9);
              if (ncols > 65536 || it > 60)
                  omm::fail(
                      "openmm-opt: the box is too tall for its columns (%zu atoms in one at %.3f nm wide, past %d; narrower ones would be past 65536)",
                      most, cw, COLMAX / 2);
              cw *= 0.9;
          } }
        CK(dmalloc(&halfSkin, n * 4));
        setSkins(hs, p.skin, p.skinH);
        if (ncols > 65536) omm::fail("openmm-opt: %d columns, past the sort key's 16 bits", ncols);
        // Slots: every column padded to whole groups, plus room for groups closed early at gaps (layoutColumn), twice
        // what the starting positions need, plus 8 groups. The per-group grids are sized from this.
        {
            std::vector<std::vector<float>> cz; const long early = earlySlots(hs.pos, &cz);
            maxSlots = n + (GS - 1) * ncols + (int)(2 * early) + 8 * GS; maxGroups = maxSlots / GS;
            if (p.sorted) {   // column capacity: its fullest at the start plus a quarter plus 32, in whole groups
                size_t most = 0; for (auto& v : cz) most = std::max(most, v.size());
                cap = ((int)(1.25 * most) + 32 + 31) / 32 * 32;
                if (cap > SCAPP) {
                    omm::fail(
                        "openmm-opt: a column holds %zu atoms at the start; the sorted layout takes columns of at most %d (narrower columns: --col)",
                        most, SCAPP * 4 / 5 - 32);
                }
                maxSlots = ncols * cap; maxGroups = maxSlots / GS;
                if (maxSlots >= (1 << 24)) {
                    omm::fail("openmm-opt: the sorted layout takes at most 2^24 slots (%d)", maxSlots);
                }
            }
        }
        if (maxSlots >= (1 << 24))
            omm::fail("openmm-opt: %d slots, past a list entry's 24 bits (pairlist.cuh)", maxSlots);
        CK(dmalloc(&idx, n * 4)); CK(dmalloc(&order, n * 4)); CK(dmalloc(&inv, n * 4));
        CK(dmalloc(&ckey, n * 4)); CK(dmalloc(&cskey, n * 4)); CK(dmalloc(&slotOff, n * 4));
        for (int** q :
            {&colCount, &colPad, &colStart, &colPadStart, &colPadEnd, &colCursor, &colPadStartN, &colPadEndN})
            CK(dmalloc(q, ncols * 4));
        CK(dmalloc(&layGood, 8)); CK(cudaMemset(layGood, 0, 8));
        CK(dmalloc(&bkey, n * 4)); CK(dmalloc(&border, n * 4));
        CK(dmalloc(&exSlot, std::max<size_t>(1, exL.size()) * 4));
        CK(dmalloc(&exGroup, (size_t)maxSlots * EXG * sizeof(int2)));
        CK(dmalloc(&exBloom, (size_t)maxSlots * 8));
        CK(cudaMemset(exBloom, 0, (size_t)maxSlots * 8));
        CK(dmalloc(&shalf, maxSlots * 4)); CK(dmalloc(&brec, maxSlots * sizeof(float4)));
        CK(dmalloc(&gcand, (size_t)(prm.sorted ? 1 : maxGroups) * GCAP * 4));
        CK(dmalloc(&gnc, maxGroups * 4));
        CK(dmalloc(&zbin, (size_t)ncols * NZB * 4));
        CK(dmalloc(&slotAtom, maxSlots * 4)); CK(dmalloc(&img, maxSlots * sizeof(int4)));
        CK(dmalloc(&spos, maxSlots * sizeof(float4)));
        CK(dmalloc(&slj, maxSlots * sizeof(float2)));
        CK(dmalloc(&fslot, maxSlots * sizeof(float4)));
        CK(dmalloc(&smark, maxSlots));
        if (p.dbl) {
            CK(dmalloc(&sposD, maxSlots * sizeof(double4)));
            CK(dmalloc(&fslotD, maxSlots * sizeof(double4)));
            CK(cudaMemset(sposD, 0, maxSlots * sizeof(double4)));
        }
        if (p.ljpme) { CK(dmalloc(&sc6, maxSlots * sizeof(float))); CK(cudaMemset(sc6, 0, maxSlots * sizeof(float))); }
        CK(dmalloc(&gbox, maxGroups * sizeof(GBox)));
        CK(dmalloc(&llen, maxGroups * 4)); allocLists();
        CK(dmalloc(&govf, (2 * (size_t)maxGroups + 2) * 4)); CK(cudaMemset(govf, 0, (2 * (size_t)maxGroups + 2) * 4));
        CK(dmalloc(&ref, n * sizeof(float4)));
        CK(dmalloc(&sortRef, n * sizeof(float4)));
        CK(dmalloc(&driftBits, 4));
        CK(cudaMemset(driftBits, 0, 4));
        CK(dmalloc(&maxHz, 4)); CK(dmalloc(&sortZ, maxGroups * sizeof(float)));
        for (int** q : {&ovf, &spov, &moved, &blown}) {
            const size_t b = q == &blown ? 4 * BLOWN_INTS : 4;
            CK(dmalloc(q, b)); CK(cudaMemset(*q, 0, b));
        }
        CK(dmalloc(&energy, 8));
        if (p.sorted) {
            sorted = true;
            Rcol = (int)std::ceil(rc / std::min(colwx, colwy)) + 1;
            if (ncx < 2 * Rcol + 1 || ncy < 2 * Rcol + 1) {
                omm::fail(
                    "openmm-opt: the sorted layout needs at least %d columns a side (%d x %d)", 2 * Rcol + 1, ncx, ncy);
            }
            if (box[2] < 2 * rc + 1.0) {
                omm::fail("openmm-opt: the sorted layout needs the box at least 2 x cutoff + 1 nm tall");
            }
            // Exclusion masks: bit d - 1 of exm[a] marks the exception (a, a + d).
            std::vector<unsigned long long> hm(n, 0ull);
            for (int e = 0; e < nexc; e++) {
                const int a = std::min(hs.ei[e], hs.ej[e]), d = std::abs(hs.ei[e] - hs.ej[e]);
                if (d < 1 || d > 64) {
                    omm::fail(
                        "openmm-opt: the sorted layout takes exceptions within 64 atoms in index; atoms %d and %d are %d apart",
                        hs.ei[e], hs.ej[e], d);
                }
                hm[a] |= 1ull << (d - 1);
            }
            up(exm, hm);
            // Starting layout: each column's atoms sorted by z, from the column's start.
            std::vector<std::vector<std::pair<float, int>>> cz(ncols);
            for (int i = 0; i < n; i++) {
                double x[3];
                for (int k = 0; k < 3; k++) {
                    x[k] = hs.pos[3 * i + k] - box[k] * std::floor(hs.pos[3 * i + k] / box[k]);
                    if (x[k] >= box[k]) x[k] = 0;
                }
                const int cx = std::min(ncx - 1, (int)(x[0] / colwx)), cy = std::min(ncy - 1, (int)(x[1] / colwy));
                cz[cx * ncy + cy].push_back({(float)x[2], i});
            }
            std::vector<int> hsa(maxSlots, -1), hn(ncols);
            for (int c = 0; c < ncols; c++) {
                std::sort(cz[c].begin(), cz[c].end());
                hn[c] = cz[c].size();
                for (int r = 0; r < hn[c]; r++) hsa[c * cap + r] = cz[c][r].second;
            }
            CK(cudaMemcpy(slotAtom, hsa.data(), maxSlots * 4, cudaMemcpyHostToDevice));
            up(colN, hn); CK(dmalloc(&slotAtomB, maxSlots * 4)); CK(dmalloc(&sexm, (size_t)maxSlots * 8));
            CK(dmalloc(&inbox, (size_t)ncols * SINB * 4));
            CK(dmalloc(&inboxN, ncols * 4));
            CK(cudaMemset(inboxN, 0, ncols * 4));
            CK(dmalloc(&szbin, (size_t)ncols * (SZB + 1) * 4));
        }
        {
            int lo, hi;
            CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
            CK(cudaStreamCreateWithPriority(&sMesh, cudaStreamNonBlocking, hi));
        }
        CK(cudaStreamCreateWithFlags(&sExc, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&sOvf, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&evFork, &evMesh, &evExc, &evFlip, &evOvf})
            CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        size_t t1 = 0, t2 = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, t1, ckey, cskey, idx, order, n);
        cub::DeviceScan::ExclusiveSum(nullptr, t2, colCount, colStart, ncols);
        tmpb = std::max(t1, t2); CK(dmalloc(&tmp, tmpb));

        if (meshOn()) {
            // Mesh: about c L_k / (pi rc) points along each axis, for the same spacing whatever the box's shape. The
            // counts are fixed from here on; a changing box (barostat) rescales the spacing in setBox.
            auto smooth = [](int v) {
                for (int q : {2, 3, 5, 7})
                    while (v % q == 0) v /= q;
                return v == 1;
            };
            for (int k = 0; k < 3; k++) {
                nm[k] = p.pme ? p.pmeN[k] : p.nf;
                // Size by the lattice vector's length, not the box's diagonal: the mesh's frequencies form a
                // parallelepiped whose inscribed sphere has radius pi n_k / |a_k| along each face, so sizing from the
                // diagonal leaves too few points for a triclinic box. A triclinic box also gets 1.2 times as many points,
                // which brings its error down to that of a rectangular box.
                const double len = k == 0 ? box[0]
                    : k == 1              ? std::hypot(off[0], box[1])
                                          : std::sqrt(off[1] * off[1] + off[2] * off[2] + box[2] * box[2]);
                // Tests only: OPENMM_OPT_MESH_SCALE=s sizes the mesh as for a box s times as large.
                const char* ems = std::getenv("OPENMM_OPT_MESH_SCALE");
                const double ms = ems && std::atof(ems) > 0 ? std::atof(ems) : 1.0;
                if (nm[k] == 0) {
                    nm[k] = (int)std::ceil((triclinic() ? 1.2 : 1.0) * p.c * ms * len / (M_PI * rcC));
                    while (!smooth(nm[k])) nm[k]++;
                }
        }
        ngrid = (size_t)nm[0] * nm[1] * nm[2];
        // In double, the window and the split go to degree 20 and the influence function uses their transforms.
        if (p.dbl) {
            winP = std::make_unique<Prolate>(p.c1, 64, NWIND - 1);
            splitP = std::make_unique<Prolate>(p.c, 64, NPGD - 1);
        } else {
            winP = std::make_unique<Prolate>(p.c1, 48, NWIN - 1);
            splitP = std::make_unique<Prolate>(smoothSplit(p.c, 1, p.degree));
        }
        if (!p.dbl) {   // the window's polynomial and point counts (the spacings are set in setBox)
            MeshConsts mc{}; mc.P = p.P; mc.pme = p.pme;
            for (int k = 0; k < 3; k++) mc.n[k] = nm[k];
            for (int j = 0; j < NWIN; j++) { mc.win[j] = winP->a[j]; if (j) mc.dwin[j - 1] = j * winP->a[j]; }
            *hMC = mc;
        } else {
            MeshConstsD& mc = *hMCD; mc.P = p.P; mc.pme = p.pme;
            for (int k = 0; k < 3; k++) mc.n[k] = nm[k];
            for (int j = 0; j < NWIND; j++) {
                mc.win[j] = winP->a[j];
                mc.dwin[j] = j + 1 < NWIND ? (j + 1) * winP->a[j + 1] : 0;
            }
        }
        const int nh = nm[2] / 2 + 1; nspec = nm[0] * nm[1] * nh;
        // The split's transform at a wavenumber, chihat(k rc) = sum_i a_i cos(k rc x_i), as a quadrature on the device.
        {
            std::vector<double> qa(splitP->gx.size()), qx(splitP->gx.size());
            for (size_t i = 0; i < qa.size(); i++) {
                qa[i] = splitP->gw[i] * splitP->psi(splitP->gx[i]) / splitP->mass;
                qx[i] = splitP->gx[i];
            }
            nquad = (int)qa.size();
            CK(dmalloc(&dQuad, 2 * nquad * sizeof(double)));
            CK(cudaMemcpy(dQuad, qa.data(), nquad * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dQuad + nquad, qx.data(), nquad * 8, cudaMemcpyHostToDevice));
            CK(dmalloc(&dW1, (size_t)(nm[0] + nm[1] + nm[2]) * sizeof(double)));
        }
        // PME: chi(0) = beta / sqrt(pi), giving the self energy -k alpha / sqrt(pi) sum q^2.
        chi0 = p.pme ? p.pmeAlpha * rcC / std::sqrt(M_PI) : p.dbl ? splitP->chi(0) : S.chi(0); chargeTotals(hs.q);
        if (!p.dbl) {
        CK(dmalloc(&grid, ngrid * 4)); CK(dmalloc(&G, nspec * 4)); CK(dmalloc(&spec, nspec * sizeof(cufftComplex)));
        if (p.ljpme) {
            CK(dmalloc(&grid6, ngrid * 4));
            CK(dmalloc(&G6, nspec * 4));
            CK(dmalloc(&spec6, nspec * sizeof(cufftComplex)));
        }
        KeepContext keep;
        if (cufftPlan3d(&fwd, nm[0], nm[1], nm[2], CUFFT_R2C) != CUFFT_SUCCESS ||
            cufftPlan3d(&inv_, nm[0], nm[1], nm[2], CUFFT_C2R) != CUFFT_SUCCESS) {
            omm::fail("openmm-opt: cuFFT plan");
        }
        } else {
            CK(dmalloc(&gridD, ngrid * 8));
            CK(dmalloc(&GD, nspec * 8));
            CK(dmalloc(&specD, nspec * sizeof(cufftDoubleComplex)));
            if (p.ljpme) {
                CK(dmalloc(&grid6D, ngrid * 8));
                CK(dmalloc(&G6D, nspec * 8));
                CK(dmalloc(&spec6D, nspec * sizeof(cufftDoubleComplex)));
            }
        KeepContext keep;
        if (cufftPlan3d(&fwd, nm[0], nm[1], nm[2], CUFFT_D2Z) != CUFFT_SUCCESS ||
            cufftPlan3d(&inv_, nm[0], nm[1], nm[2], CUFFT_Z2D) != CUFFT_SUCCESS) {
            omm::fail("openmm-opt: cuFFT plan");
        }
        }
        } else { chi0 = 0; chargeTotals(hs.q); }
        {
            int dev = 0, sms = 0, o1 = 0, o2 = 0;
            CK(cudaGetDevice(&dev));
            CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, buildLists<1>, BW * 32, 0));
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o2, buildLists<2>, BW * 32, 0));
            const int full = (maxGroups + BW - 1) / BW;
            // Use the group counters only where the grid would not fit on the device at once.
            fetch = full > std::min(sms * o1, sms * o2);
            lb1 = fetch ? sms * o1 : full; lb2 = fetch ? sms * o2 : full;
            CK(dmalloc(&work, 8)); CK(cudaMemset(work, 0, 8));
            CK(dmalloc(&ovWork, 4)); CK(cudaMemset(ovWork, 0, 4)); ovBlocks = 4 * sms;
        }
        if (meshOn() && !p.dbl) {
        // The spread tile: a group of SPREAD_CG x SPREAD_CG columns, their windows, and room for the atoms' drift.
        ngc = ((ncx + SPREAD_CG - 1) / SPREAD_CG) * ((ncy + SPREAD_CG - 1) / SPREAD_CG);
        tileW = tileAcross(p.P);
        tileBytes = (size_t)tileW * tileW * (nm[2] | 1) * 4;
        // A tile larger than the shared memory a block can have on this GPU (the opt-in limit less the kernel's static
        // shared memory; e.g. 64 KB on RTX 20/T4, 99 KB on RTX 30/40, 163 KB on A100, 227 KB on H100), which happens for
        // a box tall in mesh points, falls back to spreadDirect. The one-pass kernels stage more, so they have their own
        // limit and are used only where the tile fits it.
        size_t room = 0, roomOne = 0;
        {
            int dev = 0, optin = 0;
            CK(cudaGetDevice(&dev));
            CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
            auto roomOf = [&](std::initializer_list<const void*> ks) {
                size_t r = (size_t)optin;
                for (const void* k : ks) {
                    cudaFuncAttributes fa;
                    CK(cudaFuncGetAttributes(&fa, k));
                    r = std::min(
                        r, (size_t)optin > fa.sharedSizeBytes ? (size_t)optin - fa.sharedSizeBytes : (size_t)0);
                }
                return r;
            };
            room = roomOf({(const void*)spreadTile<5>, (const void*)spreadTile<6>});
            roomOne = roomOf({(const void*)spreadTile<5, true>, (const void*)spreadTile<6, true>});
            tileless = tileBytes > room;
        }
        if (!tileless) {
            // The kernels' shared-memory limit is per process and shared by every instance on the device, so it is
            // raised to the largest tile set and never lowered; otherwise a smaller box after a bigger one would break
            // the bigger one's launch.
            static size_t tileMax[64] = {}, tileMaxOne[64] = {};
            int dev = 0; CK(cudaGetDevice(&dev)); size_t& tm = tileMax[dev & 63]; size_t& tm1 = tileMaxOne[dev & 63];
            tm = std::max(tm, tileBytes);
            for (const void* k : {(const void*)spreadTile<5>, (const void*)spreadTile<6>}) {
                CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tm));
                // Prefer the most shared memory, for more blocks per SM.
                CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            }
            // One-pass staging (each atom read and its window computed once, one round per tile) is used when the tiles
            // run in at most two waves of the one-pass kernel. There a block's latency sets the spread's time and the
            // occupancy it costs does not matter; beyond that, throughput matters and the staged kernel wins.
            const bool fits = tileBytes <= roomOne;
            if (fits) {
                tm1 = std::max(tm1, tileBytes);
                for (const void* k : {(const void*)spreadTile<5, true>, (const void*)spreadTile<6, true>}) {
                    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tm1));
                    CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
                }
            }
            int sms = 0, occ = 0, occ0 = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            if (fits)
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,
                    p.P == 5 ? (const void*)spreadTile<5, true> : (const void*)spreadTile<6, true>, 256, tileBytes));
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &occ0, p.P == 5 ? (const void*)spreadTile<5> : (const void*)spreadTile<6>, 256, tileBytes));
            spreadOne = fits && occ > 0 && ngc <= 2 * sms * occ;
            // Tests only: force the path another GPU would choose.
            if (const char* e = std::getenv("OPENMM_OPT_SPREAD_ONE")) spreadOne = fits && e[0] == '1';
            // Z slabs for the staged kernel. A tile the mesh's whole height can limit occupancy to very few blocks per
            // SM through shared memory, leaving the spread latency-bound; split into slabs, the tile is one slab high.
            // Each slab costs its blocks a pass over the column's slots, and atoms whose stencil crosses a slab edge
            // ((P-1)/h of them) spread twice. So slabs are used only where the whole height allows at most 2 blocks per
            // SM, each at least 6P points high, choosing the fewest slabs that give the most blocks per SM.
            slabs = 1; slabH = nm[2];
            int occS = occ0;
            if (!spreadOne) {
                int best = occ0;
                for (int s = 2; s <= 4 && occ0 <= 2; s++) {
                    const int h = (nm[2] + s - 1) / s; if (h < 6 * p.P) break;
                    int o = 0;
                    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o,
                        p.P == 5 ? (const void*)spreadTile<5> : (const void*)spreadTile<6>, 256,
                        (size_t)tileW * tileW * (h | 1) * 4 + SLAB_LIST * 4));
                    if (o > best) { best = o; slabs = s; }
                }
                occS = best;
                slabH = (nm[2] + slabs - 1) / slabs;
                // The slab's list follows the tile in shared memory.
                if (slabs > 1) tileBytes = (size_t)tileW * tileW * (slabH | 1) * 4 + SLAB_LIST * 4;
                // On a short mesh a slab's tile plus list can exceed the whole-height tile; raise the limit to it.
                if (tileBytes > tm) {
                    tm = tileBytes;
                    for (const void* k : {(const void*)spreadTile<5>, (const void*)spreadTile<6>})
                        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tm));
                }
            }
            // Tests and benchmarks: report the spread path chosen.
            if (std::getenv("OPENMM_OPT_SPREAD_ONE") || std::getenv("OPENMM_OPT_SPREAD_SAY"))
                fprintf(stderr,
                    "openmm-opt: spread one-pass %d (tiles %d of %d x %d columns, %d across, mesh %d x %d x %d, %d slabs of %d, %zu bytes; blocks an SM %d one-pass, %d staged whole height, %d in the slabs chosen)\n",
                    (int)spreadOne, ngc, ncx, ncy, tileW, nm[0], nm[1], nm[2], slabs, slabH, tileBytes, occ, occ0,
                    occS);
        }
        }
        if (p.internalBox) allPairSetup(hs);
        {
            const DirectArgs da = directArgs();
            CK(dmalloc(&dDirect, sizeof da));
            CK(cudaMemcpy(dDirect, &da, sizeof da, cudaMemcpyHostToDevice));
        }
        { const double o[3] = {off[0], off[1], off[2]}; setBox(box, 0, o); } CK(cudaDeviceSynchronize());
    }

    // Sets the skins (heavy atoms, hydrogens): each atom's half skin and the searches' reach. Takes effect at the next
    // rebuild; a captured graph holds the reach, so capture again after a change.
    void setSkins(const HostSystem& hs, double skin, double skinH) {
        skin0 = skin; skinH0 = skinH;
        // A massless site moves with its atoms, so it counts as heavy.
        heavy.resize(n); for (int i = 0; i < n; i++) heavy[i] = hs.full && (hs.mass[i] >= 1.5 || hs.mass[i] == 0);
        prm.skin = skin; prm.skinH = skinH;
        for (int k = 0; k < 3; k++)
            if (width(k) < 2 * (rc + std::max(skin, skinH))) {
                omm::fail("openmm-opt: the box is %.3f nm across along axis %d, under twice the cutoff and skin",
                    width(k), k);
            }
        reach = rc + std::max(skin, skinH); hPC->reach = (float)reach;
        // A group's list capacity from the density: the atoms within reach of a group (its 8 atoms span ~0.36 nm) at the
        // system's mean density, plus 35% for denser regions.
        const double rho = n / (box[0] * box[1] * box[2]), vol = 4.0 / 3 * M_PI * std::pow(reach + 0.36, 3);
        const int want = std::max(LCAP, ((int)std::ceil(1.35 * rho * vol) + 31) / 32 * 32);
        if (want != lcap) {
            lcap = want;
            CK(cudaDeviceSynchronize());
            hPC->lcap = lcap;
            uploadPC(0);
            CK(cudaStreamSynchronize(0));
            if (list) allocLists();
        }
        // Hydrogens (mass < 1.5, or every atom when the export has no masses) get skinH; the rest get skin.
        halfSkinH.resize(n);
        for (int i = 0; i < n; i++) halfSkinH[i] = (float)(0.5 * (heavy[i] ? skin : skinH));
        CK(cudaMemcpy(halfSkin, halfSkinH.data(), n * 4, cudaMemcpyHostToDevice));
        uploadPC(0);
        CK(cudaStreamSynchronize(0));
    }
    // Skins for a new box: the configured ones (skin0, skinH0), cut with a tenth to spare when the box is too narrow
    // for them (the list's reach must stay under half the width), as when a barostat squeezes a small box, and restored
    // as it widens. The list must be rebuilt, as after any box change. A box under twice the cutoff is refused.
    double skin0 = 0, skinH0 = 0; std::vector<char> heavy;
    bool fitSkins(cudaStream_t st) {   // true if the skins changed
        double w = width(0); for (int k = 1; k < 3; k++) w = std::min(w, width(k));
        const double room = w / 2 - rc;
        if (room <= 0) omm::fail("openmm-opt: the box is %.3f nm across, under twice the %.3f nm cutoff", w, rc);
        const double s1 = std::min(skin0, 0.9 * room), s2 = std::min(skinH0, 0.9 * room);
        if (s1 == prm.skin && s2 == prm.skinH) return false;
        prm.skin = s1; prm.skinH = s2; reach = rc + std::max(s1, s2); hPC->reach = (float)reach;
        for (int i = 0; i < n; i++) halfSkinH[i] = (float)(0.5 * (heavy[i] ? s1 : s2));
        CK(cudaMemcpyAsync(halfSkin, halfSkinH.data(), n * 4, cudaMemcpyHostToDevice, st));
        return true;
    }
    // Spread tile width in mesh points: SPREAD_CG columns' worth of mesh, plus a window and room for drift. A column is
    // L / ncx and a mesh step L / nm, so the columns' share is CG nm / ncx whatever the box. It is computed in integers
    // because in floats the exact integer ratio can round differently on the two axes.
    int tileAcross(int P) const {
        return std::max((SPREAD_CG * nm[0] + ncx - 1) / ncx, (SPREAD_CG * nm[1] + ncy - 1) / ncy) + P + 3;
    }
    // A new box: b is the diagonal (a_x, b_y, c_z) and o the off-diagonal (b_x, c_x, c_y), or null for rectangular. The
    // mesh point counts and column counts stay fixed while their spacings follow the box. Updates the constants, the
    // influence function (on the device, a 48-point quadrature per wavevector) and the background term. The lists and
    // slots still belong to the old box, so rebuild before the next forces. Runs on st, ordered after earlier work.
    // deviceHas: the device's constants and influence function already match this box (barostat moves inside a graph,
    // boxConstsFrom), so only the host mirrors are updated.
    void setBox(const double* b, cudaStream_t st = 0, const double* o = nullptr, bool deviceHas = false) {
        if (prm.allPairs) return;
        deviceBox = false;   // the mirrors take this box: the device's own when deviceHas, or the one uploaded below
        for (int k = 0; k < 3; k++) { box[k] = b[k]; off[k] = o ? o[k] : 0; }
        if (sorted && triclinic()) { omm::fail("openmm-opt: the sorted layout takes a rectangular box"); }
        // The mirror is about to change, but queued work may still read it (an upload captured by a shared context's
        // evaluation), so wait first. Without sharing, an earlier upload from it may still be queued; wait then too,
        // except inside a capture where waiting is not allowed. This must come before fitSkins, which writes the
        // mirror's reach.
        {
            cudaStreamCaptureStatus cs;
            CK(cudaStreamIsCapturing(st, &cs));
            if (sharedConsts || cs == cudaStreamCaptureStatusNone) CK(cudaStreamSynchronize(st));
        }
        // The reach is uploaded with the box below, and also with deviceHas when the skins were cut, since the device
        // then has the box but not the reach, and the mirrors now hold the device's box.
        const bool refit = !heavy.empty() && fitSkins(st);
        float L[3], invL[3]; for (int k = 0; k < 3; k++) { L[k] = (float)box[k]; invL[k] = (float)(1 / box[k]); }
        colwx = box[0] / ncx; colwy = box[1] / ncy;
        for (int k = 0; k < 3; k++) { hPC->L[k] = L[k]; hPC->invL[k] = invL[k]; }
        hPC->colw[0] = (float)colwx; hPC->colw[1] = (float)colwy;
        hPC->bx = (float)off[0]; hPC->cx = (float)off[1]; hPC->cy = (float)off[2]; hPC->tric = triclinic();
        hPC->m10 = (float)m10();
        hPC->m20 = (float)m20();
        hPC->m21 = (float)m21();
        hPC->gfx = (float)(1 / width(0));
        hPC->gfy = (float)(1 / width(1));
        if (prm.dbl) {
            for (int k = 0; k < 3; k++) {
                hPCD->L[k] = box[k];
                hPCD->invL[k] = 1 / box[k];
            }
            hPCD->bx = off[0];
            hPCD->cx = off[1];
            hPCD->cy = off[2];
        }
        if (!deviceHas || refit) uploadPC(st);
        if (!meshOn()) { eBg = 0; if (prm.dbl && !deviceHas) uploadD(st); return; }
        MeshConsts& mc = *hMC;
        for (int k = 0; k < 3; k++) { mc.h[k] = 1; mc.inv_h[k] = 1; mc.two_over_Ph[k] = 2.0 / prm.P; }   // mesh units
        mc.tm[0] = nm[0] / box[0];
        mc.tm[1] = nm[0] * m10();
        mc.tm[2] = nm[1] / box[1];
        mc.tm[3] = nm[0] * m20();
        mc.tm[4] = nm[1] * m21();
        mc.tm[5] = nm[2] / box[2];
        if (!deviceHas) CK(cudaMemcpyToSymbolAsync(MC, hMC, sizeof(MeshConsts), 0, cudaMemcpyHostToDevice, st));
        if (prm.dbl) {
            for (int k = 0; k < 6; k++) hMCD->tm[k] = 0;
            hMCD->tm[0] = nm[0] / box[0];
            hMCD->tm[1] = nm[0] * m10();
            hMCD->tm[2] = nm[1] / box[1];
            hMCD->tm[3] = nm[0] * m20();
            hMCD->tm[4] = nm[1] * m21();
            hMCD->tm[5] = nm[2] / box[2];
        }
        const int tw = tileAcross(prm.P);
        // If the box has reshaped past the tile set up for it, spread without tiles from here on.
        if (!prm.dbl && tw > tileW) tileless = true;
        // The window's transform at each mesh frequency: its argument 2 pi |f| / L * P h / 2 = pi P |f| / n does not
        // depend on the box, so it is evaluated once and only the factor P h / 2 follows the box.
        // PME: W is the square root of OpenMM's B-spline moduli, with no factor (the B-spline's weights sum to 1).
        if (chiW.empty() && prm.pme) {
            for (int k = 0; k < 3; k++) for (double m : bsplineModuli(nm[k])) chiW.push_back(std::sqrt(m));
        }
        if (chiW.empty()) {
            for (int k = 0; k < 3; k++)
                for (int m = 0; m < nm[k]; m++) {
                    const int f = m <= nm[k] / 2 ? m : m - nm[k];
                    chiW.push_back(winP->mass * winP->chihat(M_PI * prm.P * std::abs(f) / nm[k]));
                }
        }
        std::vector<double> w1; w1.reserve(chiW.size());
        for (int k = 0, q = 0; k < 3; k++) for (int m = 0; m < nm[k]; m++) w1.push_back((prm.pme ? 1.0 : prm.P / 2.0) * chiW[q++]);
        hostW1 = w1; CK(cudaMemcpyAsync(dW1, hostW1.data(), hostW1.size() * 8, cudaMemcpyHostToDevice, st));
        const double V = box[0] * box[1] * box[2];
        eBg = -K_COUL * qsum * qsum / (2 * V) * 2 * M_PI * rcC * rcC * splitX2();
        if (deviceHas) return;
        if (!prm.dbl) {
            influence<<<(unsigned)(((size_t)nspec * INFL + 255) / 256), 256, 0, st>>>(nm[0], nm[1], nm[2], 1 / box[0],
                m10(), 1 / box[1], m20(), m21(), 1 / box[2], rcC, 1 / V, dQuad, nquad, dW1, G, nullptr, ewAlpha());
            if (prm.ljpme)
                influence6<<<(nspec + 255) / 256, 256, 0, st>>>(nm[0], nm[1], nm[2], 1 / box[0], m10(), 1 / box[1],
                    m20(), m21(), 1 / box[2], prm.ljBeta, 1 / V, dW1, G6);
        } else {
            influence<<<(unsigned)(((size_t)nspec * INFL + 255) / 256), 256, 0, st>>>(nm[0], nm[1], nm[2], 1 / box[0],
                m10(), 1 / box[1], m20(), m21(), 1 / box[2], rcC, 1 / V, dQuad, nquad, dW1, GD, nullptr, ewAlpha());
            if (prm.ljpme)
                influence6<<<(nspec + 255) / 256, 256, 0, st>>>(nm[0], nm[1], nm[2], 1 / box[0], m10(), 1 / box[1],
                    m20(), m21(), 1 / box[2], prm.ljBeta, 1 / V, dW1, G6D);
            uploadD(st);
        }
        CK(cudaGetLastError());
        eBg = -K_COUL * qsum * qsum / (2 * V) * 2 * M_PI * rcC * rcC * splitX2();
    }
    // Sets the box from a device array (B: boxTransform's six values) inside a graph: the constants and the influence
    // function. The host mirrors keep the capture's values until setBox is called with the same box after the graph.
    void boxConstsFrom(const double* B, cudaStream_t st) {
        deviceBox = true;
        void *pc, *pcd, *mc, *mcd;
        CK(cudaGetSymbolAddress(&pc, PC));
        CK(cudaGetSymbolAddress(&pcd, PCD));
        CK(cudaGetSymbolAddress(&mc, MC));
        CK(cudaGetSymbolAddress(&mcd, MCD));
        boxConsts<<<1, 1, 0, st>>>(B, (PairConsts*)pc, prm.dbl ? (PairConstsD*)pcd : nullptr,
            meshOn() ? (MeshConsts*)mc : nullptr, meshOn() && prm.dbl ? (MeshConstsD*)mcd : nullptr, ncx, ncy, nm[0],
            nm[1], nm[2]);
    }
    void influenceFrom(const double* B, cudaStream_t st) {
        if (!meshOn()) return;
        if (!prm.dbl) {
            influence<<<(unsigned)(((size_t)nspec * INFL + 255) / 256), 256, 0, st>>>(
                nm[0], nm[1], nm[2], 0, 0, 0, 0, 0, 0, rcC, 0, dQuad, nquad, dW1, G, B, ewAlpha());
            if (prm.ljpme)
                influence6<<<(nspec + 255) / 256, 256, 0, st>>>(
                    nm[0], nm[1], nm[2], 0, 0, 0, 0, 0, 0, prm.ljBeta, 0, dW1, G6, B);
        } else {
            influence<<<(unsigned)(((size_t)nspec * INFL + 255) / 256), 256, 0, st>>>(
                nm[0], nm[1], nm[2], 0, 0, 0, 0, 0, 0, rcC, 0, dQuad, nquad, dW1, GD, B, ewAlpha());
            if (prm.ljpme)
                influence6<<<(nspec + 255) / 256, 256, 0, st>>>(
                    nm[0], nm[1], nm[2], 0, 0, 0, 0, 0, 0, prm.ljBeta, 0, dW1, G6D, B);
        }
    }
    // PME's alpha for the influence function (0 selects the prolate split's quadrature), and the split's second moment
    // x2 = int chi s^2 for the background energy (PME: 1 / (2 beta^2), giving -k pi Q^2 / (2 V alpha^2)).
    double ewAlpha() const { return prm.pme ? prm.pmeAlpha : 0.0; }
    double splitX2() const {
        if (prm.pme) { const double b = prm.pmeAlpha * rcC; return 0.5 / (b * b); }
        return splitP->x2();
    }
    // Totals that follow the charges: their sum (for the neutralising background's energy, see setBox) and the self
    // energy.
    void chargeTotals(const std::vector<double>& q) {
        double qs = 0, q2 = 0; for (double v : q) { qs += v; q2 += v * v; }
        qsum = qs; eSelf = meshOn() ? -K_COUL * chi0 / rcC * q2 : 0;
    }
    // New parameters for the same atoms and exceptions (a NonbondedForce's offsets at new global values, or parameters
    // updated in a context). Uploads LJ and exception parameters on st and into the slots now, so a captured graph's
    // next replay reads them with no rebuild, and updates the charge totals. The charges themselves are the caller's
    // (posq.w).
    void setParameters(const std::vector<double>& q, const std::vector<double>& sig, const std::vector<double>& eps,
        const std::vector<double>& eqq, const std::vector<double>& esig, const std::vector<double>& eeps,
        cudaStream_t st) {
        hostLJ.resize(n); hostE.resize(nexc);
        for (int i = 0; i < n; i++) hostLJ[i] = make_float2(0.5 * sig[i], std::sqrt(24 * eps[i]));
        for (int e = 0; e < nexc; e++) hostE[e] = make_float4(eqq[e], esig[e], eeps[e], 0);
        CK(cudaMemcpyAsync(lj, hostLJ.data(), n * sizeof(float2), cudaMemcpyHostToDevice, st));
        if (nexc) CK(cudaMemcpyAsync(eprm, hostE.data(), nexc * sizeof(float4), cudaMemcpyHostToDevice, st));
        // The sorted layout copies them every step.
        if (!sorted && listBuilt) slotLJ<<<(n + 255) / 256, 256, 0, st>>>(n, inv, lj, slj);
        if (prm.ljpme) {
            c6Totals(sig, eps); CK(cudaMemcpyAsync(c6, hostC6.data(), n * 4, cudaMemcpyHostToDevice, st));
            if (listBuilt) slotC6<<<(n + 255) / 256, 256, 0, st>>>(n, inv, c6, sc6);
        }
        CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());   // the host buffers are refilled by the next call
        // An atom that gained LJ extends its pairs' reach, so the lists must be rebuilt.
        if (rolesFrom(eps) && listBuilt) listsStale = true;
        chargeTotals(q);
        eBg = meshOn()
            ? -K_COUL * qsum * qsum / (2 * box[0] * box[1] * box[2]) * 2 * M_PI * rcC * rcC * splitX2()
            : 0;
    }
    std::vector<float2> hostLJ; std::vector<float4> hostE;
    bool listBuilt = false;
    void rebuild(const float4* posq, cudaStream_t st) {
        if (sorted) { sortStep(posq, st); return; }
        listsStale = false;
        if (prm.allPairs) return;
        listBuilt = true;
        // The layout goes into scratch and is taken only if it fits (layoutCommit).
        CK(cudaMemsetAsync(colCount, 0, ncols * 4, st));
        CK(cudaMemsetAsync(layGood, 0x01, 4, st));
        CK(cudaMemsetAsync(layGood + 1, 0, 4, st));
        columnKeys<<<(n + 255) / 256, 256, 0, st>>>(n, posq, ncx, ncy, colwx, colwy, ckey, idx, colCount);
        size_t tb = tmpb; cub::DeviceScan::ExclusiveSum(tmp, tb, colCount, colStart, ncols, st);
        CK(cudaMemsetAsync(colCursor, 0, ncols * 4, st));
        scatterByColumn<<<(n + 255) / 256, 256, 0, st>>>(n, ckey, colStart, colCursor, bkey, border);
        sortColumns<<<ncols, 256, 0, st>>>(colStart, colCount, bkey, border, cskey, order, ovf, layGood, colPad,
            slotOff);   // also each column's layout
        tb = tmpb; cub::DeviceScan::ExclusiveSum(tmp, tb, colPad, colPadStartN, ncols, st);
        columnEnds<<<(ncols + 255) / 256, 256, 0, st>>>(
            ncols, colPadStartN, colPad, colPadEndN, maxSlots, ovf, layGood);
        layoutCommit<<<(std::max(maxSlots, ncols) + 255) / 256, 256, 0, st>>>(ncols, maxSlots, layGood, colPadStartN,
            colPadEndN, colPadStart, colPadEnd, slotAtom, spos, slj, sc6, maxHz, driftBits, work);
        placeSlots<<<(n + 255) / 256, 256, 0, st>>>(
            n, cskey, order, slotOff, colPadStart, maxSlots, posq, lj, spos, slj, inv, slotAtom, layGood);
        slotHalfSkin<<<(n + 255) / 256, 256, 0, st>>>(n, inv, halfSkin, shalf, layGood);
        if (prm.ljpme) slotC6<<<(n + 255) / 256, 256, 0, st>>>(n, inv, c6, sc6, layGood);
        recordImages<<<(maxSlots + 255) / 256, 256, 0, st>>>(
            maxSlots, slotAtom, posq, img, ref, layGood, halfSkin, imgMax);
        groupBoxes<<<(maxGroups + 127) / 128, 128, 0, st>>>(
            maxGroups, spos, slotAtom, shalf, brec, gbox, layGood, maxHz, sortZ, govf, arole);
        columnZBins<<<(ncols * NZB + 255) / 256, 256, 0, st>>>(ncols, colPadStart, colPadEnd, sortZ, zbin, layGood);
        recordRef<<<(n + 255) / 256, 256, 0, st>>>(n, posq, sortRef, layGood, nullptr);
        slotExclusions<<<(n + 255) / 256, 256, 0, st>>>(
            n, exStart, exList, inv, exSlot, exGroup, exBloom, ovf, layGood);
        buildLists<1><<<lb1, BW * 32, 0, st>>>(gcand, gnc, maxGroups, ncx, ncy, colwx, colwy, reach, (float)rc, shalf,
            driftBits, maxHz, sortZ, zbin, gbox, colPadStart, colPadEnd, spos, brec, slotAtom, inv, exStart, exSlot,
            exGroup, exBloom, list, lexcl, llen, ovf, true, layGood, nullptr, fetch ? work : nullptr, govf);
        buildLists<2><<<lb2, BW * 32, 0, st>>>(gcand, gnc, maxGroups, ncx, ncy, colwx, colwy, reach, (float)rc, shalf,
            driftBits, maxHz, sortZ, zbin, gbox, colPadStart, colPadEnd, spos, brec, slotAtom, inv, exStart, exSlot,
            exGroup, exBloom, list, lexcl, llen, ovf, true, layGood, nullptr, fetch ? work + 1 : nullptr, govf);
    }
    // A light rebuild: the slots stay, and the group boxes and lists are rebuilt from where the atoms are now (spos must
    // be current, i.e. after gather). when is a device flag: each kernel returns at once unless it is set. This is
    // cheaper than a conditional graph node over the four kernels.
    void relist(const float4* posq, cudaStream_t st, const int* when, unsigned long long* counter) {
        if (sorted || prm.allPairs) return;
        recordRef<<<(n + 255) / 256, 256, 0, st>>>(n, posq, ref, when, maxHz, halfSkin);
        groupBoxes<<<(maxGroups + 127) / 128, 128, 0, st>>>(
            maxGroups, spos, slotAtom, shalf, brec, gbox, when, maxHz, nullptr, govf, arole);
        buildLists<1><<<lb1, BW * 32, 0, st>>>(gcand, gnc, maxGroups, ncx, ncy, colwx, colwy, reach, (float)rc, shalf,
            driftBits, maxHz, sortZ, zbin, gbox, colPadStart, colPadEnd, spos, brec, slotAtom, inv, exStart, exSlot,
            exGroup, exBloom, list, lexcl, llen, ovf, true, when, counter, fetch ? work : nullptr, govf);
        buildLists<2><<<lb2, BW * 32, 0, st>>>(gcand, gnc, maxGroups, ncx, ncy, colwx, colwy, reach, (float)rc, shalf,
            driftBits, maxHz, sortZ, zbin, gbox, colPadStart, colPadEnd, spos, brec, slotAtom, inv, exStart, exSlot,
            exGroup, exBloom, list, lexcl, llen, ovf, true, when, counter, fetch ? work + 1 : nullptr, govf);
    }
    void gather(const float4* posq, cudaStream_t st, float4* fsys = nullptr, int nsys = 0) {
        int m = std::max(std::max(maxSlots, nsys), (int)ngrid);
        if (sorted) {
            if (fsys)
                gatherSlots<<<(nsys + 255) / 256, 256, 0, st>>>(
                    0, slotAtom, img, posq, spos, nullptr, nsys, fsys, 0, nullptr, StepStart{});
            return;
        }   // sortStep wrote the slots
        gatherSlots<<<(m + 255) / 256, 256, 0, st>>>(
            maxSlots, slotAtom, img, posq, spos, nullptr, nsys, fsys, 0, nullptr, StepStart{});
    }
    // The step's start in one kernel: slot positions set, slot forces, mesh and fsys (system order) zeroed.
    void gatherAndClear(const float4* posq, float4* fsys, int nsys, cudaStream_t st, StepStart ss = StepStart{}) {
        int m = std::max(std::max(maxSlots, nsys), (int)ngrid);
        ss.work = work;
        // The step's bookkeeping, fsys and the mesh are zeroed; then the sort fills the slots and zeroes their forces.
        if (sorted) {
            gatherSlots<<<(std::max(nsys, (int)ngrid) + 255) / 256 + 1, 256, 0, st>>>(
                0, slotAtom, img, posq, spos, nullptr, nsys, fsys, (int)ngrid, grid, ss);
            sortStep(posq, st); return;
        }
        gatherSlots<<<(m + 255) / 256 + 1, 256, 0, st>>>(
            maxSlots, slotAtom, img, posq, spos, fslot, nsys, fsys, (int)ngrid, grid, ss);
        if (prm.dbl) gatherD<<<(maxSlots + 255) / 256, 256, 0, st>>>(maxSlots, slotAtom, img, sysPosD, sposD, fslotD);
    }
    void checkDisplacement(const float4* posq, cudaStream_t st) {
        float lim = 0.5f * prm.skin;
        displacementCheck<<<(n + 255) / 256, 256, 0, st>>>(n, posq, ref, lim * lim, moved);
    }
    // Slot-order forces into fslot and, with energy, the energy into this->energy (both zeroed here unless cleared; the
    // constant self and background terms eSelf + eBg are on the host). Three branches run at once (the pair kernel on st,
    // the mesh and the exceptions each on their own stream) and join on st; all three add into fslot atomically.
    // nexcNow: the number of exceptions a force evaluation takes, all if negative (for a caller that orders them).
    int nexcNow = -1;
    int excNow() const { return nexcNow >= 0 ? nexcNow : nexc; }
    // parts: 1 is direct space (pairs, overflow atoms, exceptions, and the excluded pairs' mesh corrections with them),
    // 2 is the mesh; both by default. OpenMM's reciprocal-space force group asks for one at a time.
    void forces(bool withEnergy, cudaStream_t st, bool cleared = false, int parts = 3) {
        if (prm.dbl) { forcesD(withEnergy, st, cleared, parts); return; }
        const bool direct = parts & 1, mesh = (parts & 2) && meshOn();
        if (!cleared) CK(cudaMemsetAsync(fslot, 0, maxSlots * sizeof(float4), st));
        if (withEnergy) CK(cudaMemsetAsync(energy, 0, 8, st));
        const bool first = relistFirst && direct && beforePairs;
        if (first) beforePairs(st);
        CK(cudaEventRecord(evFork, st));
        CK(cudaStreamWaitEvent(sMesh, evFork, 0)); CK(cudaStreamWaitEvent(sExc, evFork, 0));
        // The mesh.
        if (mesh) {
        if (!cleared) CK(cudaMemsetAsync(grid, 0, (size_t)ngrid * 4, sMesh));
        spread(grid, nullptr);
        cufftSetStream(fwd, sMesh); cufftSetStream(inv_, sMesh);
        meshTransform(grid, spec, G, withEnergy);
        if (prm.P == 5)
            interpolateForces<5><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, grid, fslot);
        else interpolateForces<6><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, grid, fslot);
        if (prm.ljpme) {   // dispersion mesh with weights c, using the same window and plans
            CK(cudaMemsetAsync(grid6, 0, (size_t)ngrid * 4, sMesh));
            spread(grid6, sc6);
            meshTransform(grid6, spec6, G6, withEnergy);
            if (prm.P == 5)
                interpolateForces<5>
                    <<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, grid6, fslot, sc6);
            else
                interpolateForces<6>
                    <<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, grid6, fslot, sc6);
        }
        }
        CK(cudaEventRecord(evMesh, sMesh));
        // The exceptions, and whatever the caller adds to that stream (extra).
        if (exceptionsHere && direct && excNow() > 0)
            exceptionForces<<<(excNow() + 255) / 256, 256, 0, sExc>>>(
                excNow(), ei, ej, eprm, inv, spos, img, fslot, withEnergy ? energy : nullptr, sc6, (float)prm.ljBeta);
        if (extra) extra(sExc);
        CK(cudaEventRecord(evExc, sExc));
        // The pairs. Without them there is no relist; the next evaluation that takes them finds the same atoms past
        // their half skins, against the same references.
        if (direct) {
        if (beforePairs && !first) beforePairs(st);
        if (overflow) {
            flipOverflow<<<(ovCap + 127) / 128, 128, 0, st>>>(overflow, ovCap, inv, slj, ovWork);
            CK(cudaEventRecord(evFlip, st)); CK(cudaStreamWaitEvent(sOvf, evFlip, 0));
            overflowForces<<<std::min((ovCap * 32 + 127) / 128, ovBlocks), 128, 0, sOvf>>>(
                overflow, ovCap, directArgs(), inv, fslot, fallback, ovWork, ljTab, ljCls, ljNc);
            CK(cudaEventRecord(evOvf, sOvf));
        }
        if (besidePairs) besidePairs(st, withEnergy);
        pairs(withEnergy, st);
        if (afterPairs) afterPairs(st, withEnergy);
        if (overflow) {
            CK(cudaStreamWaitEvent(st, evOvf, 0));
            flipOverflow<<<(ovCap + 127) / 128, 128, 0, st>>>(overflow, ovCap, inv, slj);
        }
        }
        CK(cudaStreamWaitEvent(st, evMesh, 0)); CK(cudaStreamWaitEvent(st, evExc, 0));
    }
    // A mesh's spread on sMesh (wt: each slot's weight in place of its charge) through the tiles; a tile past its room
    // adds its lines straight into the mesh.
    void spread(float* g, const float* wt) {
        if (tileless) {
            if (prm.P == 5) spreadDirect<5><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, g, wt);
            else spreadDirect<6><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, g, wt);
            return;
        }
        auto k = prm.P == 5 ? (spreadOne ? spreadTile<5, true> : spreadTile<5>)
                            : (spreadOne ? spreadTile<6, true> : spreadTile<6>);
        if (slabs > 1) {
            if (prm.P == 5)
                slabMarks<5><<<(maxSlots + 255) / 256, 256, 0, sMesh>>>(maxSlots, spos, slotAtom, slabH, smark);
            else slabMarks<6><<<(maxSlots + 255) / 256, 256, 0, sMesh>>>(maxSlots, spos, slotAtom, slabH, smark);
        }
        k<<<ngc * slabs, 256, tileBytes, sMesh>>>(
            ncx, ncy, SPREAD_CG, tileW, colPadStart, colPadEnd, spos, slotAtom, g, spov, wt, slabs, slabH, smark);
    }
    // Double-precision evaluation: forces() with the double kernels, on the same streams with the same joins.
    template <int P> void meshD(double* g, double* G_, cufftDoubleComplex* sp, const float* wt, bool withEnergy) {
        CK(cudaMemsetAsync(g, 0, ngrid * 8, sMesh));
        spreadD<P><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, sposD, slotAtom, g, wt);
        cufftExecD2Z(fwd, g, sp);
        if (withEnergy) applyInfluenceD<true><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G_, sp, energy);
        else applyInfluenceD<false><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G_, sp, energy);
        cufftExecZ2D(inv_, sp, g);
        interpolateD<P><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, sposD, slotAtom, g, fslotD, wt);
    }
    void meshDP(double* g, double* G_, cufftDoubleComplex* sp, const float* wt, bool withEnergy) {
        switch (prm.P) {
        case 5: meshD<5>(g, G_, sp, wt, withEnergy); break;
        case 6: meshD<6>(g, G_, sp, wt, withEnergy); break;
        case 8: meshD<8>(g, G_, sp, wt, withEnergy); break;
        case 10: meshD<10>(g, G_, sp, wt, withEnergy); break;
        default: omm::fail("openmm-opt: double precision's window takes 5, 6, 8 or 10 points, not %d", prm.P);
        }
    }
    void forcesD(bool withEnergy, cudaStream_t st, bool cleared, int parts) {
        const bool direct = parts & 1, mesh = (parts & 2) && meshOn();
        if (!cleared) CK(cudaMemsetAsync(fslotD, 0, maxSlots * sizeof(double4), st));
        if (withEnergy) CK(cudaMemsetAsync(energy, 0, 8, st));
        CK(cudaEventRecord(evFork, st));
        CK(cudaStreamWaitEvent(sMesh, evFork, 0)); CK(cudaStreamWaitEvent(sExc, evFork, 0));
        if (mesh) {
            cufftSetStream(fwd, sMesh); cufftSetStream(inv_, sMesh);
            meshDP(gridD, GD, specD, nullptr, withEnergy);
            if (prm.ljpme) meshDP(grid6D, G6D, spec6D, sc6, withEnergy);
        }
        CK(cudaEventRecord(evMesh, sMesh));
        if (exceptionsHere && direct && excNow() > 0)
            exceptionForces<double><<<(excNow() + 255) / 256, 256, 0, sExc>>>(
                excNow(), ei, ej, eprm, inv, sposD, img, fslotD, withEnergy ? energy : nullptr, sc6, (float)prm.ljBeta);
        if (extra) extra(sExc);
        CK(cudaEventRecord(evExc, sExc));
        if (direct) {
            if (beforePairs) beforePairs(st);
            if (overflow) {
                flipOverflow<<<(ovCap + 127) / 128, 128, 0, st>>>(overflow, ovCap, inv, slj, ovWork);
                CK(cudaEventRecord(evFlip, st)); CK(cudaStreamWaitEvent(sOvf, evFlip, 0));
                overflowForces<double><<<std::min((ovCap * 32 + 127) / 128, ovBlocks), 128, 0, sOvf>>>(
                    overflow, ovCap, directArgs(), inv, fslotD, fallback, ovWork);
                CK(cudaEventRecord(evOvf, sOvf));
            }
            if (besidePairs) besidePairs(st, withEnergy);
            const int gb = (maxGroups * 32 + 127) / 128;
            if (prm.allPairs) {
                AllPairArgs A{n, T, spos, lj, excIdx, excMask, nullptr, sposD, apRun};
                if (withEnergy) allPairForces<true, false, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy);
                else allPairForces<false, false, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy);
            } else if (prm.internalBox) {
                AllPairArgs A{n, T, sysPos, lj, excIdx, excMask, inv, sysPosD, apRun};
                if (withEnergy)
                    groupForcesT<true, true, false, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen,
                        sposD, slj, slotAtom, fslotD, energy, fallback, A, nullptr, govf, dDirect);
                else
                    groupForcesT<false, true, false, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen,
                        sposD, slj, slotAtom, fslotD, energy, fallback, A, nullptr, govf, dDirect);
            } else if (prm.ljpme) {
                if (withEnergy)
                    groupForcesT<true, false, true, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen,
                        sposD, slj, slotAtom, fslotD, energy, nullptr, AllPairArgs{}, sc6, govf, dDirect);
                else
                    groupForcesT<false, false, true, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen,
                        sposD, slj, slotAtom, fslotD, energy, nullptr, AllPairArgs{}, sc6, govf, dDirect);
            } else {
                if (withEnergy)
                    groupForcesT<true, false, false, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen,
                        sposD, slj, slotAtom, fslotD, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
                else
                    groupForcesT<false, false, false, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen,
                        sposD, slj, slotAtom, fslotD, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
            }
            if (afterPairs) afterPairs(st, withEnergy);
            if (overflow) {
                CK(cudaStreamWaitEvent(st, evOvf, 0));
                flipOverflow<<<(ovCap + 127) / 128, 128, 0, st>>>(overflow, ovCap, inv, slj);
            }
        }
        CK(cudaStreamWaitEvent(st, evMesh, 0)); CK(cudaStreamWaitEvent(st, evExc, 0));
    }
    // All pairs, the short way (for a small system, where launches dominate): the exceptions and the pairs from the
    // caller's system-order positions (posq; posqD in double), with no slots to gather into. Forces go into fslot
    // (fslotD), which the caller reads and zeroes, or with fo straight into a caller's fixed-point buffer (OpenMM's).
    void forcesAllPairs(bool withEnergy, cudaStream_t st, const float4* posq, const double4* posqD,
        FixedOut fo = FixedOut{}, const float* qSep = nullptr) {
        if (withEnergy) CK(cudaMemsetAsync(energy, 0, 8, st));
        double* en = withEnergy ? energy : nullptr;
        // The exceptions run beside the pairs on their own stream.
        if (nexc) { CK(cudaEventRecord(evFork, st)); CK(cudaStreamWaitEvent(sExc, evFork, 0)); }
        if (!prm.dbl) {
            if (nexc)
                exceptionForces<float><<<(nexc + 255) / 256, 256, 0, sExc>>>(
                    nexc, ei, ej, eprm, inv, posq, img, fslot, en, nullptr, 0.f, fo);
            const AllPairArgs A{n, T, posq, lj, excIdx, excMask, nullptr, nullptr, apRun, fo, qSep};
            if (qSep) {
                if (prm.allPairsCut) {
                    if (withEnergy) allPairForces<true, true, float, true><<<apGrid, 128, 0, st>>>(A, fslot, energy);
                    else allPairForces<false, true, float, true><<<apGrid, 128, 0, st>>>(A, fslot, energy);
                } else {
                    if (withEnergy) allPairForces<true, false, float, true><<<apGrid, 128, 0, st>>>(A, fslot, energy);
                    else allPairForces<false, false, float, true><<<apGrid, 128, 0, st>>>(A, fslot, energy);
                }
            } else if (prm.allPairsCut) {
                if (withEnergy) allPairForces<true, true><<<apGrid, 128, 0, st>>>(A, fslot, energy);
                else allPairForces<false, true><<<apGrid, 128, 0, st>>>(A, fslot, energy);
            } else {
                if (withEnergy) allPairForces<true, false><<<apGrid, 128, 0, st>>>(A, fslot, energy);
                else allPairForces<false, false><<<apGrid, 128, 0, st>>>(A, fslot, energy);
            }
        } else {
            if (nexc)
                exceptionForces<double><<<(nexc + 255) / 256, 256, 0, sExc>>>(
                    nexc, ei, ej, eprm, inv, posqD, img, fslotD, en, nullptr, 0.f, fo);
            const AllPairArgs A{n, T, posq, lj, excIdx, excMask, nullptr, posqD, apRun, fo};
            if (prm.allPairsCut) {
                if (withEnergy) allPairForces<true, true, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy);
                else allPairForces<false, true, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy);
            } else {
                if (withEnergy) allPairForces<true, false, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy);
                else allPairForces<false, false, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy);
            }
        }
        if (nexc) { CK(cudaEventRecord(evExc, sExc)); CK(cudaStreamWaitEvent(st, evExc, 0)); }
    }
    void pairs(bool withEnergy, cudaStream_t st) {
        if (prm.allPairs) {
            const AllPairArgs A{n, T, spos, lj, excIdx, excMask, nullptr, nullptr, apRun};
            if (withEnergy) allPairForces<true, false><<<apGrid, 128, 0, st>>>(A, fslot, energy);
            else allPairForces<false, false><<<apGrid, 128, 0, st>>>(A, fslot, energy);
            return;
        }
        // The list's kernel; with the caller's fallback flag set it computes every pair within the cutoff instead.
        if (prm.internalBox) {
            const AllPairArgs A{n, T, sysPos, lj, excIdx, excMask, inv, nullptr, apRun};
            if (withEnergy)
                groupForcesT<true, true><<<(maxGroups * 32 + 127) / 128, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl,
                    llen, spos, slj, slotAtom, fslot, energy, fallback, A, nullptr, govf, dDirect);
            else
                groupForcesT<false, true><<<(maxGroups * 32 + 127) / 128, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl,
                    llen, spos, slj, slotAtom, fslot, energy, fallback, A, nullptr, govf, dDirect);
            return;
        }
        if (sorted) {
            const int warps = ncols * (cap / GS), blocks = (warps * 32 + 127) / 128;
            if (withEnergy)
                columnPairs<true><<<blocks, 128, 0, st>>>(
                    ncx, ncy, cap, Rcol, colN, szbin, spos, slj, slotAtom, sexm, fslot, energy);
            else
                columnPairs<false><<<blocks, 128, 0, st>>>(
                    ncx, ncy, cap, Rcol, colN, szbin, spos, slj, slotAtom, sexm, fslot, energy);
            return;
        }
        const int gb = (maxGroups * 32 + 127) / 128;
        if (ljTab && !prm.ljpme) {
            // OpenMM PME: the kernel variant that computes the split from erf.
            if (withEnergy && prm.pme)
                groupForcesT<true, false, false, float, true, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list,
                    lexcl, llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect,
                    ljTab, ljCls, ljNc);
            else if (prm.pme)
                groupForcesT<false, false, false, float, true, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list,
                    lexcl, llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect,
                    ljTab, ljCls, ljNc);
            else if (withEnergy)
                groupForcesT<true, false, false, float, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen,
                    spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect, ljTab, ljCls,
                    ljNc);
            else
                groupForcesT<false, false, false, float, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl,
                    llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect, ljTab,
                    ljCls, ljNc);
            return;
        }
        if (prm.ljpme) {
            if (withEnergy)
                groupForcesT<true, false, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj,
                    slotAtom, fslot, energy, nullptr, AllPairArgs{}, sc6, govf, dDirect);
            else
                groupForcesT<false, false, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj,
                    slotAtom, fslot, energy, nullptr, AllPairArgs{}, sc6, govf, dDirect);
            return;
        }
        if (ownPairs && ownPairs(st, withEnergy)) return;
        // OpenMM PME: the kernel variant that computes the split from erf.
        if (withEnergy && prm.pme)
            groupForcesT<true, false, false, float, false, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl,
                llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
        else if (prm.pme)
            groupForcesT<false, false, false, float, false, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl,
                llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
        else if (withEnergy)
            groupForcesT<true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot,
                energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
        else
            groupForcesT<false><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot,
                energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
    }
    void addForces(float4* f, cudaStream_t st) {
        addSlotForces<<<(maxSlots + 255) / 256, 256, 0, st>>>(maxSlots, slotAtom, fslot, f);
    }
    // Checks the flags every 100th call (this synchronises). Used by the OpenMM plugin, which has no reporting points of
    // its own.
    int checkCount = 0;
    void checkFlagsIfDue(cudaStream_t st) {
        // Skip inside an integrator's graph capture.
        cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs)); if (cs != cudaStreamCaptureStatusNone) return;
        if (++checkCount % 100) return; CK(cudaStreamSynchronize(st)); checkFlags("OpenMM plugin");
    }
    // listsStale: a list overflowed its capacity. This is not an error (its groups were computed directly); the lists
    // are grown to what was wanted plus a quarter and are stale until the next rebuild, so the owner rebuilds and drops
    // graphs holding the old ones. growOnOverflow: the owner rebuilds and recaptures on listsStale.
    bool listsStale = false, growOnOverflow = false, needSetup = false;
    bool growLists() {
        if (!govf || sorted) return false;
        int want = 0; CK(cudaMemcpy(&want, govf + 2 * (size_t)maxGroups + 1, 4, cudaMemcpyDeviceToHost));
        if (want <= lcap) return false;
        // Without growOnOverflow the owner's graphs hold the lists, so they cannot be regrown here.
        if (!growOnOverflow) omm::fail("openmm-opt: a group's list needs %d entries, past %d", want, lcap);
        CK(cudaDeviceSynchronize());
        lcap = ((int)(1.25 * want) + 31) / 32 * 32; hPC->lcap = lcap; uploadPC(0); allocLists();
        CK(cudaMemset(govf + 2 * (size_t)maxGroups + 1, 0, 4)); CK(cudaDeviceSynchronize());
        listsStale = true; return true;
    }
    void checkFlags(const char* where) {
        growLists();
        int a = 0, b = 0;
        CK(cudaMemcpy(&a, ovf, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&b, spov, 4, cudaMemcpyDeviceToHost));
        if (blown) { int z[BLOWN_INTS] = {}; CK(cudaMemcpy(z, blown, sizeof z, cudaMemcpyDeviceToHost));
            if (z[0]) {
                const int o[BLOWN_INTS] = {};
                CK(cudaMemcpy(blown, o, sizeof o, cudaMemcpyHostToDevice));
                // Report which atom, where, and against what: a NaN, a jump of a whole box (image bookkeeping), or a
                // real flight.
                float f[6]; std::memcpy(f, z + 2, sizeof f);
                const double d[3] = {f[0] - f[3], f[1] - f[4], f[2] - f[5]};
                const double dist = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                char what[200];
                std::snprintf(what, sizeof what, "%s", !std::isfinite(dist) ? "not a number" : "far from it");
                if (std::isfinite(dist)) {
                    bool image = true;
                    for (int k = 0; k < 3; k++) {
                        const double s = d[k] / width(k);
                        image &= std::fabs(s - std::round(s)) < 0.05;
                    }
                    if (image) std::snprintf(what, sizeof what, "a whole box away: an image's shift, not a flight");
                }
                omm::fail(
                    "openmm-opt (%s): a particle's position is not a number, or it moved more than half the box between two builds of the pair list - the simulation is unstable (the time step, the constraints, the starting structure) [atom %d at (%.4g, %.4g, %.4g), the list's reference (%.4g, %.4g, %.4g), %.4g nm (%s); box %.4f x %.4f x %.4f nm]",
                    where, z[1], f[0], f[1], f[2], f[3], f[4], f[5], dist, what, width(0), width(1), width(2));
            }
        }
        // A layout past its room (a column beyond what its sort takes, or slots beyond theirs) was not taken
        // (layoutCommit). For an owner that can, the engine is set up again for where the atoms are (needSetup).
        if (growOnOverflow && ((a >= 500000 && a < 600000) || (a >= 200000 && a < 300000))) {
            int z = 0;
            CK(cudaMemcpy(ovf, &z, 4, cudaMemcpyHostToDevice));
            needSetup = listsStale = true;
            a = 0;
        }
        if (a >= 800000) {
            omm::fail(
                "openmm-opt (%s): a column takes %d atoms, past its %d (the sorted layout: narrower columns, --col)",
                where, a - 800000, cap);
        }
        if (a >= 700000) {
            omm::fail("openmm-opt (%s): %d atoms moved into one column in a step, past %d", where, a - 700000, SINB);
        }
        if (a >= 500000) {
            omm::fail(
                "openmm-opt (%s): the columns need more slots than the %d allocated (many gaps in z: groups closed early)",
                where, maxSlots);
        }
        if (a >= 400000) {
            omm::fail("openmm-opt (%s): an atom's exception partners span more than %d groups", where, EXG);
        }
        if (a >= 200000) { omm::fail("openmm-opt (%s): a column holds %d atoms, past %d", where, a - 200000, COLMAX); }
        if (a >= 100000) {
            omm::fail("openmm-opt (%s): a group has %d candidate groups, past %d", where, a - 100000, GCAP);
        }
        if (a) { omm::fail("openmm-opt (%s): a group's list needs %d entries, past %d", where, a, lcap); }
        // A spread tile past its room spread straight into the mesh; a re-sort brings the atoms back to their columns.
        if (b >= 300000) { int z = 0; CK(cudaMemcpy(spov, &z, 4, cudaMemcpyHostToDevice)); listsStale = true; }

    }
};

}  // namespace omm
