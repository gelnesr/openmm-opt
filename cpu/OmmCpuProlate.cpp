// openmm-opt CPU: the prolate split for a NonbondedForce on OpenMM's CPU platform - the same sum the GPU engine computes
// at its default (src/nonbonded.cuh, src/prolate.h, src/mesh.cuh, src/shortrange.cuh), in place of OpenMM's PME:
//
//   Coulomb, real space to rcC = 0.7 nm:  qq k (1/r - Pg(u)/rcC), u = (r/rcC)^2, Pg the split's polynomial (degree 7:
//                                         smoothSplit(c 10.5, 1, 7), its value and first derivative zero at rcC)
//   Lennard-Jones to the force's cutoff:  OpenMM's (Lorentz-Berthelot, its switching function if on, its dispersion
//                                         correction); a pair reaches past rcC only if both atoms have LJ
//   the mesh:                             charges spread with a prolate window (P 6 points an axis, psi_0 of c1 13),
//                                         n = ceil(c L / (pi rcC)) points an axis rounded up to 2,3,5,7-smooth;
//                                         E = 1/2 sum_k G |B_k|^2, G = k 4 pi / k^2 chihat(|k| rcC) / (V (Wx Wy Wz)^2)
//   each exception (every excluded pair): its own Coulomb (full 1/r) and LJ, minus the mesh's share of the pair
//                                         (qi qj k Pg(u)/rcC inside rcC, qi qj k / r past it)
//   self, background:                     -k chi(0)/rcC sum q^2;  -k Q^2 / (2V) 2 pi rcC^2 <x^2>_chi
// OpenMM's groups: the pairs, exceptions and dispersion correction are direct space; the mesh, self and background
// energies reciprocal (as OpenMM's CPU kernel puts its PME self energy).
//
// Where the GPU engine takes the split by default: PME, a cutoff of 0.9 nm or more, an Ewald tolerance of 4e-4 to 6e-4.
// Anything else - another method, LJPME, parameter offsets, a triclinic box, another tolerance - is OpenMM's own
// kernel, as is every NonbondedForce when OPENMM_OPT_ELECTROSTATICS=pme.
#include <chrono>
#include "openmm/NonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include "openmm/internal/ThreadPool.h"
#include "openmm/internal/vectorize.h"
#include "openmm/kernels.h"
#include "openmm/cpu/CpuKernelFactory.h"
#include "openmm/cpu/CpuPlatform.h"
#include "ReferencePlatform.h"
#include "FastList.h"
#include "../src/prolate.h"
#include <atomic>
#include <thread>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace {
using namespace OpenMM;
using std::vector;
typedef std::complex<double> cd;

constexpr double K_COUL = 138.93545764438198;   // OpenMM's 1/(4 pi eps0), kJ nm / (mol e^2) (src/shortrange.cuh)
constexpr int NPG = 8;                          // Pg's terms (degree 7 in u)
constexpr int NWIN = 9;                         // the window's terms (degree 8 in u)
constexpr int PS = 6;                           // the window's points an axis (P), fixed so the mesh loops unroll

// --- a complex FFT of any size (mixed radix, recursive; the mesh's sizes are 2,3,5,7-smooth). Unnormalised both ways
struct FFT1 {
    int n = 0;
    vector<int> f;      // factors
    vector<cd> w;       // e^{-2 pi i j / n}
    void init(int size) {
        n = size; f.clear();
        int v = n;
        for (int p : {4, 2, 3, 5, 7}) while (v % p == 0) { f.push_back(p); v /= p; }
        for (int p = 11; v > 1; p += 2) while (v % p == 0) { f.push_back(p); v /= p; }
        w.resize(n);
        for (int j = 0; j < n; j++) w[j] = std::polar(1.0, -2*M_PI*j/n);
    }
    // out = DFT of in (stride is), length m = n / step; sign: -1 forward, +1 inverse
    void rec(const cd* in, int is, cd* out, int m, int fi, int step, bool inv) const {
        if (m == 1) { out[0] = in[0]; return; }
        const int p = f[fi], q = m/p;
        for (int r = 0; r < p; r++) rec(in + r*is, is*p, out + r*q, q, fi+1, step*p, inv);
        cd t[16];
        vector<cd> tv;
        cd* tp = t;
        if (p > 16) { tv.resize(p); tp = tv.data(); }
        for (int k = 0; k < q; k++) {
            for (int r = 0; r < p; r++) {
                cd v = w[((size_t) r*k*step) % n];
                tp[r] = out[r*q+k] * (inv ? std::conj(v) : v);
            }
            if (p == 2) { out[k] = tp[0] + tp[1]; out[q+k] = tp[0] - tp[1]; continue; }
            if (p == 4) {
                cd a = tp[0] + tp[2], b = tp[0] - tp[2], c = tp[1] + tp[3], d = (tp[1] - tp[3]) * (inv ? cd(0, 1) : cd(0, -1));
                out[k] = a + c; out[q+k] = b + d; out[2*q+k] = a - c; out[3*q+k] = b - d;
                continue;
            }
            for (int s = 0; s < p; s++) {
                cd acc = 0;
                for (int r = 0; r < p; r++) {
                    cd v = w[((size_t) r*s*q*step) % n];
                    acc += tp[r] * (inv ? std::conj(v) : v);
                }
                out[s*q+k] = acc;
            }
        }
    }
    void run(cd* data, int stride, cd* a, cd* b, bool inv) const {   // in place along a strided line (a, b: n scratch)
        for (int i = 0; i < n; i++) a[i] = data[(size_t) i*stride];
        rec(a, 1, b, n, 0, 1, inv);
        for (int i = 0; i < n; i++) data[(size_t) i*stride] = b[i];
    }
    // the same transform over n elements that are rows of W contiguous values (element i at in + i*is): every
    // butterfly runs along whole rows, so the loops are contiguous. out: n*W; tmp: p*W for the largest odd radix
    void recRows(const cd* in, size_t is, cd* out, int m, int fi, int step, bool inv, int W, cd* tmp) const {
        if (m == 1) { std::memcpy(out, in, sizeof(cd)*W); return; }
        const int p = f[fi], q = m/p;
        for (int r = 0; r < p; r++) recRows(in + r*is, is*p, out + (size_t) r*q*W, q, fi+1, step*p, inv, W, tmp);
        const double sg = inv ? -1 : 1;
        for (int k = 0; k < q; k++) {
            double* row[16];
            for (int r = 0; r < p; r++) {
                row[r] = (double*) (out + (size_t) (r*q+k)*W);
                if (r == 0 || k == 0) continue;
                const cd v = w[((size_t) r*k*step) % n];
                const double c = v.real(), d = sg*v.imag();
                double* x = row[r];
                for (int j = 0; j < 2*W; j += 2) { const double a = x[j], b = x[j+1]; x[j] = a*c - b*d; x[j+1] = a*d + b*c; }
            }
            if (p == 2) {
                double *x = row[0], *y = row[1];
                for (int j = 0; j < 2*W; j++) { const double a = x[j], b = y[j]; x[j] = a + b; y[j] = a - b; }
            }
            else if (p == 4) {
                double *x0 = row[0], *x1 = row[1], *x2 = row[2], *x3 = row[3];
                for (int j = 0; j < 2*W; j += 2) {
                    const double ar = x0[j] + x2[j], ai = x0[j+1] + x2[j+1], br = x0[j] - x2[j], bi = x0[j+1] - x2[j+1];
                    const double cr = x1[j] + x3[j], ci = x1[j+1] + x3[j+1], er = x1[j] - x3[j], ei = x1[j+1] - x3[j+1];
                    const double dr = sg*ei, di = -sg*er;     // (x1 - x3) * (-i sg)
                    x0[j] = ar + cr; x0[j+1] = ai + ci; x1[j] = br + dr; x1[j+1] = bi + di;
                    x2[j] = ar - cr; x2[j+1] = ai - ci; x3[j] = br - dr; x3[j+1] = bi - di;
                }
            }
            else {
                double* t = (double*) tmp;
                for (int s = 0; s < p; s++) {
                    double* o = t + (size_t) 2*s*W;
                    std::memcpy(o, row[0], sizeof(double)*2*W);
                    for (int r = 1; r < p; r++) {
                        const cd v = w[((size_t) r*s*q*step) % n];
                        const double c = v.real(), d = sg*v.imag();
                        const double* x = row[r];
                        for (int j = 0; j < 2*W; j += 2) { o[j] += x[j]*c - x[j+1]*d; o[j+1] += x[j]*d + x[j+1]*c; }
                    }
                }
                for (int s = 0; s < p; s++) std::memcpy(row[s], t + (size_t) 2*s*W, sizeof(double)*2*W);
            }
        }
    }
};

// the 3D real transform, in pieces the mesh step fuses with its other work. R: real nx x ny x nz (z fastest); H: its
// half spectrum nx x ny x nh, nh = nz/2 + 1. Unnormalised both ways.
// One x plane, z and y: forward R -> H, or inverse H -> R. The z lines go two at a time as one complex line
void planeFFT(double* R, cd* H, const FFT1* F, int x, bool inv, cd* a, cd* b, cd* rows, cd* tmp) {
    const int ny = F[1].n, nz = F[2].n, nh = nz/2 + 1;
    double* Rp = R + (size_t) x*ny*nz;
    cd* Hp = H + (size_t) x*ny*nh;
    auto zlines = [&] () {
        for (int y = 0; y < ny; y += 2) {
            const bool two = y+1 < ny;
            double* r0 = Rp + (size_t) y*nz; double* r1 = r0 + nz;
            cd* h0 = Hp + (size_t) y*nh; cd* h1 = h0 + nh;
            if (!inv) {
                for (int j = 0; j < nz; j++) a[j] = cd(r0[j], two ? r1[j] : 0.0);
                F[2].rec(a, 1, b, nz, 0, 1, false);
                for (int k = 0; k < nh; k++) {
                    const cd zk = b[k], zc = std::conj(b[(nz-k) % nz]);
                    h0[k] = 0.5*(zk + zc);
                    if (two) h1[k] = cd(0, -0.5)*(zk - zc);
                }
            }
            else {
                for (int k = 0; k < nz; k++) {
                    const cd xa = k < nh ? h0[k] : std::conj(h0[nz-k]);
                    const cd xb = !two ? cd(0) : k < nh ? h1[k] : std::conj(h1[nz-k]);
                    a[k] = xa + cd(0, 1)*xb;
                }
                F[2].rec(a, 1, b, nz, 0, 1, true);
                for (int j = 0; j < nz; j++) { r0[j] = b[j].real(); if (two) r1[j] = b[j].imag(); }
            }
        }
    };
    auto ylines = [&] () {
        F[1].recRows(Hp, nh, rows, ny, 0, 1, inv, nh, tmp);
        std::memcpy(Hp, rows, sizeof(cd)*ny*nh);
    };
    if (!inv) { zlines(); ylines(); }
    else { ylines(); zlines(); }
}
// a block of W columns (from c0) of the y-z planes, along x: in place (out: nx*W, tmp: 8*W scratch)
void columnFFT(cd* H, const FFT1* F, int c0, int W, bool inv, cd* out, cd* tmp) {
    const int nx = F[0].n, PW = F[1].n*(F[2].n/2 + 1);
    F[0].recRows(H + c0, PW, out, nx, 0, 1, inv, W, tmp);
    for (int x = 0; x < nx; x++) std::memcpy(H + (size_t) x*PW + c0, out + (size_t) x*W, sizeof(cd)*W);
}

// a*b + c and c - a*b, fused where the vector unit has it
inline fvec4 fmadd(fvec4 a, fvec4 b, fvec4 c) {
#if defined(__ARM_NEON)
    return vfmaq_f32(c.val, a.val, b.val);
#else
    return a*b + c;
#endif
}
inline fvec4 fnmadd(fvec4 a, fvec4 b, fvec4 c) {
#if defined(__ARM_NEON)
    return vfmsq_f32(c.val, a.val, b.val);
#else
    return c - a*b;
#endif
}
// the lane mask of a block's four exclusion bits (bit k: lane k), from a table
struct LaneMasks {
    alignas(16) int m[16][4];
    LaneMasks() { for (int b = 0; b < 16; b++) for (int k = 0; k < 4; k++) m[b][k] = (b >> k) & 1 ? -1 : 0; }
};
const LaneMasks laneMasks;
inline ivec4 laneMask(int bits) { return ivec4(laneMasks.m[bits]); }
// (sum x, sum y, sum z, 0) of three vectors
inline fvec4 sum3(fvec4 x, fvec4 y, fvec4 z) {
#if defined(__ARM_NEON)
    return vpaddq_f32(vpaddq_f32(x.val, y.val), vpaddq_f32(z.val, vdupq_n_f32(0.0f)));
#else
    return fvec4(reduceAdd(x), reduceAdd(y), reduceAdd(z), 0.0f);
#endif
}

inline fvec4 horner4(const float* c, int nc, fvec4 u) {
    fvec4 s(c[nc-1]);
    for (int j = nc-2; j >= 0; j--) s = s*u + fvec4(c[j]);
    return s;
}

std::atomic<void*> lastProlate{nullptr};     // the split's kernel that ran last (ommCpuProlateInner)
std::atomic<int> prolateOn{-1};      // ommCpuSetProlate: 1 on, 0 off, -1 from OPENMM_OPT_ELECTROSTATICS

// OpenMM before 8.3 leaves a charged system's neutralising background out of its PME energy (-k pi Q^2 / (2 V alpha^2)
// at the alpha it takes); from 8.3 on it is in. The split's own background term is in here at any version, so before
// 8.3 OpenMM's is taken back out and the energy is the running OpenMM's at the same settings - as the GPU engine does
// (plugin/OmmForce.cu: openmmBackground). Its coefficient of 1/V; zero from 8.3 on. A constant for a box and charge
bool openmmOmitsBackground() {
    static const bool omits = [] {
        int ma = 0, mi = 0;
        std::sscanf(Platform::getOpenMMVersion().c_str(), "%d.%d", &ma, &mi);
        return ma < 8 || (ma == 8 && mi < 3);
    }();
    return omits;
}
double profNs[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
// (ommCpuProlateStats, ns but [6]) 0 spread + exceptions + pairs, 1 fold + transform, 2 columns, 3 transform back,
// 4 gather (as thread 0 sees them), 5 list builds, 6 their count, 7 influence, 8 -, 9 the whole kernel
// a barrier among the threads of one ThreadPool region: a region on OpenMM's pool costs tens of microseconds (each
// thread woken and waited for: ~47 us at 10 threads), a barrier inside one about half a microsecond. It spins a while,
// then yields, so a thread the system has taken off its core holds the others back no longer than it must
struct SpinBarrier {
    std::atomic<int> count{0}, generation{0};
    int n = 1;
    void reset(int threads) { n = threads; count.store(0); }
    void wait() {
        const int g = generation.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
            count.store(0, std::memory_order_relaxed);
            generation.fetch_add(1, std::memory_order_release);
            return;
        }
        for (int spins = 0; generation.load(std::memory_order_acquire) == g; spins++)
            if (spins > 4000) std::this_thread::yield();
    }
};

inline double nowNs() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

class ProlateNonbondedKernel : public CalcNonbondedForceKernel {
public:
    ~ProlateNonbondedKernel() { void* me = this; lastProlate.compare_exchange_strong(me, nullptr); }
    ProlateNonbondedKernel(std::string name, const Platform& platform, CpuPlatform::PlatformData& data, ContextImpl& context) :
            CalcNonbondedForceKernel(name, platform), data(data), context(context), list(4) {
    }

    void initialize(const System& system, const NonbondedForce& force) override {
        if (!takes(system, force)) {
            stock = Kernel(CpuKernelFactory().createKernelImpl(getName(), getPlatform(), context));
            stock.getAs<CalcNonbondedForceKernel>().initialize(system, force);
            return;
        }
        mine = true;
        data.isPeriodic = true;     // as OpenMM's kernel sets for PME: the platform then wraps posq into the box
        n = system.getNumParticles();
        rcLJ = force.getCutoffDistance();
        rcC = 0.7;
        useSwitch = force.getUseSwitchingFunction();
        rsw = force.getSwitchingDistance();
        excPBC = force.getExceptionsUsePeriodicBoundaryConditions();
        padding = 0.4;      // the outer list's (rebuilt about every 35 steps of 4 fs); the pruned list's: innerPad
        readParameters(force);
        dispersion = force.getUseDispersionCorrection() ? NonbondedForceImpl::calcDispersionCorrection(system, force) : 0.0;
        setOpenmmBackground(force);

        // the split (the GPU engine's default: P 6, c 10.5, c1 13)
        const double c = 10.5, c1 = 13.0;
        P = 6;
        split.reset(new omm::Prolate(omm::smoothSplit(c, 1, NPG-1)));
        win.reset(new omm::Prolate(c1, 48, NWIN-1));
        vector<double> pg = split->pg();
        for (int j = 0; j < NPG; j++) {
            pgc[j] = (float) pg[j];
            dpgs[j] = j+1 < NPG ? (float) ((j+1)*pg[j+1]*2/(rcC*rcC*rcC)) : 0.0f;
        }
        for (int j = 0; j < NWIN; j++) {
            winc[j] = (float) win->a[j];
            dwinc[j] = j+1 < NWIN ? (float) ((j+1)*win->a[j+1]) : 0.0f;
        }
        chi0 = split->chi(0);
        x2 = split->x2();
        // the mesh: sized from the starting box, as the GPU engine's (kept through a barostat's moves)
        Vec3 a, b, cc;
        system.getDefaultPeriodicBoxVectors(a, b, cc);
        double len[3] = {a[0], b[1], cc[2]};
        auto smooth = [] (int v) { for (int q : {2, 3, 5, 7}) while (v % q == 0) v /= q; return v == 1; };
        for (int k = 0; k < 3; k++) {
            nm[k] = (int) std::ceil(c*len[k]/(M_PI*rcC));
            while (!smooth(nm[k])) nm[k]++;
            fft[k].init(nm[k]);
        }
        // the window's transform at each mesh frequency, in mesh units: (P/2) int psi(x) cos(pi P f x / n) dx
        for (int k = 0; k < 3; k++) {
            W1[k].resize(nm[k]);
            for (int m = 0; m < nm[k]; m++) {
                int f = m <= nm[k]/2 ? m : m - nm[k];
                W1[k][m] = P/2.0 * win->mass * win->chihat(M_PI*P*std::abs(f)/nm[k]);
            }
        }
        const int nh = nm[2]/2 + 1, off = P/2 - 1;
        real.assign((size_t) nm[0]*nm[1]*nm[2], 0.0);
        half.assign((size_t) nm[0]*nm[1]*nh, cd(0));
        G.assign(half.size(), 0.0);
        for (int k = 0; k < 3; k++) {     // the padded meshes (n + P - 1 an axis) and their points' places on the mesh
            np[k] = nm[k] + P - 1;
            pmap[k].resize(np[k]);
            for (int m = 0; m < np[k]; m++) pmap[k][m] = ((m - off) % nm[k] + nm[k]) % nm[k];
            alias[k].assign(nm[k], vector<int>());
            for (int m = 0; m < np[k]; m++) alias[k][pmap[k][m]].push_back(m);
        }
        padded.assign((size_t) np[0]*np[1]*np[2], 0.0);
        lastBox[0] = lastBox[1] = lastBox[2] = -1;
        last.clear();
    }

    double execute(ContextImpl& ctx, bool includeForces, bool includeEnergy, bool includeDirect, bool includeReciprocal) override {
        if (!mine) return stock.getAs<CalcNonbondedForceKernel>().execute(ctx, includeForces, includeEnergy, includeDirect, includeReciprocal);
        Vec3 box[3];
        ctx.getPeriodicBoxVectors(box[0], box[1], box[2]);
        if (box[0][1] != 0 || box[0][2] != 0 || box[1][0] != 0 || box[1][2] != 0 || box[2][0] != 0 || box[2][1] != 0)
            throw OpenMMException("openmm-opt CPU: the box has become triclinic; the prolate split here takes a rectangular box");
        for (int d = 0; d < 3; d++)
            if (box[d][d] < 2*rcLJ) throw OpenMMException("The periodic box size has decreased to less than twice the nonbonded cutoff.");
        // one region on the thread pool for the whole step: spread, exceptions and pairs (independent of each other),
        // then the mesh's phases, each after a barrier
        const double tk = nowNs();
        const int nt = data.threads.getNumThreads();
        for (int d = 0; d < 3; d++) { L[d] = (float) box[d][d]; invL[d] = 1/L[d]; }
        wantEnergy = includeEnergy;
        lastProlate = this;
        if ((int) sforce.size() != nt) sforce.assign(nt, vector<float>());
        if (includeDirect) prepareDirect(ctx, box);
        if (includeReciprocal) prepareMesh(box);
        ePairs.assign(nt, 0.0); eExc.assign(nt, 0.0); eMesh.assign(nt, 0.0);
        nextPair = 0; nextFold = 0; nextColumn = 0; nextBack = 0;
        barrier.reset(nt);
        double stamp[6];
        data.threads.execute([&] (ThreadPool&, int t) {
            if (t == 0) stamp[0] = nowNs();
            if (includeReciprocal) spreadWork(t);
            if (includeDirect) { exceptionsWork(t); if (wantEnergy) pairsWork<true>(t); else pairsWork<false>(t); }
            if (!includeReciprocal) return;
            barrier.wait(); if (t == 0) stamp[1] = nowNs();
            foldWork(t);
            barrier.wait(); if (t == 0) stamp[2] = nowNs();
            columnWork(t);
            barrier.wait(); if (t == 0) stamp[3] = nowNs();
            backWork(t);
            barrier.wait(); if (t == 0) stamp[4] = nowNs();
            gatherWork(t);
        });
        data.threads.waitForThreads();
        if (includeReciprocal) {
            stamp[5] = nowNs();
            for (int k = 0; k < 5; k++) profNs[k] += stamp[k+1] - stamp[k];
        }
        double energy = 0;
        if (includeDirect) {
            for (int t = 0; t < nt; t++) energy += ePairs[t] + eExc[t];
            energy += dispersion/(box[0][0]*box[1][1]*box[2][2]);
        }
        if (includeReciprocal) {
            double e = 0;
            for (int t = 0; t < nt; t++) e += eMesh[t];
            const double V = box[0][0]*box[1][1]*box[2][2];
            energy += 0.5*e - K_COUL*chi0/rcC*qsq - K_COUL*qsum*qsum/(2*V)*2*M_PI*rcC*rcC*x2   // mesh, self, background
                      - ommBg/V;                                                                // (before 8.3: as OpenMM)
        }
        profNs[9] += nowNs() - tk;
        return energy;
    }

#ifdef OMMCPU_COPY_RANGES   // OpenMM 8.2 on: the changed particles and exceptions (CMakeLists reads kernels.h)
    void copyParametersToContext(ContextImpl& ctx, const NonbondedForce& force, int firstParticle, int lastParticle,
                                 int firstException, int lastException) override {
        if (!mine) {
            stock.getAs<CalcNonbondedForceKernel>().copyParametersToContext(ctx, force, firstParticle, lastParticle, firstException, lastException);
            return;
        }
        copyParameters(ctx, force);
    }
#else                       // OpenMM 8.1: every parameter
    void copyParametersToContext(ContextImpl& ctx, const NonbondedForce& force) override {
        if (!mine) {
            stock.getAs<CalcNonbondedForceKernel>().copyParametersToContext(ctx, force);
            return;
        }
        copyParameters(ctx, force);
    }
#endif
    void copyParameters(ContextImpl& ctx, const NonbondedForce& force) {
        if (force.getNumParticles() != n) throw OpenMMException("updateParametersInContext: The number of particles has changed");
        if (force.getNumExceptions() != (int) ei.size()) throw OpenMMException("updateParametersInContext: The number of exceptions has changed");
        vector<char> oldLJ = hasLJ;
        readParameters(force);
        if (hasLJ != oldLJ) last.clear();                  // a pair's reach may have grown: build the list again
        dispersion = force.getUseDispersionCorrection() ? NonbondedForceImpl::calcDispersionCorrection(ctx.getSystem(), force) : 0.0;
        setOpenmmBackground(force);
    }
    void getPMEParameters(double& alpha, int& nx, int& ny, int& nz) const override {
        if (!mine) { stock.getAs<CalcNonbondedForceKernel>().getPMEParameters(alpha, nx, ny, nz); return; }
        alpha = 0; nx = nm[0]; ny = nm[1]; nz = nm[2];   // (no Gaussian: the prolate split's mesh)
    }
    void getLJPMEParameters(double& alpha, int& nx, int& ny, int& nz) const override {
        if (!mine) { stock.getAs<CalcNonbondedForceKernel>().getLJPMEParameters(alpha, nx, ny, nz); return; }
        alpha = 0; nx = ny = nz = 0;
    }

private:
    // the cases the GPU engine takes the split in by default, here
    static bool takes(const System& system, const NonbondedForce& force) {
        int on = prolateOn.load();
        if (on < 0) {
            const char* e = std::getenv("OPENMM_OPT_ELECTROSTATICS");
            on = !(e && (std::string(e) == "pme" || std::string(e) == "PME"));
        }
        if (!on) return false;
        if (force.getNonbondedMethod() != NonbondedForce::PME) return false;
        if (force.getNumParticleParameterOffsets() > 0 || force.getNumExceptionParameterOffsets() > 0) return false;
        double tol = force.getEwaldErrorTolerance();
        if (force.getCutoffDistance() < 0.9 - 1e-9 || tol < 4e-4 || tol > 6e-4) return false;
        Vec3 a, b, c;
        system.getDefaultPeriodicBoxVectors(a, b, c);
        if (a[1] != 0 || a[2] != 0 || b[0] != 0 || b[2] != 0 || c[0] != 0 || c[1] != 0) return false;
        for (int i = 0; i < system.getNumParticles(); i++) if (system.isVirtualSite(i)) return false;
        return true;
    }

    // OpenMM's background coefficient (openmmOmitsBackground), at the alpha it takes: the given one, or
    // sqrt(-ln(2 tol)) / rc (NonbondedForceImpl::calcPMEParameters)
    void setOpenmmBackground(const NonbondedForce& force) {
        ommBg = 0;
        if (!openmmOmitsBackground()) return;
        double alpha; int gx, gy, gz;
        force.getPMEParameters(alpha, gx, gy, gz);
        if (!(alpha > 0)) alpha = std::sqrt(-std::log(2*force.getEwaldErrorTolerance()))/force.getCutoffDistance();
        ommBg = -K_COUL*M_PI*qsum*qsum/(2*alpha*alpha);
    }

    void readParameters(const NonbondedForce& force) {
        prm.assign(4*n, 0.0f);
        q.assign(n, 0.0);
        hasLJ.assign(n, 0);
        double qs = 0, q2 = 0;
        for (int i = 0; i < n; i++) {
            double qi, sig, eps;
            force.getParticleParameters(i, qi, sig, eps);
            q[i] = qi; qs += qi; q2 += qi*qi;
            prm[4*i] = (float) qi; prm[4*i+1] = (float) (0.5*sig); prm[4*i+2] = (float) std::sqrt(eps);
            hasLJ[i] = eps != 0;
        }
        qsum = qs; qsq = q2;
        int ne = force.getNumExceptions();
        ei.resize(ne); ej.resize(ne); eqq.resize(ne); esig.resize(ne); eeps.resize(ne);
        vector<std::set<int> > ex(n);
        for (int e = 0; e < ne; e++) {
            force.getExceptionParameters(e, ei[e], ej[e], eqq[e], esig[e], eeps[e]);
            ex[ei[e]].insert(ej[e]); ex[ej[e]].insert(ei[e]);
        }
        for (int i = 0; i < n; i++) ex[i].insert(i);
        builder.setExclusions(ex);
    }

    // --- direct space: the pairs, the exceptions, the dispersion correction
    void prepareDirect(ContextImpl& ctx, const Vec3* box) {
        const float* posq = &data.posq[0];
        bool prune = false;
        if (needMove(box, last, padding, listPadding)) {
            const double tb = nowNs();
            builder.build(list, n, posq, box, true, (float) (rcLJ + padding), data.threads, hasLJ.data(), (float) (rcC + padding));
            last.assign(posq, posq + 4*n);
            listCutoff = rcC; listCutoffLJ = rcLJ; listPadding = padding;
            profNs[5] += nowNs() - tb; profNs[6] += 1;
            prune = true;
            const vector<int>& sorted = list.getSortedAtoms();
            const int ns = sorted.size();
            sinv.assign(n, 0);
            for (int i = 0; i < n; i++) sinv[sorted[i]] = i;
            sprm.assign(4*ns, 0.0f);
            for (int i = 0; i < n; i++) for (int k = 0; k < 4; k++) sprm[4*i+k] = prm[4*sorted[i]+k];
            spos.assign(4*ns, 0.0f);
        }
        else prune = needMove(box, pruned, innerPad, prunedPad);
        {   // positions in the list's order (padding atoms: atom 0's, masked)
            const vector<int>& sorted = list.getSortedAtoms();
            const int ns = sorted.size();
            for (int i = 0; i < ns; i++) {
                const float* a = posq + 4*sorted[i];
                float* o = &spos[4*i];
                o[0] = a[0]; o[1] = a[1]; o[2] = a[2];
            }
        }
        if (prune) {
            const double tp = nowNs();
            const int numBlocks = list.getNumBlocks(), nt = data.threads.getNumThreads();
            inJ.resize(numBlocks); inM.resize(numBlocks); inEnd.resize(2*numBlocks);
            if ((int) pruneTmp.size() != nt) pruneTmp.assign(nt, vector<vector<int> >(6));
            nextPrune = 0;
            data.threads.execute([&] (ThreadPool&, int t) { pruneWork(t); });
            data.threads.waitForThreads();
            pruned.assign(posq, posq + 4*n);
            prunedPad = innerPad;
            profNs[10] += nowNs() - tp; profNs[11] += 1;
        }
        exPos = reinterpret_cast<ReferencePlatform::PlatformData*>(ctx.getPlatformData())->positions->data();
    }

    // the inner list: the outer list (FastList, at each pair's cutoff + padding) pruned to each pair's cutoff +
    // innerPad at the prune's positions, and each block's neighbors put in three runs by what the pair can need
    // before the next prune: Coulomb only, Coulomb and LJ, LJ only. A neighbor all of whose lanes are excluded, or
    // that no term can reach, is dropped. Valid while no pair has closed in by more than innerPad (needMove)
    void pruneWork(int t) {
        const float* sp = spos.data();
        const int numBlocks = list.getNumBlocks();
        const vector<int>& sortedAtoms = list.getSortedAtoms();
        const float rC2 = (float) ((rcC + innerPad)*(rcC + innerPad)), rL2 = (float) ((rcLJ + innerPad)*(rcLJ + innerPad));
        const fvec4 Lx(L[0]), Ly(L[1]), Lz(L[2]), iLx(invL[0]), iLy(invL[1]), iLz(invL[2]);
        vector<int>* run = pruneTmp[t].data();
        while (true) {
            int b0 = nextPrune.fetch_add(8);
            if (b0 >= numBlocks) break;
            for (int b = b0; b < std::min(b0+8, numBlocks); b++) {
                const int* atoms = &sortedAtoms[4*b];
                float bxs[4], bys[4], bzs[4], blj[4];
                for (int k = 0; k < 4; k++) {
                    const float* p = &sp[4*(4*b+k)];
                    bxs[k] = p[0]; bys[k] = p[1]; bzs[k] = p[2];
                    blj[k] = (4*b + k < n && hasLJ[atoms[k]]) ? rL2 : 0.0f;
                }
                const fvec4 bx(bxs), by(bys), bz(bzs), bl(blj);
                const vector<int>& nb = list.getBlockNeighbors(b);
                const vector<CpuNeighborList::BlockExclusionMask>& ex = list.getBlockExclusions(b);
                const int nn = nb.size();
                vector<int>& J = inJ[b]; vector<uint8_t>& M = inM[b];
                if ((int) run[0].size() < 4*nn + 4) { run[0].resize(4*nn + 4); run[1].resize(4*nn + 4); }
                int* rj = run[0].data(); int* rm = run[1].data();
                int cnt[4] = {0, 0, 0, 0};
                for (int p = 0; p < nn; p++) {
                    const int m = ex[p] & 15;
                    const int j = sinv[nb[p]];
                    const float* pj = &sp[4*j];
                    fvec4 dx = bx - pj[0], dy = by - pj[1], dz = bz - pj[2];
                    dx = fnmadd(round(dx*iLx), Lx, dx); dy = fnmadd(round(dy*iLy), Ly, dy); dz = fnmadd(round(dz*iLz), Lz, dz);
                    const fvec4 r2 = blend(fmadd(dz, dz, fmadd(dy, dy, dx*dx)), fvec4(1e30f), laneMask(m));
                    const float* q = &sprm[4*j];
                    const int c = (q[0] != 0.0f) & any(r2 < rC2);
                    const int l = (q[2] != 0.0f) & any(r2 < bl);
                    // kind: 0 Coulomb only, 1 both, 2 LJ only, 3 neither (a fourth run, dropped). No branch: one
                    // that waits on the distances would be mispredicted for about a neighbor in four
                    const int kind = (c ^ 1)*2 + (c ? l : (l ^ 1));
                    const int at = kind*nn + cnt[kind];
                    rj[at] = j; rm[at] = m;
                    cnt[kind]++;
                }
                J.resize(cnt[0] + cnt[1] + cnt[2]); M.resize(J.size());
                int o = 0;
                for (int k = 0; k < 3; k++) {
                    for (int i = 0; i < cnt[k]; i++) { J[o + i] = rj[k*nn + i]; M[o + i] = (uint8_t) rm[k*nn + i]; }
                    o += cnt[k];
                    if (k < 2) inEnd[2*b+k] = o;
                }
            }
        }
    }

public:
    // the inner list as (atom, atom, run) triples in OpenMM's numbering, run 0 Coulomb only, 1 both, 2 LJ only
    // (ommCpuProlateInner: a test's check that every pair within its cutoff is listed); the count, at most cap written
    long long dumpInner(int* out, long long cap) const {
        const vector<int>& sorted = list.getSortedAtoms();
        long long c = 0;
        for (int b = 0; b < (int) inJ.size(); b++)
            for (int p = 0; p < (int) inJ[b].size(); p++) {
                const int run = p < inEnd[2*b] ? 0 : p < inEnd[2*b+1] ? 1 : 2;
                for (int k = 0; k < 4; k++) {
                    if (4*b + k >= n || (inM[b][p] >> k & 1)) continue;
                    if (c < cap) { out[3*c] = sorted[4*b+k]; out[3*c+1] = sorted[inJ[b][p]]; out[3*c+2] = run; }
                    c++;
                }
            }
        return c;
    }
private:
    // a run of the inner list against block b's atoms: Coulomb (C) and/or LJ (LJ), the energy too (E). Every
    // constant is a local: the force stores could alias the members it comes from, and would reload it each pair
    template<bool C, bool LJ, bool E, bool SW>
    inline void pairRun(const int* js, const uint8_t* ms, int p0, int p1, fvec4 bx, fvec4 by, fvec4 bz, fvec4 bqk,
                        fvec4 bsig, fvec4 beps, fvec4& fbx, fvec4& fby, fvec4& fbz, fvec4& eacc, float* force) {
        const float* posq = spos.data();
        const float* sp = sprm.data();
        const fvec4 rcC2((float) (rcC*rcC)), rcL2((float) (rcLJ*rcLJ)), invRc((float) (1/rcC)), invRc2((float) (1/(rcC*rcC)));
        const fvec4 swr((float) rsw), invSw(SW ? (float) (1/(rcLJ - rsw)) : 0.0f);
        const fvec4 Lx(L[0]), Ly(L[1]), Lz(L[2]), iLx(invL[0]), iLy(invL[1]), iLz(invL[2]);
        fvec4 dc[NPG], pc[NPG];
        for (int k = 0; k < NPG; k++) { dc[k] = fvec4(dpgs[k]); pc[k] = fvec4(pgc[k]); }
        for (int p = p0; p < p1; p++) {
            const int j = js[p];
            const fvec4 pj(&posq[4*j]);
            fvec4 dx = bx - pj[0], dy = by - pj[1], dz = bz - pj[2];
            dx = fnmadd(round(dx*iLx), Lx, dx); dy = fnmadd(round(dy*iLy), Ly, dy); dz = fnmadd(round(dz*iLz), Lz, dz);
            const fvec4 r2 = fmadd(dz, dz, fmadd(dy, dy, dx*dx));
            const ivec4 excluded = laneMask(ms[p]);
            const fvec4 ir = rsqrt(r2), ir2 = ir*ir;
            const float* rj = &sp[4*j];
            fvec4 fr(0.0f), e(0.0f);
            if (C) {
                const ivec4 inC = r2 < rcC2;
                const fvec4 qq = bqk*rj[0], u = r2*invRc2;
                fvec4 d = dc[NPG-1];
                for (int k = NPG-2; k >= 0; k--) d = fmadd(d, u, dc[k]);
                fr = blendZero(qq*fmadd(ir, ir2, d), inC);
                if (E) {
                    fvec4 g = pc[NPG-1];
                    for (int k = NPG-2; k >= 0; k--) g = fmadd(g, u, pc[k]);
                    e = blendZero(qq*fnmadd(g, invRc, ir), inC);
                }
            }
            if (LJ) {
                const ivec4 inL = r2 < rcL2;
                const fvec4 eps = beps*rj[2];
                const fvec4 sig = bsig + rj[1], sr2 = sig*sig*ir2, sr6 = sr2*sr2*sr2;
                fvec4 elj = 4.0f*eps*(sr6*sr6 - sr6), flj = 24.0f*eps*(2.0f*sr6*sr6 - sr6)*ir2;
                if (SW) {
                    const fvec4 r = r2*ir, x = (r - swr)*invSw;
                    const ivec4 inSw = r > swr;
                    const fvec4 S = 1.0f + x*x*x*(-10.0f + x*(15.0f - 6.0f*x));
                    const fvec4 dS = x*x*(-30.0f + x*(60.0f - 30.0f*x))*invSw;
                    flj = blend(flj, flj*S - elj*dS*ir, inSw);
                    elj = blend(elj, elj*S, inSw);
                }
                fr += blendZero(flj, inL);
                if (E) e += blendZero(elj, inL);
            }
            fr = blend(fr, fvec4(0.0f), excluded);
            if (E) eacc += blend(e, fvec4(0.0f), excluded);
            const fvec4 fx = fr*dx, fy = fr*dy, fz = fr*dz;
            fbx += fx; fby += fy; fbz += fz;
            float* fj = &force[4*j];
            (fvec4(fj) - sum3(fx, fy, fz)).store(fj);
        }
    }

    // the inner list's pairs, blocks taken four at a time from a shared counter
    template<bool E>
    void pairsWork(int t) {
        const float* posq = spos.data();
        const int numBlocks = list.getNumBlocks();
        const vector<int>& sortedAtoms = list.getSortedAtoms();
        vector<float>& sf = sforce[t];
        if (sf.size() != spos.size()) sf.assign(spos.size(), 0.0f);
        float* force = sf.data();
        double eth = 0;     // each block's float sum goes into double: a float total over the thread's blocks
                            // (millions of terms) would lose tens of kJ/mol on a large system
        const float kc = (float) K_COUL;
        while (true) {
            int b0 = nextPair.fetch_add(4);
            if (b0 >= numBlocks) break;
            for (int b = b0; b < std::min(b0+4, numBlocks); b++) {
                const int* atoms = &sortedAtoms[4*b];
                float bxs[4], bys[4], bzs[4], bq[4], bs[4], be[4];
                for (int k = 0; k < 4; k++) {
                    const float* p = &posq[4*(4*b+k)];
                    bxs[k] = p[0]; bys[k] = p[1]; bzs[k] = p[2];
                    const float* r = &sprm[4*(4*b+k)];
                    bq[k] = r[0]*kc; bs[k] = r[1]; be[k] = r[2];
                }
                const fvec4 bx(bxs), by(bys), bz(bzs), bqk(bq), bsig(bs), beps(be);
                fvec4 fbx(0.0f), fby(0.0f), fbz(0.0f), eacc(0.0f);
                const int* js = inJ[b].data(); const uint8_t* ms = inM[b].data();
                const int e0 = inEnd[2*b], e1 = inEnd[2*b+1], e2 = inJ[b].size();
                pairRun<true, false, E, false>(js, ms, 0, e0, bx, by, bz, bqk, bsig, beps, fbx, fby, fbz, eacc, force);
                if (useSwitch) {
                    pairRun<true, true, E, true>(js, ms, e0, e1, bx, by, bz, bqk, bsig, beps, fbx, fby, fbz, eacc, force);
                    pairRun<false, true, E, true>(js, ms, e1, e2, bx, by, bz, bqk, bsig, beps, fbx, fby, fbz, eacc, force);
                }
                else {
                    pairRun<true, true, E, false>(js, ms, e0, e1, bx, by, bz, bqk, bsig, beps, fbx, fby, fbz, eacc, force);
                    pairRun<false, true, E, false>(js, ms, e1, e2, bx, by, bz, bqk, bsig, beps, fbx, fby, fbz, eacc, force);
                }
                if (E) eth += reduceAdd(eacc);
                float ox[4], oy[4], oz[4];
                fbx.store(ox); fby.store(oy); fbz.store(oz);
                for (int k = 0; k < 4; k++) {
                    if (4*b + k >= n) break;
                    float* fa = &force[4*(4*b+k)];
                    fa[0] += ox[k]; fa[1] += oy[k]; fa[2] += oz[k];
                }
            }
        }
        float* tf = &data.threadForce[t][0];
        for (int i = 0; i < n; i++) {
            float* o = &tf[4*sortedAtoms[i]];
            const fvec4 f(&force[4*i]);
            (fvec4(o) + f).store(o);
            fvec4(0.0f).store(&force[4*i]);
        }
        ePairs[t] = eth;
    }

    // each exception: its own Coulomb and LJ, less the mesh's share of the pair; at the atoms' own positions, or the
    // nearest image (setExceptionsUsePeriodicBoundaryConditions) - in double. A thread's share: a fixed range
    void exceptionsWork(int t) {
        const Vec3* pos = exPos;
        const int ne = ei.size(), nt = data.threads.getNumThreads();
        const double rcC2 = rcC*rcC, sp[3] = {L[0], L[1], L[2]};
            float* force = &data.threadForce[t][0];
        double en = 0;
        for (int e = t*ne/nt; e < (t+1)*ne/nt; e++) {
            const int a = ei[e], b = ej[e];
            Vec3 d = pos[a] - pos[b];
            if (excPBC) for (int k = 0; k < 3; k++) d[k] -= sp[k]*std::round(d[k]/sp[k]);
            const double r2 = d.dot(d);
            if (r2 == 0) continue;
            const double ir = 1/std::sqrt(r2), ir2 = ir*ir;
            double ee = 0, fr = 0;
            if (eqq[e] != 0) { ee += K_COUL*eqq[e]*ir; fr += K_COUL*eqq[e]*ir*ir2; }
            if (eeps[e] != 0) {
                const double sr2 = esig[e]*esig[e]*ir2, sr6 = sr2*sr2*sr2;
                ee += 4*eeps[e]*(sr6*sr6 - sr6); fr += 24*eeps[e]*(2*sr6*sr6 - sr6)*ir2;
            }
            const double qm = K_COUL*q[a]*q[b];
            if (qm != 0) {
                if (r2 < rcC2) {
                    const double u = r2/rcC2;
                    double pgv = 0, dpv = 0;
                    for (int j = NPG-1; j >= 0; j--) pgv = pgv*u + (double) pgc[j];
                    for (int j = NPG-1; j >= 0; j--) dpv = dpv*u + (double) dpgs[j];
                    ee -= qm*pgv/rcC; fr += qm*dpv;
                }
                else { ee -= qm*ir; fr -= qm*ir*ir2; }
            }
            en += ee;
            float* fa = &force[4*a]; float* fb = &force[4*b];
            for (int k = 0; k < 3; k++) { fa[k] += (float) (fr*d[k]); fb[k] -= (float) (fr*d[k]); }
        }
        eExc[t] = en;
    }

    // OpenMM's rebuild test (cpu/OmmCpu.cpp), on this list's own reach
    bool needMove(const Vec3* box, const vector<float>& ref, double pad, double refPad) {
        if ((int) ref.size() != 4*n || pad != refPad || (int) last.size() != 4*n) return true;
        const float* p = &data.posq[0];
        const double close2 = 0.25*pad*pad, far2 = 0.5*pad*pad;
        const size_t maxMoved = n/10;
        auto delta = [&] (const float* a, const float* b, double* d) {
            for (int k = 0; k < 3; k++) { d[k] = (double) a[k] - b[k]; d[k] -= box[k][k]*std::round(d[k]/box[k][k]); }
        };
        moved.clear();
        double d[3];
        for (int i = 0; i < n; i++) {
            delta(p+4*i, &ref[4*i], d);
            const double r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
            if (r2 > close2) {
                moved.push_back(i);
                if (r2 > far2 || moved.size() > maxMoved) return true;
            }
        }
        // two moved atoms: a pair now inside its cutoff that the list (built at its cutoff + padding) may not hold
        for (size_t i = 1; i < moved.size(); i++)
            for (size_t j = 0; j < i; j++) {
                const int a = moved[i], b = moved[j];
                const double cut = hasLJ[a] && hasLJ[b] ? listCutoffLJ : listCutoff, reach = cut + pad;
                delta(p+4*a, p+4*b, d);
                if (d[0]*d[0] + d[1]*d[1] + d[2]*d[2] < cut*cut) {
                    delta(&ref[4*a], &ref[4*b], d);
                    if (d[0]*d[0] + d[1]*d[1] + d[2]*d[2] > reach*reach) return true;
                }
            }
        return false;
    }

    // --- reciprocal space: the mesh, the self and background energies
    void influence(const Vec3* box) {
        const double V = box[0][0]*box[1][1]*box[2][2];
        const double tpL[3] = {2*M_PI/box[0][0], 2*M_PI/box[1][1], 2*M_PI/box[2][2]};
        // chihat(k rcC) on a table out to the mesh's largest |k| (linear: ~1e-8 of chihat(0) at 16384 points)
        double kmax = 0;
        for (int d = 0; d < 3; d++) kmax += std::pow(tpL[d]*(nm[d]/2 + 1), 2);
        kmax = std::sqrt(kmax)*rcC*1.01;
        // the table doesn't depend on the box, only its reach does: built once with room for the box to grow 25%
        // (16384 points to this box's reach, as spaced), again only past that (a barostat changes the box often)
        if (chiTab.empty() || kmax > chiKmax) {
            const int NT0 = 16384, NT = NT0*5/4;
            chiKmax = kmax*NT/NT0;
            chiTab.resize(NT+2);
            for (int i = 0; i <= NT+1; i++) chiTab[i] = split->chihat(i*(chiKmax/NT));
        }
        const int NT = (int) chiTab.size() - 2;
        const vector<double>& tab = chiTab;
        const double dk = chiKmax/NT;
        const int nx = nm[0], ny = nm[1], nz = nm[2], nh = nz/2 + 1;
        for (int x = 0; x < nx; x++) {
            const int fx = x <= nx/2 ? x : x - nx;
            for (int y = 0; y < ny; y++) {
                const int fy = y <= ny/2 ? y : y - ny;
                for (int z = 0; z < nh; z++) {
                    const int fz = z;
                    const double kx = tpL[0]*fx, ky = tpL[1]*fy, kz = tpL[2]*fz, k2 = kx*kx + ky*ky + kz*kz;
                    double g = 0;
                    if (k2 > 0) {
                        const double s = std::sqrt(k2)*rcC/dk;
                        const int i = std::min((int) s, NT);
                        const double ch = tab[i] + (s - i)*(tab[i+1] - tab[i]);
                        const double W = W1[0][x]*W1[1][y]*W1[2][z];
                        g = K_COUL*4*M_PI/k2*ch/(V*W*W);
                    }
                    G[((size_t) x*ny + y)*nh + z] = g;
                }
            }
        }
        for (int d = 0; d < 3; d++) lastBox[d] = box[d][d];
    }

    void prepareMesh(const Vec3* box) {
        if (box[0][0] != lastBox[0] || box[1][1] != lastBox[1] || box[2][2] != lastBox[2]) { double ti = nowNs(); influence(box); profNs[7] += nowNs() - ti; }
        const int nt = data.threads.getNumThreads();
        for (int d = 0; d < 3; d++) tm[d] = (float) (nm[d]/box[d][d]);
        wm.resize(3*(size_t) n); ww.resize(3*(size_t) P*n); wd.resize(3*(size_t) P*n);
        if ((int) tgrid.size() != nt) tgrid.assign(nt, vector<double>());
        if ((int) scratch.size() != nt) scratch.assign(nt, vector<cd>());
    }

    // spread: each atom's window (weights and t-derivatives, kept for the gather) onto its thread's padded mesh
    void spreadWork(int t) {
        const float* posq = &data.posq[0];
        const int nt = data.threads.getNumThreads(), NY = np[1], NZ = np[2], off = P/2 - 1;
        vector<double>& g = tgrid[t];
        g.assign(padded.size(), 0.0);
        for (int i = t*n/nt; i < (t+1)*n/nt; i++) {
            const double qi = q[i];
            if (qi == 0) continue;
            const float* p = &posq[4*i];
            int* m = &wm[3*i];
            float* w = &ww[3*(size_t) P*i];
            float* dw = &wd[3*(size_t) P*i];
            for (int d = 0; d < 3; d++) {
                float tt = p[d]*tm[d];
                tt -= nm[d]*std::floor(tt/nm[d]);
                if (!(tt >= 0 && tt < nm[d])) tt = 0;
                const int m0 = (int) std::floor(tt - 0.5f*PS) + 1;
                m[d] = m0 + off;
                for (int a = 0; a < PS; a++) {
                    const float sa = (tt - (float) (m0 + a))*(2.0f/PS), u = sa*sa;
                    float v = 0, dv = 0;
                    if (u < 1) {
                        for (int j = NWIN-1; j >= 0; j--) v = v*u + winc[j];
                        for (int j = NWIN-1; j >= 0; j--) dv = dv*u + dwinc[j];
                        dv *= 2*sa*(2.0f/PS);
                    }
                    w[d*PS+a] = v; dw[d*PS+a] = dv;
                }
            }
            const float *wx = w, *wy = w + PS, *wz = w + 2*PS;
            double* base = g.data() + ((size_t) m[0]*NY + m[1])*NZ + m[2];
            for (int a = 0; a < PS; a++)
                for (int b = 0; b < PS; b++) {
                    const double wab = qi*wx[a]*wy[b];
                    double* row = base + ((size_t) a*NY + b)*NZ;
                    for (int c = 0; c < PS; c++) row[c] += wab*wz[c];
                }
        }
    }

    static constexpr int CW = 32;   // columns per block of the x transform

    // each x plane: the threads' padded meshes folded onto it, then its z and y transforms
    void foldWork(int t) {
        const int nx = nm[0], ny = nm[1], nz = nm[2], nh = nz/2 + 1, nt = data.threads.getNumThreads(), NY = np[1], NZ = np[2];
        vector<cd>& sc = scratch[t];
        sc.resize(2*nz + (size_t) ny*nh + 8*nh + (size_t) nx*CW + 8*CW + std::max(nz, std::max(ny, nx)*CW));
        cd *a = sc.data(), *b = a + nz, *rows = b + nz, *tmp = rows + (size_t) ny*nh;
        while (true) {
            const int x = nextFold.fetch_add(1);
            if (x >= nx) break;
            for (int y = 0; y < ny; y++) {
                double* out = &real[((size_t) x*ny + y)*nz];
                std::fill(out, out + nz, 0.0);
                for (int u = 0; u < nt; u++)
                    for (int px : alias[0][x])
                        for (int py : alias[1][y]) {
                            const double* row = &tgrid[u][((size_t) px*NY + py)*NZ];
                            for (int pz = 0; pz < NZ; pz++) out[pmap[2][pz]] += row[pz];
                        }
            }
            planeFFT(real.data(), half.data(), fft, x, false, a, b, rows, tmp);
        }
    }

    // each block of columns: its x transform, G (and the energy: 1/2 sum_k G |B_k|^2 over the whole spectrum, a
    // half-spectrum point standing for two but at z 0 and nz/2), the x transform back
    void columnWork(int t) {
        const int nx = nm[0], ny = nm[1], nz = nm[2], nh = nz/2 + 1, PW = ny*nh, blocks = (PW + CW - 1)/CW;
        cd *out = scratch[t].data(), *tmp = out + (size_t) nx*CW;
        double e = 0;
        while (true) {
            const int bk = nextColumn.fetch_add(1);
            if (bk >= blocks) break;
            const int c0 = bk*CW, W = std::min(CW, PW - c0);
            columnFFT(half.data(), fft, c0, W, false, out, tmp);
            for (int x = 0; x < nx; x++)
                for (int c = c0; c < c0 + W; c++) {
                    const size_t k = (size_t) x*PW + c;
                    const int z = c % nh;
                    const double g = G[k];
                    e += (z == 0 || 2*z == nz ? 1 : 2)*g*std::norm(half[k]);
                    half[k] *= g;
                }
            columnFFT(half.data(), fft, c0, W, true, out, tmp);
        }
        eMesh[t] = e;
    }

    // each x plane: its y and z transforms back, then its padded copies (the potential the gather reads)
    void backWork(int t) {
        const int nx = nm[0], ny = nm[1], nz = nm[2], nh = nz/2 + 1, NY = np[1], NZ = np[2];
        vector<cd>& sc = scratch[t];
        cd *a = sc.data(), *b = a + nz, *rows = b + nz, *tmp = rows + (size_t) ny*nh;
        while (true) {
            const int x = nextBack.fetch_add(1);
            if (x >= nx) break;
            planeFFT(real.data(), half.data(), fft, x, true, a, b, rows, tmp);
            for (int px : alias[0][x])
                for (int py = 0; py < NY; py++) {
                    const double* in = &real[((size_t) x*ny + pmap[1][py])*nz];
                    double* o = &padded[((size_t) px*NY + py)*NZ];
                    for (int pz = 0; pz < NZ; pz++) o[pz] = in[pmap[2][pz]];
                }
        }
    }

    // gather: F_i = -q_i sum_m grad phi(x_i - m h) c_m
    void gatherWork(int t) {
        const int nt = data.threads.getNumThreads(), NY = np[1], NZ = np[2];
        float* force = &data.threadForce[t][0];
        for (int i = t*n/nt; i < (t+1)*n/nt; i++) {
            const double qi = q[i];
            if (qi == 0) continue;
            const int* m = &wm[3*i];
            const float* w = &ww[3*(size_t) P*i];
            const float* dw = &wd[3*(size_t) P*i];
            const float *wx = w, *wy = w + PS, *wz = w + 2*PS, *dx = dw, *dy = dw + PS, *dz = dw + 2*PS;
            const double* base = padded.data() + ((size_t) m[0]*NY + m[1])*NZ + m[2];
            double gx = 0, gy = 0, gz = 0;
            for (int a = 0; a < PS; a++) {
                double sa = 0, sad = 0, sdy = 0;
                for (int b = 0; b < PS; b++) {
                    const double* row = base + ((size_t) a*NY + b)*NZ;
                    double s0 = 0, s1 = 0;
                    for (int c = 0; c < PS; c++) { s0 += wz[c]*row[c]; s1 += dz[c]*row[c]; }
                    sa += wy[b]*s0; sdy += dy[b]*s0; sad += wy[b]*s1;
                }
                gx += dx[a]*sa; gy += wx[a]*sdy; gz += wx[a]*sad;
            }
            float* f = &force[4*i];
            f[0] -= (float) (qi*gx*tm[0]); f[1] -= (float) (qi*gy*tm[1]); f[2] -= (float) (qi*gz*tm[2]);
        }
    }

    CpuPlatform::PlatformData& data;
    ContextImpl& context;
    Kernel stock;               // OpenMM's kernel, for what is not taken here
    bool mine = false;
    int n = 0, P = PS, nm[3] = {0, 0, 0};
    double rcLJ = 0, rcC = 0.7, rsw = 0, padding = 0.4, listCutoff = 0, listCutoffLJ = 0, listPadding = 0;
    bool useSwitch = false, excPBC = false;
    vector<float> prm;          // per atom: charge, sigma/2, sqrt(epsilon), 0
    vector<double> q;
    vector<char> hasLJ;
    double qsum = 0, qsq = 0, dispersion = 0, chi0 = 0, x2 = 0, ommBg = 0;
    vector<int> ei, ej;
    vector<double> eqq, esig, eeps;
    float pgc[NPG], dpgs[NPG], winc[NWIN], dwinc[NWIN];
    std::unique_ptr<omm::Prolate> split, win;
    FFT1 fft[3];
    vector<double> W1[3], G;
    vector<double> real, padded;        // the mesh; it padded (the potential, for the gather)
    vector<cd> half;                    // its half spectrum
    vector<vector<double> > tgrid;      // each thread's padded mesh (the spread)
    vector<vector<cd> > scratch;        // each thread's transform scratch
    // the step in progress (execute): the box, the mesh scale, shared counters, each thread's energies
    float L[3] = {1, 1, 1}, invL[3] = {1, 1, 1}, tm[3] = {0, 0, 0};
    const Vec3* exPos = nullptr;
    std::atomic<int> nextPair{0}, nextFold{0}, nextColumn{0}, nextBack{0}, nextPrune{0};
    bool wantEnergy = true;
    // the inner list (pruneWork): per block its neighbors and their exclusion bits, the ends of its first two runs
    double innerPad = 0.1, prunedPad = 0;
    vector<float> pruned;               // positions at the last prune
    vector<vector<int> > inJ;
    vector<vector<uint8_t> > inM;
    vector<int> inEnd;
    vector<vector<vector<int> > > pruneTmp;
    // the list's order: OpenMM's atom -> its place; positions and parameters in that order; each thread's forces
    vector<int> sinv;
    vector<float> spos, sprm;
    vector<vector<float> > sforce;
    vector<double> ePairs, eExc, eMesh;
    SpinBarrier barrier;
    int np[3] = {0, 0, 0};
    vector<int> pmap[3];                // padded point -> mesh point, an axis
    vector<vector<int> > alias[3];      // mesh point -> its padded points
    vector<int> wm;                     // per atom: its window's first padded point, an axis
    vector<float> ww, wd;               // per atom: the window's weights and t-derivatives, P an axis
    double lastBox[3];
    vector<double> chiTab;              // chihat(k rcC) at k rcC = i chiKmax / (size - 2)
    double chiKmax = 0;
    CpuNeighborList list;
    FastList builder;
    vector<float> last;
    vector<int> moved;
};

class ProlateFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        return new ProlateNonbondedKernel(name, platform, CpuPlatform::getPlatformData(context), context);
    }
};
}

// the NonbondedForce kernel here on the CPU platform (called by OmmCpu.cpp's install)
void ommCpuInstallProlate(Platform& cpu) {
    cpu.registerKernelFactory(CalcNonbondedForceKernel::Name(), new ProlateFactory());
}

// the prolate split here for NonbondedForces in Contexts made from now on: 1 on, 0 OpenMM's kernel, -1 as
// OPENMM_OPT_ELECTROSTATICS says (pme: OpenMM's; else the split)
extern "C" void ommCpuSetProlate(int on) { prolateOn = on < 0 ? -1 : (on ? 1 : 0); }

extern "C" void ommCpuProlateStats(double* out, int reset) { for (int i = 0; i < 12; i++) { out[i] = profNs[i]; if (reset) profNs[i] = 0; } }

// microbenchmark: the cost of one empty parallel region on OpenMM's ThreadPool, and of a spin barrier among the same threads
extern "C" void ommCpuBenchRegions(int threads, int reps, double* out) {
    OpenMM::ThreadPool pool(threads);
    double t0 = nowNs();
    for (int r = 0; r < reps; r++) { pool.execute([] (OpenMM::ThreadPool&, int) {}); pool.waitForThreads(); }
    out[0] = (nowNs() - t0)/reps;
    std::atomic<int> arrived{0};
    t0 = nowNs();
    pool.execute([&] (OpenMM::ThreadPool&, int) {
        for (int r = 0; r < reps; r++) {
            const int target = (r + 1)*threads;
            arrived.fetch_add(1);
            while (arrived.load(std::memory_order_acquire) < target) {}
        }
    });
    pool.waitForThreads();
    out[1] = (nowNs() - t0)/reps;
}
// the inner list of the split's kernel that ran last (ProlateNonbondedKernel::dumpInner); -1 if none has run
extern "C" long long ommCpuProlateInner(int* out, long long cap) {
    void* k = lastProlate.load();
    return k ? static_cast<const ProlateNonbondedKernel*>(k)->dumpInner(out, cap) : -1;
}
