// openmm-opt CPU: LangevinMiddleIntegrator's step on OpenMM's CPU platform in one region of its thread pool.
//
// OpenMM's step (CpuLangevinMiddleDynamics with ReferenceLangevinMiddleDynamics::update) runs each of its phases as a
// region of its own - three updates, and SETTLE on the velocities and on the positions - and constrains the rest
// (CCMA) on one thread between them, with every other thread asleep. Waking the pool costs tens of microseconds a
// region, which is most of the step's time at many threads. Here the same phases, the same arithmetic, run in one
// region with a spin barrier between them; CCMA runs on thread 0 while the others start on SETTLE's water clusters (the
// two never share an atom). The constraint solvers are OpenMM's own (ReferenceConstraints, built from the System as
// the platform builds its own), SETTLE's clusters cut into blocks as CpuSETTLE cuts them.
//
// The random numbers are made as the platform's CpuRandom makes them (an SFMT stream per thread, seeded by the same
// generator from the integrator's seed; the polar Box-Muller transform), an atom range per thread as OpenMM's: the
// trajectory is the same in distribution as OpenMM's, not to the bit. Each thread's stream and spare Gaussian sit in a
// cache line of their own: CpuRandom keeps every thread's spare in one shared array, and at many threads the writes to
// it cost more than the numbers.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/System.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/ThreadPool.h"
#include "openmm/kernels.h"
#include "CpuKernelFactory.h"
#include "CpuPlatform.h"
#include "ReferenceCCMAAlgorithm.h"
#include "ReferenceConstraints.h"
#include "ReferencePlatform.h"
#include "ReferenceSETTLEAlgorithm.h"
#include "ReferenceVirtualSites.h"
#include "SimTKOpenMMRealType.h"
#include "openmm/internal/OSRngSeed.h"
#include "sfmt/SFMT.h"

using namespace OpenMM;
using std::vector;

namespace {

struct Barrier {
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

std::atomic<int> integratorOn{1};    // ommCpuSetIntegrator
// thread 0's time in each phase (ns, ommCpuIntegratorStats): velocities, their constraints (CCMA [6] within), the
// drift and thermostat, the positions' constraints (CCMA [7] within), the last update; [5] the whole step
double phaseNs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
// The virtual sites' positions, by the call this OpenMM's own integrators make: a member taking the box (8.4 on), a
// member without it (8.2, 8.3), or a static function (8.1, whose PlatformData has no virtualSites). Overload resolution
// picks the first that compiles: int binds 0 exactly, long by conversion, the ellipsis last.
template <class PD>
auto virtualSitePositions(PD& d, const System& system, vector<Vec3>& x, int)
        -> decltype(d.virtualSites->computePositions(system, x, d.periodicBoxVectors), void()) {
    d.virtualSites->computePositions(system, x, d.periodicBoxVectors);
}
template <class PD>
auto virtualSitePositions(PD& d, const System& system, vector<Vec3>& x, long)
        -> decltype(d.virtualSites->computePositions(system, x), void()) {
    d.virtualSites->computePositions(system, x);
}
template <class PD, class VS = ReferenceVirtualSites>
void virtualSitePositions(PD&, const System& system, vector<Vec3>& x, ...) {
    VS::computePositions(system, x);
}

struct alignas(64) Gaussians {
    OpenMM_SFMT::SFMT sfmt;
    float spare = 0;
    bool haveSpare = false;
    float next() {
        if (haveSpare) { haveSpare = false; return spare; }
        float x, y, r2;
        do {
            x = 2.0f*(float) genrand_real2(sfmt) - 1.0f;
            y = 2.0f*(float) genrand_real2(sfmt) - 1.0f;
            r2 = x*x + y*y;
        } while (r2 >= 1.0f || r2 == 0.0f);
        const float m = sqrtf((-2.0f*logf(r2))/r2);
        spare = y*m; haveSpare = true;
        return x*m;
    }
};

inline double nowNs() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

class LangevinMiddleKernel : public IntegrateLangevinMiddleStepKernel {
public:
    LangevinMiddleKernel(std::string name, const Platform& platform, CpuPlatform::PlatformData& data) :
            IntegrateLangevinMiddleStepKernel(name, platform), data(data) {
    }

    void initialize(const System& system, const LangevinMiddleIntegrator& integrator) override {
        n = system.getNumParticles();
        masses.resize(n); invMass.resize(n);
        for (int i = 0; i < n; i++) {
            masses[i] = system.getParticleMass(i);
            invMass[i] = masses[i] == 0 ? 0.0 : 1/masses[i];
        }
        data.random.initialize(integrator.getRandomNumberSeed(), data.threads.getNumThreads());
        {   // as CpuRandom::initialize seeds its streams
            const int nt = data.threads.getNumThreads();
            unsigned int r = (unsigned int) integrator.getRandomNumberSeed();
            if (r == 0) r = (unsigned int) osrngseed();
            gauss.clear();
            for (int i = 0; i < nt; i++) {
                r = (1664525*r + 1013904223) & 0xFFFFFFFF;
                gauss.emplace_back(new Gaussians());
                init_gen_rand(r, gauss.back()->sfmt);
            }
        }
        constraints.reset(new ReferenceConstraints(system));
        settleBlocks.clear();
        if (constraints->settle != nullptr) {
            const ReferenceSETTLEAlgorithm& settle = *static_cast<ReferenceSETTLEAlgorithm*>(constraints->settle);
            const long long clusters = settle.getNumClusters();
            const int blocks = 10*data.threads.getNumThreads();
            for (int b = 0; b < blocks; b++) {
                const int start = (int) (b*clusters/blocks), end = (int) ((b+1)*clusters/blocks);
                if (start == end) continue;
                vector<int> a1(end-start), a2(end-start), a3(end-start);
                vector<double> d1(end-start), d2(end-start);
                for (int c = start; c < end; c++)
                    settle.getClusterParameters(c, a1[c-start], a2[c-start], a3[c-start], d1[c-start], d2[c-start]);
                settleBlocks.emplace_back(new ReferenceSETTLEAlgorithm(a1, a2, a3, d1, d2, masses));
            }
        }
        hasVirtualSites = false;
        for (int i = 0; i < n; i++) if (system.isVirtualSite(i)) hasVirtualSites = true;
        xPrime.assign(n, Vec3()); oldx.assign(n, Vec3());
    }

    void execute(ContextImpl& context, const LangevinMiddleIntegrator& integrator) override {
        ReferencePlatform::PlatformData* ref = reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
        vector<Vec3>& x = *ref->positions;
        vector<Vec3>& v = *ref->velocities;
        const vector<Vec3>& f = *ref->forces;
        const double dt = integrator.getStepSize(), halfdt = 0.5*dt, tol = integrator.getConstraintTolerance();
        const double kT = BOLTZ*integrator.getTemperature();
        const double vscale = std::exp(-dt*integrator.getFriction()), noisescale = std::sqrt(1 - vscale*vscale);
        ReferenceConstraintAlgorithm* ccma = constraints->ccma;
        const int nt = data.threads.getNumThreads();
        barrier.reset(nt);
        nextVel = 0; nextPos = 0;
        const double t0 = nowNs();
        double st[6];
        data.threads.execute([&] (ThreadPool&, int t) {
            if (t == 0) st[0] = nowNs();
            const int a0 = (int) ((long long) t*n/nt), a1 = (int) ((long long) (t+1)*n/nt);
            // velocities from the forces; constrained
            for (int i = a0; i < a1; i++)
                if (invMass[i] != 0.0) v[i] += f[i]*(dt*invMass[i]);
            barrier.wait();
            if (t == 0) st[1] = nowNs();
            if (t == 0 && ccma != nullptr) { const double c0 = nowNs(); ccma->applyToVelocities(x, v, invMass, tol); phaseNs[6] += nowNs() - c0; }
            for (int b = nextVel++; b < (int) settleBlocks.size(); b = nextVel++)
                settleBlocks[b]->applyToVelocities(x, v, invMass, tol);
            barrier.wait();
            if (t == 0) st[2] = nowNs();
            // half a step of drift, the thermostat, half a step of drift; constrained
            for (int i = a0; i < a1; i++) {
                if (invMass[i] != 0.0) {
                    Vec3 xp = x[i] + v[i]*halfdt;
                    Gaussians& g = *gauss[t];
                    const float g0 = g.next(), g1 = g.next(), g2 = g.next();
                    const Vec3 noise(g0, g1, g2);
                    v[i] = vscale*v[i] + noisescale*std::sqrt(kT*invMass[i])*noise;
                    xp += v[i]*halfdt;
                    xPrime[i] = xp;
                    oldx[i] = xp;
                }
                else xPrime[i] = x[i];
            }
            barrier.wait();
            if (t == 0) st[3] = nowNs();
            if (t == 0 && ccma != nullptr) { const double c0 = nowNs(); ccma->apply(x, xPrime, invMass, tol); phaseNs[7] += nowNs() - c0; }
            for (int b = nextPos++; b < (int) settleBlocks.size(); b = nextPos++)
                settleBlocks[b]->apply(x, xPrime, invMass, tol);
            barrier.wait();
            if (t == 0) st[4] = nowNs();
            // the constraints' share of the motion into the velocities; the new positions
            for (int i = a0; i < a1; i++)
                if (invMass[i] != 0.0) {
                    v[i] += (xPrime[i] - oldx[i])/dt;
                    x[i] = xPrime[i];
                }
            if (t == 0) st[5] = nowNs();
        });
        data.threads.waitForThreads();
        for (int k = 0; k < 5; k++) phaseNs[k] += st[k+1] - st[k];
        phaseNs[5] += nowNs() - t0;
        if (hasVirtualSites) virtualSitePositions(*ref, context.getSystem(), x, 0);
        ref->time += dt;
        ref->stepCount++;
    }

    double computeKineticEnergy(ContextImpl& context, const LangevinMiddleIntegrator& integrator) override {
        const vector<Vec3>& v = *reinterpret_cast<ReferencePlatform::PlatformData*>(context.getPlatformData())->velocities;
        double e = 0;
        for (int i = 0; i < n; i++) if (masses[i] > 0) e += masses[i]*v[i].dot(v[i]);
        return 0.5*e;
    }

private:
    CpuPlatform::PlatformData& data;
    int n = 0;
    vector<double> masses, invMass;
    std::unique_ptr<ReferenceConstraints> constraints;
    vector<std::unique_ptr<ReferenceSETTLEAlgorithm> > settleBlocks;
    bool hasVirtualSites = false;
    vector<Vec3> xPrime, oldx;
    Barrier barrier;
    std::atomic<int> nextVel{0}, nextPos{0};
    vector<std::unique_ptr<Gaussians>> gauss;    // one per thread
};

// the step here, or OpenMM's own kernel when it is off (ommCpuSetIntegrator(0)) for the Contexts made then
class LangevinMiddleFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        CpuPlatform::PlatformData& data = CpuPlatform::getPlatformData(context);
        if (integratorOn.load() == 0) return CpuKernelFactory().createKernelImpl(name, platform, context);
        return new LangevinMiddleKernel(name, platform, data);
    }
};
}

// LangevinMiddleIntegrator's step here on the CPU platform (called by OmmCpu.cpp's install)
void ommCpuInstallIntegrator(Platform& cpu) {
    cpu.registerKernelFactory(IntegrateLangevinMiddleStepKernel::Name(), new LangevinMiddleFactory());
}

// the step here (1) or OpenMM's (0), for Contexts made from now on
extern "C" void ommCpuSetIntegrator(int on) { integratorOn = on ? 1 : 0; }

// thread 0's time in the step's phases since the last reset (ns; phaseNs)
extern "C" void ommCpuIntegratorStats(double* out, int reset) { for (int k = 0; k < 8; k++) { out[k] = phaseNs[k]; if (reset) phaseNs[k] = 0; } }
