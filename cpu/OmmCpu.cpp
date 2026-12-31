// libOpenMMOptCPU: a faster neighbor list for OpenMM's CPU platform, and control of the list's padding on a live
// Context.
//
// OpenMM's CPU platform keeps one neighbor list per Context (PlatformData::neighborList), read by the NonbondedForce,
// CustomNonbondedForce and GBSA kernels. Atoms are in Hilbert-curve order, cut into blocks of the vector width; each
// block lists the atoms (from this or earlier blocks) within the padded cutoff, with a bit mask of block atoms to skip
// (CpuNeighborList.h).
//
// This library registers a forces-and-energy kernel factory on the CPU platform. The kernel wraps OpenMM's own kernel
// and hides the list from it while it runs, so the rebuild test and the build happen here, filling the same list:
//   - Atom order is the same (OpenMM's Hilbert key over a 256^3 grid, ties by index), so the blocks are the same.
//   - Blocks, not atoms, are looked up in a grid of block centers (cells about half the padded cutoff). A candidate
//     block whose bounding box is within the padded cutoff is tested atom by atom, and an atom is listed if any atom
//     of the block is within the padded cutoff of it. This lists fewer pairs than OpenMM, which tests each atom only
//     against the block's bounding box. The widest 1% of blocks (curve jumps) stay out of the grid and are tested by
//     the nearest image of their center.
//   - Each thread builds a block's list in its own buffers and copies it in once, so threads do not share cache lines.
//   - Exclusions come from flat per-atom arrays via a table of each atom's position in the block's list.
// The list holds every pair within the padded cutoff, as OpenMM's does, so OpenMM's rebuild test keeps it valid.
// Triclinic boxes, and boxes narrower than about three padded cutoffs plus the widest blocks, use OpenMM's build.
//
// Padding: OpenMM's CPU NonbondedForce requests a padding of a quarter of the cutoff
// (CpuCalcNonbondedForceKernel::initialize). It is PlatformData::paddedCutoff - cutoff, which the rebuild test reads
// every step, so a new padding takes effect at the next rebuild.
#include "openmm/Context.h"
#include "openmm/Force.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/ThreadPool.h"
#include "openmm/kernels.h"
#include "openmm/cpu/CpuKernelFactory.h"
#include "openmm/cpu/CpuNeighborList.h"
#include "openmm/cpu/CpuPlatform.h"
#include "FastList.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <set>
#include <vector>

using namespace OpenMM;
using std::vector;

void ommCpuInstallProlate(Platform& cpu);   // OmmCpuProlate.cpp
void ommCpuInstallIntegrator(Platform& cpu);   // OmmCpuIntegrate.cpp

namespace {

std::atomic<int> fastListOn{1};
std::atomic<long long> buildNs{0}, buildCount{0};   // ommCpuListStats

// True if the fast build supports this box (rectangular). build() also refuses a box too narrow for its grid.
bool fastBox(const Vec3* box, bool periodic) {
    if (!periodic) return true;
    return !(box[0][1] != 0 || box[0][2] != 0 || box[1][0] != 0 || box[1][2] != 0 || box[2][0] != 0 || box[2][1] != 0);
}

// Wraps OpenMM's forces kernel. The list is hidden while OpenMM's kernel runs so its own rebuild is skipped; the
// rebuild test and build are done here. Unsupported boxes fall back to CpuNeighborList::computeNeighborList.
class OptForcesKernel : public CalcForcesAndEnergyKernel {
public:
    OptForcesKernel(std::string name, const Platform& platform, CpuPlatform::PlatformData& data, ContextImpl& context) :
            CalcForcesAndEnergyKernel(name, platform), data(data),
            inner(CpuKernelFactory().createKernelImpl(name, platform, context)) {
    }
    void initialize(const System& system) override {
        inner.getAs<CalcForcesAndEnergyKernel>().initialize(system);
        numParticles = system.getNumParticles();
    }
    void beginComputation(ContextImpl& ctx, bool includeForce, bool includeEnergy, int groups) override {
        CalcForcesAndEnergyKernel& k = inner.getAs<CalcForcesAndEnergyKernel>();
        CpuNeighborList* nl = data.neighborList;
        if (nl == nullptr || !(data.cutoff > 0)) {        // no cutoff list: OpenMM handles it
            k.beginComputation(ctx, includeForce, includeEnergy, groups);
            return;
        }
        data.neighborList = nullptr;                      // OpenMM's kernel skips its rebuild when there is no list
        try { k.beginComputation(ctx, includeForce, includeEnergy, groups); }
        catch (...) { data.neighborList = nl; throw; }
        data.neighborList = nl;
        Vec3 box[3];
        ctx.getPeriodicBoxVectors(box[0], box[1], box[2]);
        if (!haveList || needRebuild(box)) {
            float R = (float) data.paddedCutoff;
            auto t0 = std::chrono::steady_clock::now();
            bool done = false;
            if (fastListOn.load() && fastBox(box, data.isPeriodic)) {
                if (!haveExclusions) { list.setExclusions(data.exclusions); haveExclusions = true; }
                done = list.build(*nl, numParticles, &data.posq[0], box, data.isPeriodic, R, data.threads);
            }
            if (!done)
                nl->computeNeighborList(numParticles, data.posq, data.exclusions, box, data.isPeriodic, R, data.threads);
            last.assign(&data.posq[0], &data.posq[0] + 4*numParticles);
            haveList = true;
            buildNs += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            buildCount++;
        }
    }
    double finishComputation(ContextImpl& ctx, bool includeForce, bool includeEnergy, int groups, bool& valid) override {
        return inner.getAs<CalcForcesAndEnergyKernel>().finishComputation(ctx, includeForce, includeEnergy, groups, valid);
    }
private:
    // OpenMM's rebuild test (CpuCalcForcesAndEnergyKernel::beginComputation) on single-precision positions. Uses
    // the nearest image of each displacement because posq is wrapped into the box.
    bool needRebuild(const Vec3* box) {
        const float* p = &data.posq[0];
        double padding = data.paddedCutoff - data.cutoff;
        double close2 = 0.25*padding*padding, far2 = 0.5*padding*padding;
        size_t maxMoved = numParticles/10;
        bool periodic = data.isPeriodic;
        auto delta = [&] (const float* a, const float* b, double* d) {
            for (int q = 0; q < 3; q++) d[q] = (double) a[q] - b[q];
            if (periodic)                                 // reduced box vectors: c, then b, then a
                for (int v = 2; v >= 0; v--) {
                    double s = std::round(d[v]/box[v][v]);
                    for (int q = 0; q < 3; q++) d[q] -= s*box[v][q];
                }
        };
        moved.clear();
        double d[3];
        for (int i = 0; i < numParticles; i++) {
            delta(p+4*i, &last[4*i], d);
            double r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
            if (r2 > close2) {
                moved.push_back(i);
                if (r2 > far2 || moved.size() > maxMoved) return true;
            }
        }
        double cut2 = data.cutoff*data.cutoff, pad2 = data.paddedCutoff*data.paddedCutoff;
        for (size_t i = 1; i < moved.size(); i++)
            for (size_t j = 0; j < i; j++) {
                delta(p+4*moved[i], p+4*moved[j], d);
                if (d[0]*d[0] + d[1]*d[1] + d[2]*d[2] < cut2) {
                    delta(&last[4*moved[i]], &last[4*moved[j]], d);
                    if (d[0]*d[0] + d[1]*d[1] + d[2]*d[2] > pad2) return true;
                }
            }
        return false;
    }
    CpuPlatform::PlatformData& data;
    Kernel inner;
    FastList list;
    vector<float> last;
    vector<int> moved;
    int numParticles = 0;
    bool haveList = false, haveExclusions = false;
};

class OptKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        return new OptForcesKernel(name, platform, CpuPlatform::getPlatformData(context), context);
    }
};

bool installed = false;
void install() {
    if (installed) return;
    Platform& cpu = Platform::getPlatformByName("CPU");
    cpu.registerKernelFactory(CalcForcesAndEnergyKernel::Name(), new OptKernelFactory());
    ommCpuInstallProlate(cpu);
    ommCpuInstallIntegrator(cpu);
    installed = true;
}

// Force::getContextImpl is protected; this Force is never added to a System and exists only to call it.
struct ImplOf : public Force {
    static ContextImpl& of(Context& c) { ImplOf f; return f.getContextImpl(c); }
    ForceImpl* createImpl() const override { return nullptr; }
};
CpuPlatform::PlatformData& dataOf(void* context) {
    Context& c = *static_cast<Context*>(context);
    if (c.getPlatform().getName() != "CPU") throw OpenMMException("openmm-opt CPU: this Context is not on the CPU platform");
    return CpuPlatform::getPlatformData(ImplOf::of(c));
}
}

// OpenMM plugin entry points (Platform.loadPluginLibrary). Contexts created afterwards use the kernels here.
extern "C" void registerPlatforms() {}
extern "C" void registerKernelFactories() {
    try { install(); } catch (std::exception&) {}   // no CPU platform
}

// Same as above, for ctypes. Returns 0 on success, or 1 with err filled.
extern "C" int ommCpuInstall(char* err, int errLen) {
    try { install(); return 0; }
    catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}

// Use the fast build (1) or OpenMM's (0) for all Contexts, from their next step.
extern "C" void ommCpuSetFastList(int on) { fastListOn = on ? 1 : 0; }

// Total list build time (s) and build count over all Contexts since the last reset.
extern "C" void ommCpuListStats(double* seconds, long long* builds, int reset) {
    *seconds = buildNs.load()*1e-9; *builds = buildCount.load();
    if (reset) { buildNs = 0; buildCount = 0; }
}

// The list's cutoff and padded cutoff (nm). Returns 0 on success, or 1 with err filled.
extern "C" int ommCpuGetList(void* context, double* cutoff, double* paddedCutoff, char* err, int errLen) {
    try {
        auto& d = dataOf(context);
        *cutoff = d.cutoff; *paddedCutoff = d.paddedCutoff;
        return 0;
    } catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}

// Set the list's padding (nm beyond the cutoff), effective at the next rebuild. Requires a cutoff list and a
// positive padding.
extern "C" int ommCpuSetPadding(void* context, double padding, char* err, int errLen) {
    try {
        auto& d = dataOf(context);
        if (d.neighborList == nullptr || !(d.cutoff > 0)) throw OpenMMException("openmm-opt CPU: this Context has no cutoff list");
        if (!(padding > 0)) throw OpenMMException("openmm-opt CPU: the padding must be above zero");
        d.paddedCutoff = d.cutoff + padding;
        return 0;
    } catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}
