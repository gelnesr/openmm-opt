// openmm-opt's CPU library (libOpenMMOptCPU): a faster neighbor list for OpenMM's CPU platform, and the list's padding
// reachable on a live Context.
//
// The list. OpenMM's CPU platform keeps one neighbor list per Context (PlatformData::neighborList) that its
// NonbondedForce, CustomNonbondedForce and GBSA kernels read: atoms in Hilbert-curve order, cut into blocks of the
// vector width, and for each block the atoms (from this block or earlier ones) within the padded cutoff of it, with a
// bit mask of the block atoms each one must skip (CpuNeighborList.h). CpuCalcForcesAndEnergyKernel::beginComputation
// rebuilds it when atoms have moved far enough. On a desktop CPU with 8 threads the build is about a fifth of the
// step's wall time for DHFR: for each block it walks voxel columns and binary-searches a sorted bin per column, tests
// each candidate atom one at a time against the block's bounding box, and finds the block's exclusions through a
// std::map.
//
// This library registers, on the CPU platform, a factory for the forces-and-energy kernel. Its kernel is OpenMM's
// own (made by OpenMM's factory, driven through the public kernel interface: positions to single precision, forces
// cleared) with the list hidden from it while it runs; the rebuild test (OpenMM's: padding and moved atoms) and the
// build are here, and the build fills the same list object:
//   - the same atom order (OpenMM's Hilbert key over the same 256^3 grid, ties by index), so the blocks are the same;
//   - blocks, not atoms, are looked up: a grid of block centers (cells about half the padded cutoff), each cell's
//     blocks in order, so a block reads only blocks up to itself, the only ones it may list. A candidate block whose
//     bounding box comes within the padded cutoff of this one's is tested atom by atom (block x block, contiguous),
//     and an atom is listed if any atom of the block is within the padded cutoff of it. OpenMM's tests one candidate
//     atom at a time against the block's box and checks atoms only near its edge, so it also lists atoms no block
//     atom is near (fewer pairs here, so the pair kernel is faster too). The widest 1% of blocks (jumps of the
//     curve) stay out of the grid and are tested by the nearest image of their center;
//   - each thread builds a block's list in its own buffers and copies it in once (the lists' vectors sit side by
//     side; growing them from several threads at once shares cache lines between the threads);
//   - exclusions from flat per-atom arrays, set through a table of where each atom sits in the block's list.
// A list from this build holds every pair within the padded cutoff, as OpenMM's does, so the same rebuild test keeps
// it valid the same way. Triclinic boxes, and a box too narrow for the grid (under about three padded cutoffs plus the
// widest blocks), are built with OpenMM's code on the same test.
// DHFR (23,558 atoms), 8 threads, Apple M4 Pro, OpenMM 8.4: a build takes 6.8 ms here against 15.7 ms, about every
// 9.5 steps at 4 fs; 6.25 ms/step against 7.59 ms (1.21x).
//
// The padding. OpenMM's CPU NonbondedForce kernel asks for a list padded by a quarter of the cutoff
// (CpuCalcNonbondedForceKernel::initialize: requestNeighborList(cutoff, 0.25*cutoff, ...)), 0.225 nm at 0.9 nm. It is
// PlatformData::paddedCutoff - cutoff (CpuPlatform.h, public); the rebuild test reads it every step, so a new padding
// takes effect at the next rebuild.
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
// (ommCpuSetFastList: off builds with OpenMM's code, for comparisons)

// does the build here take this box? (rectangular; build() also refuses a box too narrow for its grid)
bool fastBox(const Vec3* box, bool periodic) {
    if (!periodic) return true;
    return !(box[0][1] != 0 || box[0][2] != 0 || box[1][0] != 0 || box[1][2] != 0 || box[2][0] != 0 || box[2][1] != 0);
}

// --- the kernel: OpenMM's (made by its own factory, driven through the public kernel interface), with the list
// built here. OpenMM's kernel never sees the list (it is hidden while it runs), so its own rebuild never runs; the
// test and the build are here. A box the build here does not take (triclinic, or too narrow) is built with OpenMM's
// code (CpuNeighborList::computeNeighborList) on the same test.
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
        if (nl == nullptr || !(data.cutoff > 0)) {        // no list, or the dense one (no cutoff): OpenMM's own
            k.beginComputation(ctx, includeForce, includeEnergy, groups);
            return;
        }
        data.neighborList = nullptr;                      // OpenMM's kernel skips its list with none to build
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
    // OpenMM's test (CpuCalcForcesAndEnergyKernel::beginComputation), on the single-precision positions with the
    // nearest image of each displacement (posq is wrapped into the box, so an atom crossing a face is not a move)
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

// (Force's getContextImpl is protected: a Force that is never added to a System, only to reach it)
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

// OpenMM's plugin entry points (Platform.loadPluginLibrary): the CPU platform's forces kernel becomes the one here,
// for Contexts made from then on
extern "C" void registerPlatforms() {}
extern "C" void registerKernelFactories() {
    try { install(); } catch (std::exception&) {}   // no CPU platform: nothing to do
}

// the same from ctypes. 0 on success; 1 and err filled otherwise
extern "C" int ommCpuInstall(char* err, int errLen) {
    try { install(); return 0; }
    catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}

// the build here (1) or OpenMM's (0), for every Context with the kernel here, from its next step
extern "C" void ommCpuSetFastList(int on) { fastListOn = on ? 1 : 0; }

// time spent building lists (s) and how many, over every Context, since the last call with reset
extern "C" void ommCpuListStats(double* seconds, long long* builds, int reset) {
    *seconds = buildNs.load()*1e-9; *builds = buildCount.load();
    if (reset) { buildNs = 0; buildCount = 0; }
}

// the list's cutoff and padded cutoff (nm). 0 on success; 1 and err filled otherwise
extern "C" int ommCpuGetList(void* context, double* cutoff, double* paddedCutoff, char* err, int errLen) {
    try {
        auto& d = dataOf(context);
        *cutoff = d.cutoff; *paddedCutoff = d.paddedCutoff;
        return 0;
    } catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}

// set the list's padding (nm past the cutoff): from the next rebuild on. A Context with no cutoff (no list to pad)
// or a padding not above zero is refused
extern "C" int ommCpuSetPadding(void* context, double padding, char* err, int errLen) {
    try {
        auto& d = dataOf(context);
        if (d.neighborList == nullptr || !(d.cutoff > 0)) throw OpenMMException("openmm-opt CPU: this Context has no cutoff list");
        if (!(padding > 0)) throw OpenMMException("openmm-opt CPU: the padding must be above zero");
        d.paddedCutoff = d.cutoff + padding;
        return 0;
    } catch (std::exception& e) { snprintf(err, errLen, "%s", e.what()); return 1; }
}
