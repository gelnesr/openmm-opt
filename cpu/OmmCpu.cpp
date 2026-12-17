// openmm-opt's CPU library (libOpenMMOptCPU): settings OpenMM's CPU platform keeps fixed, reachable on a live Context.
//
// First piece: the neighbor list's padding. OpenMM's CPU NonbondedForce kernel asks for a list padded by a quarter of
// the cutoff (CpuCalcNonbondedForceKernel::initialize: requestNeighborList(cutoff, 0.25*cutoff, ...)), 0.225 nm at a
// 0.9 nm cutoff - so the pair kernel walks blocks out to 1.125 nm, (1.125/0.9)^3 = 1.95x the cutoff's volume, most of
// them past the cutoff and masked. A thinner padding means fewer pairs a step and more rebuilds; where they balance
// depends on the system, the step and the machine (the GPU's list is timed for the same reason).
//
// The padding is PlatformData::paddedCutoff - cutoff (CpuPlatform.h, public). The rebuild test reads it every step
// (CpuCalcForcesAndEnergyKernel::beginComputation: an atom past padding/sqrt(2) from where the list was built, or a
// tenth of them past padding/2), so a new padding takes effect at the next rebuild; the list in hand, built with the
// old one, holds every pair the new one would and stays valid until then.
#include "openmm/Context.h"
#include "openmm/Force.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/cpu/CpuPlatform.h"
#include <cstdio>
#include <exception>

using namespace OpenMM;

namespace {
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
