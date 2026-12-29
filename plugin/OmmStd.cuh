// openmm-opt: OpenMM's own NonbondedForce (and, with OpenMM's step hook, LangevinMiddleIntegrator) computed by omm on
// the CUDA platform, so a script that builds a standard System runs omm without changing a line. The plugin registers
// these kernels under OpenMM's names (registerKernelFactories, OmmForce.cu), which replaces the CUDA platform's own;
// each falls back to the CUDA platform's kernel wherever omm would not take the force or the step:
//   - the NonbondedForce (always): omm's (CalcOmmNonbondedKernel, made from the force as OmmNonbondedForce(force) is)
//     on a single-GPU context whose System has no OmmNonbondedForce of its own, the accuracy asked for within omm's
//     reach (as OmmNonbondedForceImpl::initialize decides); otherwise CUDA's own kernel
//   - the LangevinMiddleIntegrator (only built with OMMOPT_HOOKS: an OpenMM whose IntegrateLangevinMiddleStepKernel
//     has executeSteps, patches/openmm-step-hook.patch): omm's step kernel and graphs where the System has a force omm
//     computes and omm's step takes the rest; otherwise CUDA's own kernel. Without the hook, OpenMM's loop takes the
//     steps one at a time and omm's graphs are reached through openmm_opt.LangevinMiddleIntegrator instead
//   - with DeterministicForces set, omm's list timing (tuneList) is off: timing picks settings by the clock, which
//     changes the forces' last digits from run to run
// openmm-opt is under the MIT licence (LICENSE); colabfold-cuda's Beer-Ware notice is kept there.
#pragma once
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include <random>

namespace OmmPlugin {

bool ommStdEligible(const NonbondedForce& f, ContextImpl& context, std::string* why) {
    auto no = [&](const std::string& s) { if (why) *why = s; return false; };
    if (!ommDropIn) return no("drop-in off");
    if (context.getPlatform().getName() != "CUDA") return no("not the CUDA platform");
    auto& data = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
    if (data.contexts.size() != 1) return no("a context over " + std::to_string(data.contexts.size()) + " GPUs");
    const System& system = context.getSystem();
    for (int i = 0; i < system.getNumForces(); i++)
        if (dynamic_cast<const OmmNonbondedForce*>(&system.getForce(i)))
            return no("the System has an OmmNonbondedForce too");
    if (system.getNumParticles() == 0) return no("no particles");
    const int method = f.getNonbondedMethod();
    // (the box's narrowest width: room for a pair list's skin past twice the cutoff - setup's own bound, OmmForce.cu)
    if (f.usesPeriodicBoundaryConditions()) {
        Vec3 a, b, c; system.getDefaultPeriodicBoxVectors(a, b, c);
        const double A = a[0], B = b[1], C = c[2], m10 = -b[0] / (A * B), m20 = (b[0] * c[1] - B * c[0]) / (A * B * C),
                     m21 = -c[1] / (B * C);
        const double w =
            std::min({1 / std::sqrt(1 / (A * A) + m10 * m10 + m20 * m20), 1 / std::sqrt(1 / (B * B) + m21 * m21), C});
        if (0.9 * (w / 2 - f.getCutoffDistance()) < 0.005)
            return no("a box too narrow for a pair list's skin past twice the cutoff");
    }
    if (method == NonbondedForce::PME || method == NonbondedForce::Ewald || method == NonbondedForce::LJPME) {
        // (impliedTolerance reads only these, so no copy of the particles is made here)
        OmmNonbondedForce o;
        o.method = method;
        o.cutoff = f.getCutoffDistance();
        o.ewaldTolerance = f.getEwaldErrorTolerance();
        f.getPMEParameters(o.pmeAlpha, o.pmeGrid[0], o.pmeGrid[1], o.pmeGrid[2]);
        Vec3 a, b, c; system.getDefaultPeriodicBoxVectors(a, b, c); const double box[3] = {a[0], b[1], c[2]};
        const double tol = impliedTolerance(o, box);
        if (tol < OMM_REACH)
            return no("forces good to " + std::to_string(tol) + " relative asked for, past openmm-opt's reach");
    }
    return true;
}

class OmmStdNonbondedKernel : public CalcNonbondedForceKernel {
public:
    OmmStdNonbondedKernel(std::string name, const Platform& platform, ContextImpl& context)
        : CalcNonbondedForceKernel(name, platform), context(context) {}
    ~OmmStdNonbondedKernel() { release(); }
    void initialize(const System& system, const NonbondedForce& force) override {
        release();
        std::string why;
        if (ommStdEligible(force, context, &why)) {
            auto& data = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
            ommForce = std::make_shared<OmmNonbondedForce>(force);
            inner = Kernel(new CalcOmmNonbondedKernel(OmmNonbondedKernel::Name(), getPlatform(), *data.contexts[0]));
            inner.getAs<OmmNonbondedKernel>().initialize(system, *ommForce);
            {
                std::lock_guard<std::mutex> l(ommStdMu);
                OmmStdEntry& e = ommStdForces[{(const void*)data.contexts[0], (const Force*)&force}];
                e.force = ommForce;
                e.users++;
            }
            key = {(const void*)data.contexts[0], (const Force*)&force};
            // what getPMEParameters reports: the parameters OpenMM's CUDA PME would have used (omm's split is its own;
            // set_electrostatics('pme': these are the ones used) - calcPMEParameters' grid rounded up to the
            // platform's legal FFT sizes, as OpenMM's kernel does (Cellulose: 208x100x99 -> 210x100x100)
            CudaContext& cu = *data.contexts[0];
            if (force.getNonbondedMethod() == NonbondedForce::PME ||
                force.getNonbondedMethod() == NonbondedForce::LJPME) {
                NonbondedForceImpl::calcPMEParameters(system, force, pme[0], pmeN[0], pmeN[1], pmeN[2], false);
                for (int k = 0; k < 3; k++) pmeN[k] = cu.findLegalFFTDimension(pmeN[k]);
            }
            if (force.getNonbondedMethod() == NonbondedForce::LJPME) {
                NonbondedForceImpl::calcPMEParameters(system, force, lj[0], ljN[0], ljN[1], ljN[2], true);
                for (int k = 0; k < 3; k++) ljN[k] = cu.findLegalFFTDimension(ljN[k]);
            }
            return;
        }
        if (why != "not the CUDA platform" && why != "drop-in off")
            fprintf(stderr, "openmm-opt: OpenMM's NonbondedForce kernel computes this force (%s)\n", why.c_str());
        inner = Kernel(CudaKernelFactory().createKernelImpl(getName(), getPlatform(), context));
        inner.getAs<CalcNonbondedForceKernel>().initialize(system, force);
    }
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy, bool includeDirect,
        bool includeReciprocal) override {
        // (omm's kernel is told when a step begins - OmmNonbondedForceImpl::updateContextState, as omm ships - to tell
        // a step from positions set from outside. OpenMM's NonbondedForceImpl tells it nothing, so: the step count
        // moved since the last evaluation - a step was taken from there, and its reorder count is that evaluation's.
        // Not stepBegins at this one: a getState after a step is the first evaluation at the new count too, and a
        // setPositions after it would then pass for a step. An evaluation it misses costs a check of the positions)
        if (ommForce) {
            const long long step = context.getStepCount();
            // (by one: a step evaluates once. A count set - setStepCount, a checkpoint's - is no step: positions set
            // with it are checked)
            if (step != lastStep) {
                const bool after = lastStep >= 0 && step == lastStep + 1;
                lastStep = step;
                if (after) inner.getAs<OmmNonbondedKernel>().stepTaken();
            }
        }
        if (ommForce)
            return inner.getAs<OmmNonbondedKernel>().execute(
                context, includeForces, includeEnergy, includeDirect, includeReciprocal);
        return inner.getAs<CalcNonbondedForceKernel>().execute(
            context, includeForces, includeEnergy, includeDirect, includeReciprocal);
    }
#ifdef OMMOPT_NO_RANGE_COPY   // (OpenMM 8.1: no particle/exception range)
    void copyParametersToContext(ContextImpl& context, const NonbondedForce& force) override {
        if (!ommForce) {
            inner.getAs<CalcNonbondedForceKernel>().copyParametersToContext(context, force);
#else
    void copyParametersToContext(ContextImpl& context, const NonbondedForce& force, int firstParticle, int lastParticle,
        int firstException, int lastException) override {
        if (!ommForce) {
            inner.getAs<CalcNonbondedForceKernel>().copyParametersToContext(
                context, force, firstParticle, lastParticle, firstException, lastException);
#endif
            return;
        }
        // omm takes every parameter at once (the range is a hint for OpenMM's own kernel). The kernel checks and copies
        // the new values first; only then is the OmmNonbondedForce it points to updated in place - its particles',
        // exceptions' and offsets' values alone: the rest (method, cutoff, the global parameters) OpenMM's
        // updateParametersInContext does not change, and a failed update leaves it as it was
        OmmNonbondedForce changed(force);
        inner.getAs<OmmNonbondedKernel>().copyParametersToContext(context, changed);
        {
            std::lock_guard<std::mutex> l(ommStdMu);
            OmmNonbondedForce& o = *ommForce;
            o.q = changed.q; o.sig = changed.sig; o.eps = changed.eps; o.ei = changed.ei; o.ej = changed.ej;
            o.eqq = changed.eqq; o.esig = changed.esig; o.eeps = changed.eeps;
            for (size_t k = 0; k < o.particleOffsets.size() && k < changed.particleOffsets.size(); k++)
                o.particleOffsets[k] = changed.particleOffsets[k];
            for (size_t k = 0; k < o.exceptionOffsets.size() && k < changed.exceptionOffsets.size(); k++)
                o.exceptionOffsets[k] = changed.exceptionOffsets[k];
        }
    }
    void getPMEParameters(double& alpha, int& nx, int& ny, int& nz) const override {
        if (!ommForce) { inner.getAs<CalcNonbondedForceKernel>().getPMEParameters(alpha, nx, ny, nz); return; }
        alpha = pme[0]; nx = pmeN[0]; ny = pmeN[1]; nz = pmeN[2];
    }
    void getLJPMEParameters(double& alpha, int& nx, int& ny, int& nz) const override {
        if (!ommForce) { inner.getAs<CalcNonbondedForceKernel>().getLJPMEParameters(alpha, nx, ny, nz); return; }
        alpha = lj[0]; nx = ljN[0]; ny = ljN[1]; nz = ljN[2];
    }
#ifdef OMMOPT_HOOKS
    void stepBegins() override {
        if (ommForce) inner.getAs<OmmNonbondedKernel>().stepBegins();
        else inner.getAs<CalcNonbondedForceKernel>().stepBegins();
    }
#endif
private:
    void release() {
        if (key.second) {
            std::lock_guard<std::mutex> l(ommStdMu);
            auto it = ommStdForces.find(key);
            if (it != ommStdForces.end() && --it->second.users <= 0) ommStdForces.erase(it);
        }
        key = {nullptr, nullptr};
        inner = Kernel();   // (omm's kernel first: it points into ommForce)
        ommForce.reset();
    }
    ContextImpl& context;
    Kernel inner;
    std::shared_ptr<OmmNonbondedForce> ommForce;   // (set: omm computes the force)
    std::pair<const void*, const Force*> key{nullptr, nullptr};   // (its registry entry)
    long long lastStep = -1;
    double pme[1] = {0}, lj[1] = {0}; int pmeN[3] = {0, 0, 0}, ljN[3] = {0, 0, 0};
};

#ifdef OMMOPT_HOOKS
class OmmStdIntegrateKernel : public IntegrateLangevinMiddleStepKernel {
public:
    OmmStdIntegrateKernel(std::string name, const Platform& platform, ContextImpl& context)
        : IntegrateLangevinMiddleStepKernel(name, platform), context(context), mirror(300, 1, 0.001) {}
    void initialize(const System& system, const LangevinMiddleIntegrator& integ) override {
        own = Kernel(); stock = Kernel();
        std::string why;
        auto& data = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
        // (omm's own integrator falling back to OpenMM's kernel - OmmLangevinMiddleIntegrator::initialize - has said
        // why)
        const bool quiet = dynamic_cast<OmmLangevinMiddleIntegrator*>(&context.getIntegrator()) != nullptr;
        bool ommForce = false;
        for (int i = 0; i < system.getNumForces(); i++)
            ommForce |= asOmm(&system.getForce(i), data.contexts[0]) != nullptr;
        if (quiet) why = "openmm-opt's own integrator";
        else if (!ommForce) why = "no force in the System that openmm-opt computes";
        else if (data.contexts.size() != 1) why = "a context over several GPUs";
        else {
            sync(integ);
            mirror.noiseUsed = 0;
            mirror.tuneList = !data.deterministicForces;
            try {
                own = Kernel(
                    createIntegrator(IntegrateOmmLangevinMiddleKernel::Name(), getPlatform(), *data.contexts[0]));
                own.getAs<IntegrateOmmLangevinMiddleKernel>().initialize(system, mirror);
                return;
            } catch (OmmNotNative& e) { why = e.what(); own = Kernel(); }
        }
        if (!quiet && ommForce)
            fprintf(
                stderr, "openmm-opt: OpenMM's LangevinMiddleIntegrator kernel steps this context (%s)\n", why.c_str());
        stock = Kernel(CudaKernelFactory().createKernelImpl(getName(), getPlatform(), context));
        stock.getAs<IntegrateLangevinMiddleStepKernel>().initialize(system, integ);
    }
    // a single step, after LangevinMiddleIntegrator::step has evaluated the forces: only reached when executeSteps
    // declined, which omm's kernel never does
    void execute(ContextImpl& context, const LangevinMiddleIntegrator& integ) override {
        if (stock.isValid()) { stock.getAs<IntegrateLangevinMiddleStepKernel>().execute(context, integ); return; }
        throw OpenMMException("openmm-opt: a single LangevinMiddle step outside executeSteps");
    }
    bool executeSteps(ContextImpl& context, const LangevinMiddleIntegrator& integ, int steps) override {
        if (!own.isValid()) return false;
        sync(integ);
        try { own.getAs<IntegrateOmmLangevinMiddleKernel>().execute(context, mirror, steps); }
        catch (std::runtime_error& e) { throw OpenMMException(std::string("openmm-opt: ") + e.what()); }
        return true;
    }
    double computeKineticEnergy(ContextImpl& context, const LangevinMiddleIntegrator& integ) override {
        if (stock.isValid())
            return stock.getAs<IntegrateLangevinMiddleStepKernel>().computeKineticEnergy(context, integ);
        return own.getAs<IntegrateOmmLangevinMiddleKernel>().kineticEnergy();
    }
    void stateChanged(State::DataType changed) override {
        if (own.isValid()) mirror.stateChanged(changed);
    }
    // the noise counter, so a run continued from a checkpoint draws new noise (omm's draws are a function of the seed
    // and this counter); a tag first, as a checkpoint written where this kernel wrote nothing ends before it
    void createCheckpoint(std::ostream& s) const override {
        if (!own.isValid()) return;
        s.write(CKPT_TAG, sizeof CKPT_TAG); s.write((const char*)&mirror.noiseUsed, sizeof mirror.noiseUsed);
    }
    void loadCheckpoint(std::istream& s) override {
        if (!own.isValid()) return;
        char tag[sizeof CKPT_TAG] = {}; long long used = 0;
        const std::streampos at = s.tellg();
        s.read(tag, sizeof tag);
        if (s.gcount() == (std::streamsize)sizeof tag && std::equal(tag, tag + sizeof tag, CKPT_TAG)) {
            s.read((char*)&used, sizeof used);
            if (s.gcount() != (std::streamsize)sizeof used)
                throw OpenMMException("openmm-opt: the checkpoint ends inside the integrator's noise counter");
        } else {
            // (no counter in the checkpoint - written where this kernel wrote nothing: what was read is the next's,
            // given back; and the noise started far along the counter, somewhere no run has drawn from)
            s.clear(); if (at != std::streampos(-1)) s.seekg(at);
            used = (long long)(std::mt19937_64{std::random_device{}()}() >> 4) | (1LL << 40);
        }
        // (the checkpoint's counter as it was: a run continued from it draws what the first would have)
        mirror.noiseUsed = used;
    }
private:
    static constexpr char CKPT_TAG[8] = {'o', 'm', 'm', 'n', 'o', 'i', 's', '1'};
    // the LangevinMiddleIntegrator's settings, read as each run of steps begins, into the OmmLangevinMiddleIntegrator
    // omm's kernel reads them from (it is never bound to a context)
    void sync(const LangevinMiddleIntegrator& integ) {
        mirror.temperature = integ.getTemperature();
        mirror.friction = integ.getFriction();
        mirror.setStepSize(integ.getStepSize());
        mirror.setConstraintTolerance(integ.getConstraintTolerance());
        mirror.setIntegrationForceGroups(integ.getIntegrationForceGroups());
        mirror.seed = integ.getRandomNumberSeed();
    }
    ContextImpl& context;
    OmmLangevinMiddleIntegrator mirror;
    Kernel own, stock;
};

KernelImpl* createStdIntegrator(std::string name, const Platform& platform, ContextImpl& context) {
    return new OmmStdIntegrateKernel(name, platform, context);
}
#endif  // OMMOPT_HOOKS

// (outside the hook block: the drop-in force needs no patched OpenMM)
KernelImpl* createStdNonbonded(std::string name, const Platform& platform, ContextImpl& context) {
    return new OmmStdNonbondedKernel(name, platform, context);
}

}  // namespace OmmPlugin
