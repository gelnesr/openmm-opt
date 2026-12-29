// OmmLangevinMiddleIntegrator (OmmIntegrator.h): included by OmmForce.cu, one library.
#include "OmmIntegrator.h"
#include "../src/integrate.cuh"
#ifndef OMMOPT_NO_QUEUE   // (OpenMM before compute queues: CudaContext::setCurrentStream instead)
#include "openmm/cuda/CudaQueue.h"
#endif
#include "openmm/cuda/CudaIntegrationUtilities.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include "openmm/CMMotionRemover.h"
#include "openmm/MonteCarloBarostat.h"
#include "openmm/MonteCarloAnisotropicBarostat.h"
#include "openmm/MonteCarloMembraneBarostat.h"
#include "openmm/MonteCarloFlexibleBarostat.h"
#include "openmm/internal/MonteCarloBarostatImpl.h"
#include <map>
#include <array>
#include <chrono>
#include "openmm/HarmonicBondForce.h"
#include "openmm/VirtualSite.h"
// (OpenMM's kernels' vector operators - what its generated code for a function of points uses: exported by its CUDA
// platform's library, in no installed header)
namespace OpenMM {
class CudaKernelSources {
public:
    static const std::string vectorOps;
};
class CommonKernelSources {
public:
    static const std::string pointFunctions;
};
}
#include "openmm/internal/CustomCompoundBondForceImpl.h"
#include "openmm/CustomCentroidBondForce.h"
#include "openmm/CustomCVForce.h"
#include "openmm/RMSDForce.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/reference/ReferenceTabulatedFunction.h"
#include "openmm/internal/CustomCentroidBondForceImpl.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/cuda/CudaExpressionUtilities.h"
#include "lepton/Parser.h"
#include "lepton/ParsedExpression.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/PeriodicTorsionForce.h"
#include "openmm/RBTorsionForce.h"
#include "openmm/CMAPTorsionForce.h"
#include "openmm/internal/CMAPTorsionForceImpl.h"
#include "openmm/CustomBondForce.h"
#include "openmm/CustomAngleForce.h"
#include "openmm/CustomTorsionForce.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/CustomCompoundBondForce.h"
#include "openmm/cuda/CudaIntegrationUtilities.h"
#include <random>
#include <thread>
#include <tuple>

namespace OmmPlugin {

#include "OmmIntegratorStep.cuh"

#include "OmmIntegratorConstraints.cuh"

#include "OmmIntegratorNative.cuh"

#include "OmmIntegratorPairSource.cuh"

// ---- the kernel
class IntegrateOmmLangevinMiddleKernel : public KernelImpl {
    OmmCtxGuard ctxGuard;   // (first: destroyed last)
public:
    static std::string Name() { return "IntegrateOmmLangevinMiddle"; }
    IntegrateOmmLangevinMiddleKernel(std::string name, const Platform& platform, CudaContext& cu)
        : KernelImpl(name, platform), cu(cu) {}
    ~IntegrateOmmLangevinMiddleKernel() {
        ctxGuard.enter(cu);
        shared->prevSet = false;
        shared->evPrev = nullptr;
        if (evPrev) cudaEventDestroy(evPrev);
        for (auto& [len, g] : graphs) cudaGraphExecDestroy(g);
        for (void* p : {(void*)nhState, (void*)keBins, (void*)baroS, (void*)baroMol, (void*)baroOrder,
                 (void*)baroCentre, (void*)baroInv, (void*)baroF, (void*)baroG, (void*)units, (void*)invm,
                 (void*)internal, (void*)stepCount, (void*)ke, (void*)ctxStep, (void*)mom, (void*)momBins})
            if (p) cudaFree(p);
        for (void* p : bigMem) cudaFree(p);
        nat.release();
        if (gs) {
            cudaStreamSynchronize(gs);
            cudaStreamDestroy(gs);
        }
        if (shared->constsOf == this) shared->constsOf = nullptr;
    }   // (gq wraps gs without owning it)
    void initialize(const System& system, const OmmLangevinMiddleIntegrator& integ);
    void execute(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps);
    void executeIn(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps);
    double kineticEnergy();
    // (OpenMM's: the velocities moved shift ps on by the forces, the velocity constraints applied, then put back)
    double kineticEnergyShifted(double shift) { return cu.getIntegrationUtilities().computeKineticEnergy(shift); }
    void retune() { tune = Tune{}; }
    bool tunePending() const {
        return graphable && !(needLoop && !nativeOn()) && tuneOn && tune.state < 2 &&
            (tuneNpt || (!baro && !barostat)) && shared->links.size() == 1 && shared->links[0]->tunable &&
            shared->links[0]->tunable();
    }   // (the list's settings still being timed)   // (the next graphs time the list again, around the settings it
        // has)
    // a Nose-Hoover chain's state (its beads and scale: 17 doubles) for a checkpoint, and back
    bool nhGet(double* out) {
        if (!nhState) return false;
        ContextSelector selector(cu);
        CK(cudaStreamSynchronize(gs));
        CK(cudaMemcpy(out, nhState, 17 * 8, cudaMemcpyDeviceToHost));
        return true;
    }
    void nhSet(const double* in) {
        if (!nhState) return;
        ContextSelector selector(cu);
        CK(cudaStreamSynchronize(gs));
        CK(cudaMemcpy(nhState, in, 17 * 8, cudaMemcpyHostToDevice));
    }
    bool nativeInfo(std::string& why) {
        if (nat.used) return true;
        if (nativeOn(&why)) why = "no graph run yet";
        return false;
    }
    // the device barostat's state, for a caller to read (omm_openmm.barostat_state): out[0..34]
    bool baroState(double* out) {
        if (!baroS) return false;
        OmmBaroState h;
        {
            ContextSelector selector(cu);
            CK(cudaStreamSynchronize(gs));
            CK(cudaMemcpy(&h, baroS, sizeof h, cudaMemcpyDeviceToHost));
        }
        out[0] = (double)h.nTried;
        out[1] = (double)h.nAccepted;
        out[2] = (double)h.nTight;
        out[3] = h.accept;
        out[4] = h.axis;
        out[5] = h.dV;
        out[6] = h.dA;
        out[7] = h.eOld;
        out[8] = h.eNew;
        out[9] = h.eVol;
        for (int k = 0; k < 6; k++) { out[10 + k] = h.old[k]; out[16 + k] = h.box[k]; }
        for (int k = 0; k < 3; k++) { out[22 + k] = h.volScale[k]; out[25 + k] = h.scale[k]; }
        for (int k = 0; k < 6; k++) out[28 + k] = h.trial[k];
        out[34] = h.tight;
        return true;
    }
private:
    void oneStep(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, cudaStream_t st, int offset,
        bool captured, bool move = false, int next = 0);
    void relabel(cudaStream_t st) {
        ommInternal<<<(n + 255) / 256, 256, 0, st>>>(
            n, (const int*)cu.getAtomIndexArray().getDevicePointer(), internal);
    }
    // (the omm forces in this context: OmmForce.cu)
    CudaContext& cu; OmmShared* shared = &ommSharedOf(cu); int seenGeneration = -1;
    int intGroups = -1;   // (the integration's force groups: a force outside them is no part of the step)
    // a CustomNonbondedForce omm-md's loop can take: periodic with a cutoff within the omm force's, its exclusions the
    // omm force's exceptions (the engine's list leaves those pairs out), 64 interaction groups at most
    bool pairNative(const Force& f, const System& system) const {
        auto* cn = dynamic_cast<const CustomNonbondedForce*>(&f); if (!cn) return false;
        const OmmNonbondedForce* of = nullptr; int nomm = 0;
        for (int i = 0; i < system.getNumForces(); i++)
            if (auto* q = asOmm(&system.getForce(i), &cu)) {
                of = q;
                nomm++;
            }
        if (nomm != 1 || cn->getNonbondedMethod() != CustomNonbondedForce::CutoffPeriodic ||
            cn->getCutoffDistance() > of->cutoff * (1 + 1e-6) || cn->getNumInteractionGroups() > 64)
            return false;
        if (!of->usesPeriodicBoundaryConditions() || cn->getNumExclusions() != (int)of->ei.size()) return false;
        if (cn->getUseLongRangeCorrection() && cn->getNumInteractionGroups())
            for (int i = 0; i < system.getNumForces(); i++)
                if (dynamic_cast<const MonteCarloBarostat*>(&system.getForce(i)) ||
                    dynamic_cast<const MonteCarloAnisotropicBarostat*>(&system.getForce(i)) ||
                    dynamic_cast<const MonteCarloMembraneBarostat*>(&system.getForce(i)) ||
                    dynamic_cast<const MonteCarloFlexibleBarostat*>(&system.getForce(i)))
                    return false;   // (the correction's pair counts are then the groups': OpenMM's own beside a
                                    // barostat)
        std::set<std::pair<int, int>> ex;
        for (size_t k = 0; k < of->ei.size(); k++)
            ex.insert({std::min(of->ei[k], of->ej[k]), std::max(of->ei[k], of->ej[k])});
        for (int k = 0; k < cn->getNumExclusions(); k++) {
            int a, b;
            cn->getExclusionParticles(k, a, b);
            if (!ex.count({std::min(a, b), std::max(a, b)})) return false;
        }
        return true;
    }
    // a CustomNonbondedForce's computed values for a particle's parameters (each an expression of them and the global
    // parameters - the same for every particle of those parameters: evaluated once a class, on the host)
    static std::vector<double> pairComputed(const CustomNonbondedForce& cn, ContextImpl& context,
        const std::vector<double>& pv, std::map<std::vector<double>, std::vector<double>>& seen) {
        auto it = seen.find(pv); if (it != seen.end()) return it->second;
        std::map<std::string, Lepton::CustomFunction*> fns;
        for (int q = 0; q < cn.getNumTabulatedFunctions(); q++)
            fns[cn.getTabulatedFunctionName(q)] = createReferenceTabulatedFunction(cn.getTabulatedFunction(q));
        std::map<std::string, double> vars; std::vector<double> out;
        for (int k = 0; k < cn.getNumGlobalParameters(); k++)
            vars[cn.getGlobalParameterName(k)] = context.getParameter(cn.getGlobalParameterName(k));
        for (int k = 0; k < cn.getNumPerParticleParameters(); k++) vars[cn.getPerParticleParameterName(k)] = pv[k];
        for (int k = 0; k < cn.getNumComputedValues(); k++) {
            std::string nm, ex;
            cn.getComputedValueParameters(k, nm, ex);
            out.push_back(Lepton::Parser::parse(ex, fns).evaluate(vars));
        }
        for (auto& fq : fns) delete fq.second;
        seen[pv] = out; return out;
    }
    // A CustomNonbondedForce whose pair energy is A / r^12 - B / r^6 for every pair of its particles' parameters
    // (CHARMM's NBFIX: a table by type), with the omm force's cutoff and switching and no interaction groups, goes into
    // the engine's own pair kernel (groupForcesT's TAB) - one pass over the list, not a second. Found by the
    // expression's values, not its text: A and B from two distances, a third to hold them. The classes are the atoms of
    // equal omm sigma and epsilon and equal custom parameters; the table the Lorentz-Berthelot term's A and B plus the
    // custom force's; class 0 the atoms with neither. cls: each atom's class; tab: A, B a pair of classes (nc a side)
    static bool pairLJTable(const CustomNonbondedForce& cn, ContextImpl& context, const OmmNonbondedForce& of,
        const OmmLink& link, std::vector<int>& cls, std::vector<float2>& tab, int& nc) {
        const int np = cn.getNumParticles(), nper = cn.getNumPerParticleParameters();
        if (cn.getNumInteractionGroups() || std::fabs(cn.getCutoffDistance() - of.cutoff) > 1e-9 ||
            cn.getUseSwitchingFunction() != of.useSwitching ||
            (of.useSwitching && std::fabs(cn.getSwitchingDistance() - of.switchingDistance) > 1e-9) ||
            !of.particleOffsets.empty() || (int)of.sig.size() != np)
            return false;
        std::map<std::vector<double>, int> ids;
        std::vector<std::vector<double>> keys;
        std::vector<double> pv;
        cls.assign(np, 0);
        for (int a = 0; a < np; a++) {
            cn.getParticleParameters(a, pv); for (double& q : pv) q = (double)(float)q;
            pv.push_back((*link.sig)[a]); pv.push_back((*link.eps)[a]);
            auto it = ids.find(pv);
            if (it == ids.end()) {
                it = ids.emplace(pv, (int)keys.size()).first;
                keys.push_back(pv);
                if (keys.size() > 200) return false;
            }   // (a table a few hundred KB at most: past it the separate kernel)
            cls[a] = it->second;
        }
        const int m = (int)keys.size();
        std::map<std::string, Lepton::CustomFunction*> fns;
        for (int q = 0; q < cn.getNumTabulatedFunctions(); q++)
            fns[cn.getTabulatedFunctionName(q)] = createReferenceTabulatedFunction(cn.getTabulatedFunction(q));
        const Lepton::ParsedExpression en = Lepton::Parser::parse(cn.getEnergyFunction(), fns).optimize();
        std::map<std::string, double> vars; std::map<std::vector<double>, std::vector<double>> seenCV;
        for (int k = 0; k < cn.getNumGlobalParameters(); k++)
            vars[cn.getGlobalParameterName(k)] = (double)(float)context.getParameter(cn.getGlobalParameterName(k));
        std::vector<double> A((size_t)m * m), B((size_t)m * m); bool ok = true;
        const double r1 = 0.25, r2 = 0.4, x1 = std::pow(r1, -6), x2 = std::pow(r2, -6);
        // (A and B from two distances, the form held at six more: a cap at short range or a piece past 0.7 nm is not
        // folded)
        const double rc_ = cn.getCutoffDistance(), probes[] = {0.12, 0.18, 0.55, 0.7, 0.5 * (0.4 + rc_), 0.98 * rc_};
        for (int i = 0; i < m && ok; i++) for (int j = 0; j < m && ok; j++) {
                const std::vector<double> pi(keys[i].begin(), keys[i].begin() + nper),
                    pj(keys[j].begin(), keys[j].begin() + nper);
                for (int k = 0; k < nper; k++) {
                    vars[cn.getPerParticleParameterName(k) + "1"] = pi[k];
                    vars[cn.getPerParticleParameterName(k) + "2"] = pj[k];
                }
                const std::vector<double> ci = pairComputed(cn, context, pi, seenCV),
                                          cj = pairComputed(cn, context, pj, seenCV);
                for (int k = 0; k < cn.getNumComputedValues(); k++) {
                    std::string nm, ex_;
                    cn.getComputedValueParameters(k, nm, ex_);
                    vars[nm + "1"] = ci[k];
                    vars[nm + "2"] = cj[k];
                }
            auto E = [&](double r) { vars["r"] = r; return en.evaluate(vars); };
            const double e1 = E(r1), e2 = E(r2), a_ = (e1 / x1 - e2 / x2) / (x1 - x2), b_ = a_ * x1 - e1 / x1;
            for (double r3 : probes) { const double x3 = std::pow(r3, -6), e3 = E(r3);
                if (!(std::fabs(e3 - (a_ * x3 * x3 - b_ * x3)) <=
                        1e-9 * (std::fabs(a_) * x3 * x3 + std::fabs(b_) * x3) + 1e-13))
                    ok = false;
            }
            // (with the omm force's own: 4 eps ((sigma / r)^12 - (sigma / r)^6), sigma the mean, eps the geometric
            // mean)
            const double sg = 0.5 * (keys[i][nper] + keys[j][nper]),
                         ep = std::sqrt(keys[i][nper + 1] * keys[j][nper + 1]), s6 = std::pow(sg, 6);
            A[(size_t)i * m + j] = a_ + 4 * ep * s6 * s6; B[(size_t)i * m + j] = b_ + 4 * ep * s6;
        }
        for (auto& fq : fns) delete fq.second;
        for (int i = 0; i < m && ok; i++)
            for (int j = 0; j < i; j++)
                if (std::fabs(A[(size_t)i * m + j] - A[(size_t)j * m + i]) >
                        1e-9 * std::fabs(A[(size_t)i * m + j]) + 1e-30 ||
                    std::fabs(B[(size_t)i * m + j] - B[(size_t)j * m + i]) >
                        1e-9 * std::fabs(B[(size_t)i * m + j]) + 1e-30)
                    ok = false;   // (a pair is one energy either way round)
        if (!ok) return false;
        // class 0: the atoms whose every A and B is zero (a water's hydrogens: the kernel passes a group's such atom
        // over)
        std::vector<int> remap(m); nc = 1;
        for (int i = 0; i < m; i++) {
            bool none = true;
            for (int j = 0; j < m && none; j++) none = A[(size_t)i * m + j] == 0 && B[(size_t)i * m + j] == 0;
            remap[i] = none ? 0 : nc++;
        }
        tab.assign((size_t)nc * nc, make_float2(0.f, 0.f));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                if (remap[i] && remap[j])
                    tab[(size_t)remap[i] * nc + remap[j]] =
                        make_float2((float)A[(size_t)i * m + j], (float)B[(size_t)i * m + j]);
        for (int a = 0; a < np; a++) cls[a] = remap[cls[a]];
        return true;
    }
    // a CustomNonbondedForce's long-range correction as OpenMM defines it, the energy times the volume: the particles
    // in classes of equal parameters, a pair of classes its count times the integral of E(r) r^2 past the cutoff (and
    // of (1 - S) E r^2 across the switch), 2 pi N^2 times their sum over N (N + 1) / 2. The integrals by Gauss-Legendre
    // in u = rc / r (OpenMM's own helper hands back Lepton's compiled expressions, whose layout its build alone knows)
    static double pairLongRange(const CustomNonbondedForce& cn, ContextImpl& context) {
        const int np = cn.getNumParticles(), nper = cn.getNumPerParticleParameters();
        std::map<std::vector<double>, long long> cls;
        std::vector<double> pv;
        std::map<std::vector<double>, std::vector<double>> seenCV;
        for (int a = 0; a < np; a++) { cn.getParticleParameters(a, pv); cls[pv]++; }
        std::map<std::string, Lepton::CustomFunction*> fns;
        for (int q = 0; q < cn.getNumTabulatedFunctions(); q++)
            fns[cn.getTabulatedFunctionName(q)] = createReferenceTabulatedFunction(cn.getTabulatedFunction(q));
        const Lepton::ParsedExpression en = Lepton::Parser::parse(cn.getEnergyFunction(), fns).optimize();
        std::map<std::string, double> vars;
        for (int k = 0; k < cn.getNumGlobalParameters(); k++)
            vars[cn.getGlobalParameterName(k)] = context.getParameter(cn.getGlobalParameterName(k));
        static const double gx[8] = {0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
            0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499},
                            gw[8] = {0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
                                0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541};
        const double rc = cn.getCutoffDistance(), rs = cn.getSwitchingDistance();
        const bool sw = cn.getUseSwitchingFunction();
        const int panels = 8;
        auto E = [&](double r) { vars["r"] = r; return en.evaluate(vars); };
        auto gauss = [&](double a, double b, const std::function<double(double)>& f) {
            double t = 0;
            const double h = (b - a) / panels;
            for (int p = 0; p < panels; p++) {
                const double m = a + (p + 0.5) * h;
                for (int k = 0; k < 8; k++) t += gw[k] * (f(m + 0.5 * h * gx[k]) + f(m - 0.5 * h * gx[k]));
            }
            return t * 0.5 * h;
        };
        double sum = 0;
        for (auto i = cls.begin(); i != cls.end(); ++i) for (auto j = i; j != cls.end(); ++j) {
                for (int k = 0; k < nper; k++) {
                    vars[cn.getPerParticleParameterName(k) + "1"] = i->first[k];
                    vars[cn.getPerParticleParameterName(k) + "2"] = j->first[k];
                }
                const std::vector<double> ci = pairComputed(cn, context, i->first, seenCV),
                                          cj = pairComputed(cn, context, j->first, seenCV);
                for (int k = 0; k < cn.getNumComputedValues(); k++) {
                    std::string nm, ex_;
                    cn.getComputedValueParameters(k, nm, ex_);
                    vars[nm + "1"] = ci[k];
                    vars[nm + "2"] = cj[k];
                }
            double I = rc * rc * rc * gauss(0, 1, [&](double u_) { return E(rc / u_) / (u_ * u_ * u_ * u_); });
            if (sw)
                I += gauss(rs, rc, [&](double r) {
                    const double t = (r - rs) / (rc - rs), S = 1 + t * t * t * (-10 + t * (15 - t * 6));
                    return (1 - S) * E(r) * r * r;
                });
            sum += (i == j ? i->second * (i->second + 1) / 2 : i->second * j->second) * I;
        }
        for (auto& fq : fns) delete fq.second;
        return 2 * 3.14159265358979323846 * (double)np * np * sum / (0.5 * (double)np * (np + 1));
    }
    // a CustomCVForce omm-md's loop can take: every collective variable a custom force the loop compiles
    static bool cvNative(const Force& f) {
        auto* cv = dynamic_cast<const CustomCVForce*>(&f); if (!cv) return false;
        for (int k = 0; k < cv->getNumCollectiveVariables(); k++) {
            const Force& v = cv->getCollectiveVariable(k);
            if (!dynamic_cast<const CustomExternalForce*>(&v) && !dynamic_cast<const CustomBondForce*>(&v) &&
                !dynamic_cast<const CustomAngleForce*>(&v) && !dynamic_cast<const CustomTorsionForce*>(&v) &&
                !dynamic_cast<const CustomCompoundBondForce*>(&v) &&
                !dynamic_cast<const CustomCentroidBondForce*>(&v) && !dynamic_cast<const RMSDForce*>(&v) &&
                !dynamic_cast<const HarmonicBondForce*>(&v) && !dynamic_cast<const HarmonicAngleForce*>(&v) &&
                !dynamic_cast<const PeriodicTorsionForce*>(&v))
                return false;
        }
        return true;
    }
    // (sinceCheck: the graphs' steps since the flags were last read - every 4 K, however the calls cut them; devCtx,
    // devNoise: the step and noise counters the device holds after the last call, -1 unknown - a call that follows on
    // need not copy them, nor wait; spanDue: the loop's positions out at a call's end, their span not yet read.
    // OpenMM's Simulation steps 10 a call: three waits a call, the device idle while the host came round, were
    // ~25 us a step of DHFR's 163)
    long long devCtx = -1, devNoise = -1; int sinceCheck = 0; bool spanDue = false;
    int n = 0, nunits = 0, warm = 0, K = 50, launches = 0, cmFreq = 0;
    bool graphable = true, tuneOn = true, vsites = false, nh = false;
    // (the list timed beside a barostat too: its moves' energies match a fresh list's at the timed skins - JAC
    // 0.203/0.200, rms 0.0085 kJ/mol; tests only, OPENMM_OPT_TUNE_NPT=0: not timed with one)
    const bool tuneNpt = !(std::getenv("OPENMM_OPT_TUNE_NPT") && std::atoi(std::getenv("OPENMM_OPT_TUNE_NPT")) == 0);
    OmmBig big{};
    size_t bigShared = 0;
    std::vector<void*> bigMem;
    std::function<void(const std::vector<Vec3>&)> bigBuild;
    OmmGrid grid{};
    int gridTail[2] = {0, 0}, gridSteps = 0;   // (the constraint components past a water or a star: ommBigStep)
    void gridPairs(double tol) {
        const int extra = tol < 1e-5 ? (int)std::ceil(std::log10(1e-5 / std::max(tol, 1e-30)) / 0.65) : 0;
        grid.P[0] = std::min(OMM_GRIDW - 2, 6 + extra);
        grid.P[1] = std::min(OMM_GRIDW - 2, 5 + extra);
    }
    void checkBig() {
        int f = 0, g = 0;
        if (big.ncomp) CK(cudaMemcpy(&f, big.flag, 4, cudaMemcpyDeviceToHost));
        if (grid.NC) CK(cudaMemcpy(&g, grid.flag, 4, cudaMemcpyDeviceToHost));
        if (f || g) {
            int z = 0;
            if (f) CK(cudaMemcpy(big.flag, &z, 4, cudaMemcpyHostToDevice));
            if (g) CK(cudaMemcpy(grid.flag, &z, 4, cudaMemcpyHostToDevice));
            throw OpenMMException(
                "openmm-opt: the constraints did not converge (to the constraint tolerance, in its passes): the time step, or a structure far from its constraints");
        }
    }
    OmmChainConsts nhK{};
    double* nhState = nullptr /* the chain's beads (x, y each: 16 doubles), then the scale */;
    double* keBins = nullptr;
    long long* ctxStep = nullptr; double4* mom = nullptr; double4* momBins = nullptr;
    // a MonteCarloBarostat (OpenMM's): its updateContextState counts its calls and moves the box on every baroFreq-th.
    // That step is taken directly (OpenMM's barostat and omm's force see the move as on any direct step); the steps
    // between are graphs of exactly the gap, the barostat's counter moved on by calls that cannot fire. baroCalls: its
    // calls since this kernel began (the context's barostat begins at zero with it)
    ForceImpl* baro = nullptr;
    const Force* baroForce = nullptr;
    int baroFreq = 0;
    long long baroCalls = 0;
    bool barostat = false;
    // ...or, a MonteCarloBarostat with one omm force that can take it (devBaroOk: the System; baroOn: the context now),
    // the moves made on the device inside the graphs (OmmBarostat.cuh): OpenMM's barostat is then not called, and a
    // step moves when it is the baroFreq-th since the last that did (sinceMove; a move that falls on a step taken
    // directly waits for the next graph's first step, or is OpenMM's if the call ends before any graph).
    // The state, each atom's molecule and the molecules' centres on the
    // device; the engine's forces and influence function saved across a trial (baroF, baroG: words)
    cudaEvent_t evPrev = nullptr;   // (a captured step's end: oneStep)
    bool devBaroOk = false, baroSaid = false, externalForce = false, periodicExt = false, hostBoxSaid = false,
         needLoop = false, symSites = false, pairForces = false;
    int spanMol = -1 /* a bonded term across two of OpenMM's molecules (1): its energy changes with a move - OpenMM's
                        barostat's */
        ;
    int sinceMove = 0;
    long long baroTight = 0;
    OmmBaroState* baroS = nullptr;
    int* baroMol = nullptr;
    int* baroOrder = nullptr;
    double *baroCentre = nullptr, *baroInv = nullptr;
    int baroNM = 0;
    unsigned *baroF = nullptr, *baroG = nullptr;
    size_t baroFW = 0, baroGW = 0;
    double baroUp[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    bool baroUpSet = false;
    int baroKind = 0;
    // (the frequency changed: OpenMM's barostat makes the next move, and both counts begin again from it)
    bool baroResync = false;
    long long stepSeen = -1;   // (the context's step count as the last call left it)
    // (the omm forces' groups: the device's moves are made in its evaluation, so it must be in the integration's)
    int ommGroups = 0;
    bool baroOn() const {
        return devBaroOk && baro && !baroResync && graphable && (intGroups & ommGroups) == ommGroups &&
            shared->links.size() == 1 && shared->links[0]->baroOk && shared->links[0]->baroOk() &&
            (!(externalForce || needLoop) || nativeCore()) && spanMol == 0;
    }   // (a CustomExternalForce's energy at a trial: omm-md's loop's alone)
    // (each atom's molecule, OpenMM's; the state, its largest change 1% of the volume as OpenMM's begins)
    void baroSetup(ContextImpl& context) {
        const auto& mols = context.getMolecules(); std::vector<int> mo(n); std::vector<double> ic;
        for (size_t m = 0; m < mols.size(); m++) {
            for (int a : mols[m]) mo[a] = (int)m;
            ic.push_back(1.0 / mols[m].size());
        }
        baroNM = (int)ic.size();
        std::vector<int> ord; ord.reserve(n); for (const auto& ml : mols) for (int a : ml) ord.push_back(a);
        CK(cudaMalloc(&baroOrder, n * sizeof(int)));
        CK(cudaMemcpy(baroOrder, ord.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&baroMol, n * sizeof(int)));
        CK(cudaMalloc(&baroCentre, 3 * (size_t)baroNM * 8));
        CK(cudaMalloc(&baroInv, (size_t)baroNM * 8));
        CK(cudaMalloc(&baroS, sizeof(OmmBaroState)));
        CK(cudaMemcpy(baroMol, mo.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(baroInv, ic.data(), (size_t)baroNM * 8, cudaMemcpyHostToDevice));
        OmmBaroState h{}; Vec3 b[3]; context.getPeriodicBoxVectors(b[0], b[1], b[2]);
        for (int k = 0; k < 3; k++) { h.volScale[k] = 0.01 * b[0][0] * b[1][1] * b[2][2]; h.scale[k] = 1; }
        h.nMol = baroNM; h.kind = baroKind; int seed = 0;
        if (auto* mc = dynamic_cast<const MonteCarloBarostat*>(baroForce)) seed = mc->getRandomNumberSeed();
        else if (auto* ma = dynamic_cast<const MonteCarloAnisotropicBarostat*>(baroForce)) {
            seed = ma->getRandomNumberSeed();
            h.flags = (ma->getScaleX() ? 1 : 0) | (ma->getScaleY() ? 2 : 0) | (ma->getScaleZ() ? 4 : 0);
        } else if (auto* mb = dynamic_cast<const MonteCarloMembraneBarostat*>(baroForce)) {
            seed = mb->getRandomNumberSeed();
            h.flags = (mb->getXYMode() == MonteCarloMembraneBarostat::XYIsotropic ? 1 : 0) | ((int)mb->getZMode() << 1);
        } else if (auto* mf = dynamic_cast<const MonteCarloFlexibleBarostat*>(baroForce)) {
            seed = mf->getRandomNumberSeed();
            h.volScale[0] = 0.01 * std::cbrt(b[0][0] * b[1][1] * b[2][2]);
        }   // (its largest change is a length)
        if (seed == 0) seed = (int)std::random_device{}();
        h.seed = (unsigned)seed;
        CK(cudaMemcpy(baroS, &h, sizeof h, cudaMemcpyHostToDevice));
    }
    // the box, the pressure and temperature (the context's parameters) and the energy's volume term, onto the device
    // when they are not what it has (the box a graph's moves left is the context's: executeIn)
    void baroUpload(ContextImpl& context, cudaStream_t st) {
        Vec3 b[3]; context.getPeriodicBoxVectors(b[0], b[1], b[2]);
        const double bar = 6.02214076e23 * 1e-25, kB_ = 0.00831446261815324;
        double v[12] = {b[0][0], b[1][1], b[2][2], b[1][0], b[2][0], b[2][1], 0, 0, 0, 0, 0,
            shared->links[0]->volumeEnergy() + nat.pairVol};
        if (baroKind == 0) {
            v[6] = context.getParameter(MonteCarloBarostat::Pressure()) * bar;
            v[10] = kB_ * context.getParameter(MonteCarloBarostat::Temperature());
        } else if (baroKind == 1) {
            v[6] = context.getParameter(MonteCarloAnisotropicBarostat::PressureX()) * bar;
            v[7] = context.getParameter(MonteCarloAnisotropicBarostat::PressureY()) * bar;
            v[8] = context.getParameter(MonteCarloAnisotropicBarostat::PressureZ()) * bar;
            v[10] = kB_ * context.getParameter(MonteCarloAnisotropicBarostat::Temperature());
        } else if (baroKind == 2) {
            v[6] = context.getParameter(MonteCarloMembraneBarostat::Pressure()) * bar;
            v[9] = context.getParameter(MonteCarloMembraneBarostat::SurfaceTension()) * bar;
            v[10] = kB_ * context.getParameter(MonteCarloMembraneBarostat::Temperature());
        } else {
            v[6] = context.getParameter(MonteCarloFlexibleBarostat::Pressure()) * bar;
            v[10] = kB_ * context.getParameter(MonteCarloFlexibleBarostat::Temperature());
        }
        bool same = baroUpSet; for (int k = 0; k < 12 && same; k++) same = v[k] == baroUp[k];
        if (same) return;
        for (int k = 0; k < 12; k++) baroUp[k] = v[k]; baroUpSet = true;
        CK(cudaStreamSynchronize(st));   // (baroUp is read by the copies: none in flight when it changes)
        CK(cudaMemcpyAsync(baroS, baroUp, 6 * 8, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(
            (char*)baroS + offsetof(OmmBaroState, pressure), baroUp + 6, 6 * 8, cudaMemcpyHostToDevice, st));
        static_assert(offsetof(OmmBaroState, tension) == offsetof(OmmBaroState, pressure) + 24 &&
                offsetof(OmmBaroState, kT) == offsetof(OmmBaroState, pressure) + 32 &&
                offsetof(OmmBaroState, eVol) == offsetof(OmmBaroState, pressure) + 40 &&
                offsetof(OmmBaroState, box) == 0,
            "the state's layout");
    }
    bool baroStale = false;   // (graphs with moves launched since the host last read the device's box)
    void baroCatchUp(ContextImpl& context, cudaStream_t st) {
        if (!baroStale) return;
        baroStale = false;
        CK(cudaStreamSynchronize(gs)); OmmBaroState h; CK(cudaMemcpy(&h, baroS, sizeof h, cudaMemcpyDeviceToHost));
        if (h.nTight != baroTight) {
            if (!baroTight)
                fprintf(stderr,
                    "openmm-opt: a barostat move's volume change was past what the pair list's skins cover for the system's largest molecule: not taken, and the largest change tried cut to what they cover (said once)\n");
            baroTight = h.nTight;
        }
        bool same = true; for (int k = 0; k < 6; k++) same &= h.box[k] == baroUp[k];
        if (same) return;
        const Vec3 v[3] = {Vec3(h.box[0], 0, 0), Vec3(h.box[3], h.box[1], 0), Vec3(h.box[4], h.box[5], h.box[2])};
        context.setPeriodicBoxVectors(v[0], v[1], v[2]); shared->links[0]->boxMoved(h.box, h.box + 3, st);
        for (int k = 0; k < 3; k++) { seenBox[k] = v[k]; icBox[k] = v[k]; }
        for (int k = 0; k < 6; k++) baroUp[k] = h.box[k];
        // (a box near the width the device's moves need - baroOk's 3% - caught up after every graph, not every few: a
        // graph's moves change a width well under 1%, so it cannot pass the limit unseen)
        const omm::Nonbonded& nb = *shared->links[0]->nb;
        const double w = std::min({nb.width(0), nb.width(1), nb.width(2)});
        baroNear = 0.9 * (0.94 * w / 2 - nb.rc) < std::max(nb.skin0, nb.skinH0);
    }
    bool baroNear = false;   // (baroCatchUp's box within 6% of the width its moves need)
    // the move, between the engine's forces and their way out (OmmForce.cu's evaluate, on its stream)
    // the saved forces' and influence function's room for the engine's sizes - called before a capture begins (a free
    // or an allocation inside one can invalidate it, and the steps then go one at a time for good), and again in the
    // hook (a no-op then, unless the engine changed during the capture)
    void baroSize() {
        omm::Nonbonded* nb = shared->links[0]->nb; const bool dbl = nb->prm.dbl, mesh = nb->meshOn();
        const size_t fw = (size_t)nb->maxSlots * (dbl ? 8 : 4), g1 = mesh ? (size_t)nb->nspec * (dbl ? 2 : 1) : 0,
                     gw = g1 * (nb->prm.ljpme ? 2 : 1);
        if (fw != baroFW || gw != baroGW) {   // (a new engine's sizes: the graphs holding the old were dropped with it)
            if (baroF) CK(cudaFree(baroF));
            if (baroG) CK(cudaFree(baroG));
            baroF = nullptr;
            baroG = nullptr;
            baroFW = baroGW = 0;
            CK(cudaMalloc(&baroF, fw * 4)); if (gw) CK(cudaMalloc(&baroG, gw * 4)); baroFW = fw; baroGW = gw;
        }
    }
    // (loop: omm-md's loop's positions - nat.x, system order - not OpenMM's)
    void baroHook(cudaStream_t s1, bool loop = false) {
        omm::Nonbonded* nb = shared->links[0]->nb; const bool dbl = nb->prm.dbl, mesh = nb->meshOn();
        const size_t fw = (size_t)nb->maxSlots * (dbl ? 8 : 4), g1 = mesh ? (size_t)nb->nspec * (dbl ? 2 : 1) : 0;
        baroSize();
        const unsigned* F = dbl ? (const unsigned*)nb->fslotD : (const unsigned*)nb->fslot;
        const unsigned* G = dbl ? (const unsigned*)nb->GD : (const unsigned*)nb->G;
        const unsigned* G6 = dbl ? (const unsigned*)nb->G6D : (const unsigned*)nb->G6;
        auto copy = [&](size_t w, const unsigned* from, unsigned* to, const int* unless) {
            if (w) ommCopyWords<<<(unsigned)((w + 255) / 256), 256, 0, s1>>>(w, from, to, unless);
        };
        const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer(); const int G256 = (n + 255) / 256;
        const double* box = (const double*)baroS;
        const double* extE = loop && (nat.extN || !nat.cvs.empty()) ? nat.extE : nullptr;
        ommBaroPropose<<<1, 1, 0, s1>>>(baroS, nb->energy, extE);
        CK(cudaMemsetAsync(baroCentre, 0, 3 * (size_t)baroNM * 8, s1));
        copy(fw, F, baroF, nullptr); copy(g1, G, baroG, nullptr); if (nb->prm.ljpme) copy(g1, G6, baroG + g1, nullptr);
        if (loop) {
            ommBaroCentresSorted<double3><<<G256, 256, 0, s1>>>(n, nat.x, baroOrder, nat.ident, baroMol, baroCentre);
            ommBaroTrial<double3><<<G256, 256, 0, s1>>>(n, nat.x, nullptr, nat.ident, baroMol, baroCentre, baroInv,
                baroS, const_cast<float4*>(nb->sysPos), dbl ? const_cast<double4*>(nb->sysPosD) : nullptr,
                nb->halfSkin, nb->blown);
            const void* tpos = dc() ? (const void*)nb->sysPosD : (const void*)nb->sysPos;
            for (const Native::ExtForce& E : nat.ext)
                if (E.arity == 1)
                    extLaunch(E, s1, tpos, box, box + 3, nullptr, nat.extF + 3 * (nat.extN + E.base),
                        nat.extE + 1);   // (the trial's positions and box)
            for (const Native::CVForce& C : nat.cvs) cvLaunch(C, s1, tpos, false, box, box + 3, false, nat.extE + 1);
        } else if (cu.getUseDoublePrecision()) {
            const double4* p = (const double4*)cu.getPosq().getDevicePointer();
            ommBaroCentresSorted<double4><<<G256, 256, 0, s1>>>(n, p, baroOrder, internal, baroMol, baroCentre);
            ommBaroTrial<double4><<<G256, 256, 0, s1>>>(n, p, nullptr, atomIndex, baroMol, baroCentre, baroInv, baroS,
                const_cast<float4*>(nb->sysPos), const_cast<double4*>(nb->sysPosD), nb->halfSkin, nb->blown);
        } else {
            const float4* p = (const float4*)cu.getPosq().getDevicePointer();
            ommBaroCentresSorted<float4><<<G256, 256, 0, s1>>>(n, p, baroOrder, internal, baroMol, baroCentre);
            ommBaroTrial<float4><<<G256, 256, 0, s1>>>(n, p, (const float4*)cu.getPosqCorrection().getDevicePointer(),
                atomIndex, baroMol, baroCentre, baroInv, baroS, const_cast<float4*>(nb->sysPos),
                dbl ? const_cast<double4*>(nb->sysPosD) : nullptr, nb->halfSkin, nb->blown);
        }
        nb->boxConstsFrom(box, s1); nb->influenceFrom(box, s1);
        nb->gatherAndClear(nb->sysPos, nullptr, 0, s1);
        nb->forces(true, s1, true, 3);
        ommBaroDecide<<<1, 1, 0, s1>>>(baroS, nb->energy, extE);
        if (extE && nat.extN) {
            if (dc())
                ommExtAccept<double4><<<(nat.extN + 255) / 256, 256, 0, s1>>>(
                    nat.extN, nat.extAtom, nat.extF, nat.extF + 3 * nat.extN, nat.fD, &baroS->accept);
            else
                ommExtAccept<float4><<<(nat.extN + 255) / 256, 256, 0, s1>>>(
                    nat.extN, nat.extAtom, nat.extF, nat.extF + 3 * nat.extN, nat.f, &baroS->accept);
        }
        // (a CustomCVForce's forces where the atoms now are, in the box the choice left)
        if (loop && !nat.cvs.empty()) {
            ommPosBack<<<G256, 256, 0, s1>>>(n, nat.x, const_cast<float4*>(nb->sysPos), &baroS->accept,
                dc() ? const_cast<double4*>(nb->sysPosD) : nullptr);
            for (const Native::CVForce& C : nat.cvs)
                cvLaunch(C, s1, dc() ? (const void*)nb->sysPosD : (const void*)nb->sysPos, false, box, box + 3, true,
                    nullptr);
        }
        nb->boxConstsFrom(box, s1);
        copy(fw, baroF, const_cast<unsigned*>(F), &baroS->accept);
        copy(g1, baroG, const_cast<unsigned*>(G), &baroS->accept);
        if (nb->prm.ljpme) copy(g1, baroG + g1, const_cast<unsigned*>(G6), &baroS->accept);
        CK(cudaGetLastError());
    }
    // a new box keeps the graphs (omm's force reads its box from the device; the box in the step kernel's constants is
    // written when it changes) unless another captured force takes the box as a launch argument (periodic custom
    // forces)
    bool boxInGraphs = true; Vec3 icBox[3], seenBox[3];
    // (the step kernel's constants as this integrator last wrote them, the box apart: executeIn)
    omm::IntegratorConsts ic{};
    omm::Cluster* units = nullptr;
    double* invm = nullptr;
    int* internal = nullptr;
    unsigned long long* stepCount = nullptr;
    double* ke = nullptr;
    // (by length and by whether the graph's first step re-sorts: a force counts its evaluations to the next re-sort as
    // it is captured, so a graph replayed from another count re-sorted every graph or never - graphSteps 25 cost 5% of
    // DHFR's NVT against 50. The integrator sets the count instead: a graph re-sorts at its first step (and every
    // OMM_RESORT after it) when the count is within half the graph of the interval, or not at all - two graphs a
    // length. Kept by each force's count at the first step, a run that also read its energy every 100 steps captured
    // fifty graphs.)
    std::map<long long, cudaGraphExec_t> graphs;
    const void *gPos = nullptr, *gForce = nullptr;
    cudaStream_t gs = nullptr;
#ifndef OMMOPT_NO_QUEUE
    ComputeQueue gq;
#endif
    // (by length)
    void dropGraphs() { for (auto& [len, g] : graphs) CK(cudaGraphExecDestroy(g)); graphs.clear(); nat.chain = false; }
    // the force's list by timing (omm-md's, md.cu, inside a run): where the pair kernel's cost (growing with the skins)
    // and the rebuilds' (fewer with them) balance depends on the system, the step, the hydrogens' mass and the card,
    // and the force's own choice is a table by size and step. With one omm force whose skins and overflow cap were left
    // out (a barostat or none), the run's first graphs are timed under candidates - the table's skins and the eight
    // around them (x0.8, x1.25), then the other overflow caps at the best, then once more around a best that moved -
    // then the best, its nearest rival and the force's own settings timed again in turn, the force's kept unless
    // beaten by 0.5%. Every step taken is the run's own: a candidate changes the list, not the forces. Each
    // candidate: two direct steps (the force rebuilds), a graph captured and one run untimed, then graphs for 0.12 s
    // (four at least).
    struct Tune {
        int state = 0 /* 0 not begun, 1 timing, 2 done */, phase = 1 /* 1: the next graph untimed, 2: timed */,
            stage = 0, count = 0;
        size_t i = 0;
        std::vector<std::array<double, 3>> cand;
        std::array<double, 3> base{}, bestC{}, centre{};
        double best = 1e30, t = 0;
        int rings = 0;
        long long appliedAt = -1;   // (the step the current candidate was set at: tests' messages)
        std::chrono::steady_clock::time_point t0;
        // (the stage's timings, for the runner-up; the confirmation's settings and summed times)
        std::vector<std::pair<double, std::array<double, 3>>> seen;
        std::vector<std::array<double, 3>> conf;
        std::vector<double> confT;
        std::vector<int> capsNear;   // (the caps stage's caps within 2% of its best)
    } tune;
    const bool checkEach = std::getenv("OPENMM_OPT_CHECK_EACH") != nullptr;   // (tests only)
    long long stepNow = 0;   // (the context's step count at the last graph's end: tests' messages)
    void tuneRing(const std::array<double, 3>& c, bool withCentre) {
        tune.cand.clear(); tune.i = 0; tune.centre = c;
        for (double fa : {0.8, 1.0, 1.25})
            for (double fb : {0.8, 1.0, 1.25})
                if (fa != 1.0 || fb != 1.0) tune.cand.push_back({c[0] * fa, c[1] * fb, c[2]});
        // (the centre last: timed first, in a run begun from rest, it had the first picoseconds' few relists - ApoA1's
        // read 283 us a step for the 298 it runs at, ahead of every other by that alone)
        if (withCentre) tune.cand.push_back(c);
    }
    void tuneApply(const std::array<double, 3>& c) {
        shared->links[0]->setList(c[0], c[1], (int)c[2]);
        tune.appliedAt = stepNow;
        if (checkEach)
            fprintf(stderr, "openmm-opt: list timing sets skins %.3f / %.3f cap %d at step %lld\n", c[0], c[1], (int)c[2],
                stepNow);
        warm = 0;
        tune.count = 0;
        tune.t = 0;
        tune.phase = 1;
    }
    void tuneAfterGraph(bool capturedNow, int len) {
        CK(cudaStreamSynchronize(gs));
        const auto now = std::chrono::steady_clock::now();
        if (capturedNow || tune.phase == 1) { tune.phase = 2; tune.t0 = now; return; }
        tune.t += std::chrono::duration<double>(now - tune.t0).count(); tune.t0 = now; tune.count++;
        if (tune.count < 4 || tune.t < 0.12) return;
        const double per = tune.t / (tune.count * (double)len);
        if (tune.stage == 3) {
            for (size_t k = 0; k < tune.conf.size(); k++)
                if (tune.conf[k] == tune.cand[tune.i]) tune.confT[k] += per;
            if (++tune.i < tune.cand.size()) { tuneApply(tune.cand[tune.i]); return; }
            // (the force's own settings kept unless another is faster by more than half a percent: a near tie
            // otherwise goes to whichever window read lower)
            size_t w = 0;
            for (size_t k = 1; k < tune.conf.size(); k++) if (tune.confT[k] < tune.confT[w]) w = k;
            for (size_t k = 0; k < tune.conf.size(); k++)
                if (tune.conf[k] == tune.base && tune.confT[k] <= 1.005 * tune.confT[w]) w = k;
            tune.bestC = tune.conf[w];
            tune.best = tune.confT[w] / (tune.cand.size() / tune.conf.size());
            tuneDone();
            return;
        }
        tune.seen.push_back({per, tune.cand[tune.i]});
        if (per < tune.best) { tune.best = per; tune.bestC = tune.cand[tune.i]; }
        if (++tune.i == tune.cand.size()) {
            // (each stage times its own centre again and is judged among its own candidates: a best carried from an
            // earlier stage was the least of that stage's timings, and of an earlier moment - JAC kept 128 overflow
            // atoms against none, 1.3% slower, by that)
            const bool moved = tune.bestC[0] != tune.centre[0] || tune.bestC[1] != tune.centre[1];
            if (tune.stage == 1) {
                tune.capsNear.clear();
                for (auto& [t, c] : tune.seen)
                    if (c[2] != tune.bestC[2] && t <= 1.02 * tune.best) tune.capsNear.push_back((int)c[2]);
            }
            const auto caps = [&] {
                tune.cand.clear();
                tune.i = 0;
                for (int c : {0, 128, 1024, 4096, 8192}) tune.cand.push_back({tune.bestC[0], tune.bestC[1], (double)c});
            };
            if (tune.stage == 0) { tune.stage = 1; caps(); tune.best = 1e30; tune.seen.clear();
            }
            // (then rings around a best that moved, two at most: JAC's 0.136 / 0.136 is two rings from the force's
            // 0.094 / 0.109)
            else if (tune.stage == 1 && (tune.bestC[0] != tune.base[0] || tune.bestC[1] != tune.base[1])) {
                tune.stage = 2;
                tune.rings = 1;
                tuneRing(tune.bestC, true);
                tune.best = 1e30;
                tune.seen.clear();
            } else if (tune.stage == 2 && tune.rings < 2 && moved) {
                tune.rings++;
                tuneRing(tune.bestC, true);
                tune.best = 1e30;
                tune.seen.clear();
            } else {
                // a confirmation: each stage's best is the least of single windows, and a window reads ~1% from the
                // next - DHFR's pick moved between runs, Cellulose's cap between 4096 and 8192 (8192 then 1.2% slower
                // in the run). The best, the stage's nearest runner-up (within 2%) and the force's own settings timed
                // again, in turn, three times each, and judged by their sums (DHFR NPT then kept the force's own in
                // three runs of three, 113.2-113.8 us; Cellulose NVT and ApoA1 the same pick each time)
                tune.conf = {tune.bestC};
                const std::array<double, 3>* ru = nullptr; double ruT = 1e30;
                for (auto& [t, c] : tune.seen)
                    if (c != tune.bestC && t < ruT) { ruT = t; ru = &c; }
                const auto add = [&](const std::array<double, 3>& c) {
                    if (std::find(tune.conf.begin(), tune.conf.end(), c) == tune.conf.end()) tune.conf.push_back(c);
                };
                if (ru && ruT <= 1.02 * tune.best) add(*ru);
                // (and the best's skins at a cap the caps stage could not tell from its pick: the rings after it
                // follow that pick - Cellulose NPT's 8192 at the caps stage, 0.083 / 0.200 after two rings, 1.1%
                // slower in the run than the 0.104 / 0.200 at 4096 the other runs ended on)
                for (int cap : tune.capsNear) add({tune.bestC[0], tune.bestC[1], (double)cap});
                add(tune.base);
                tune.confT.assign(tune.conf.size(), 0.0);
                if (tune.conf.size() == 1) { tuneDone(); return; }
                tune.cand.clear();
                for (int r = 0; r < 3; r++) for (auto& c : tune.conf) tune.cand.push_back(c);
                tune.i = 0;
                tune.stage = 3;
            }
        }
        tuneApply(tune.cand[tune.i]);
    }
    void tuneDone() {
        tune.state = 2; tuneApply(tune.bestC);
        // (tests only: the confirmation's times - none when there was nothing to confirm)
        if (std::getenv("OPENMM_OPT_TUNE_SAY") && tune.stage == 3)
            for (size_t k = 0; k < tune.conf.size(); k++)
                fprintf(stderr, "openmm-opt: list confirmation: skins %.3f / %.3f, cap %d: %.2f us a step%s\n",
                    tune.conf[k][0], tune.conf[k][1], (int)tune.conf[k][2],
                    tune.confT[k] / (tune.cand.size() / tune.conf.size()) * 1e6,
                    tune.conf[k] == tune.base ? " (the force's own)" : "");
        fprintf(stderr,
            "openmm-opt: list by timing: skins %.3f nm (hydrogens %.3f), overflow atoms up to %d, %.1f us a step\n",
            tune.bestC[0], tune.bestC[1], (int)tune.bestC[2], tune.best * 1e6);
    }
    // omm-md's loop in the graphs (OmmIntegrator.h's nativeLoop; md.cu's capture): the state its own - x, v in double,
    // system order - read from OpenMM's arrays before a call's first such graph (and after a step taken directly) and
    // written back before anything else reads them: a step taken directly, the call's end. The bonded terms omm's
    // (termForces and sumSlotsChunk on the engine's exception stream, into f), read from the System's forces - again
    // when OpenMM says a parameter or a force changed. A graph: the re-sort, then each step's gather, forces and
    // stepUnits.
    struct Native {
        std::string why;             // why not, from the System (empty: it can)
        // (excTerms: the exceptions among the terms, not the engine's kernel)
        bool off = false, dirty = true, live = false, used = false, checked = false, excTerms = false;
        // (chain: the last steps were a graph of this loop of even length - its last step's flags where the next
        // graph's first reads them - and sortAt the force's count it left; while the count is still that, nothing
        // re-sorted or evaluated the force between, and the next graph may start without a re-sort: OpenMM's Simulation
        // steps 10 a call)
        bool chain = false; int sortAt = 0;
        OmmSite* dSites = nullptr;
        int nSites = 0;
        OmmLocalSite* dLocal = nullptr;
        int nLocal = 0;
        OmmSymSite* dSym = nullptr;
        int nSym = 0;   // (virtual sites: ommSiteForces, ommSitePlace)
        // (ident: every atom its own index - the barostat's kernels on the loop's arrays)
        int nU = 0, lanes = 4, nSM = 0, npairs = 0; double invM = 0; int* ident = nullptr;
        // (laneSlot: 4 a unit, ommLaneSlots)
        omm::Unit* dU = nullptr; omm::UnitShape* dShape = nullptr; int* laneSlot = nullptr;
        omm::BondTerm* dB = nullptr; omm::AngleTerm* dA = nullptr; omm::TorsionTerm* dT = nullptr; omm::TermSet ts;
        omm::CmapTerm* dCmap = nullptr;
        omm::CmapMap* dCmapMap = nullptr;
        float* dCmapCoeff = nullptr;
        double* dCmapCoeffD = nullptr;
        int nCmap = 0;   // (CMAPTorsionForce's terms, their maps and coefficients)
        omm::RBTerm* dRB = nullptr; int nRB = 0;   // (RBTorsionForce's)
        double3 *x = nullptr, *v = nullptr;
        float4* f = nullptr;
        double4* fD = nullptr /* a double context's force sums */;
        double* P = nullptr;
        int *flags = nullptr, *bwork = nullptr;
        int2* pairs = nullptr;
        unsigned* span = nullptr;
        // the System's CustomExternalForces (a restraint to a place: OpenMM's kernel takes the box as a launch
        // argument, which a graph would freeze, and its energy changes with a barostat's move): each one's expression
        // compiled as OpenMM compiles it (its ExpressionUtilities' code; OpenMM's own arithmetic) into a kernel that
        // reads the box from the device - the step kernel's, or a trial's - and the loop's positions, adds into f and,
        // on a step that moves the box, keeps each particle's force and the energy: before (extF, extE[0]) and at the
        // trial (extF + 3 extN, extE[1]) (the same for a CustomBondForce, CustomAngleForce and CustomTorsionForce -
        // arity 2 to 4: forces alone, inside a molecule)
        struct ExtForce {
            CUfunction fn = nullptr;
            int np = 0, base = 0, arity = 1;
            int* atom = nullptr;
            double *prm = nullptr, *glob = nullptr;   // (parameters in double: a kernel takes them at its precision)
            int nE = 0, ng = 0;
            int *eAtom = nullptr, *eGroup = nullptr;
            double *eW = nullptr, *gSum = nullptr;
            void *gPos = nullptr, *gF = nullptr;   // (gPos, gF: the context's precision - float4, or double4 in a
                                                   // double context)   // (nE..: a CustomCentroidBondForce's groups)
            // (rmsd: an RMSDForce - prm its centred reference, gSum its sums, eW its solve's output)   // (tabs: its
            // tabulated functions' coefficients; cv: a collective variable of that CustomCVForce)
            void** tabs = nullptr;
            int cv = -1;
            bool rmsd = false;
            double refNorm = 0;
        };
        struct CVForce {
            CUfunction fn = nullptr;
            int n = 0, first = 0;
            double *glob = nullptr, *g = nullptr;
            double* e = nullptr;
            void** tabs = nullptr;
        };
        std::vector<CVForce> cvs;
        // a CustomNonbondedForce: a pair kernel compiled from its expression over the engine's list, after the engine's
        // own
        struct PairForce {
            CUfunction fn = nullptr;
            double *prm = nullptr, *glob = nullptr;
            unsigned long long* grp = nullptr;
            void** tabs = nullptr;
            int nper = 1;
            bool fold = false;
            CUfunction fnDirect = nullptr;
            CUfunction fnFused = nullptr, fnFusedE = nullptr;
            int* spRank = nullptr;
            int* spSlot = nullptr;
            int* spExStart = nullptr;
            int* spExAtom = nullptr;
            int* spExSlot = nullptr;
            int* aslot = nullptr;
            int nsp = 0, nex = 0;
        };   // (fnDirect: the few atoms of a sparse group's smaller sets against every slot, no list - spRank each
             // atom's place among them or -1, spSlot their slots)   // (fold: in the engine's own pair kernel - this
             // one for a group whose list overflowed alone)
        float2* ljTab = nullptr;
        int* ljClsAtom = nullptr;
        int ljNc = 0;
        int* ljScls = nullptr;
        int ljSlots = 0;
        bool ljSaid = false;   // (the engine's table: pairLJTable; ljScls: the slots' classes)
        bool directOnExc = false;
        std::function<void(size_t, cudaStream_t, bool)> directLaunch;
        std::function<void(size_t, cudaStream_t, bool)> listLaunch;
        cudaStream_t sPair = nullptr;
        cudaEvent_t evP0 = nullptr, evP1 = nullptr;
        bool listBeside = false;
        int fuseAt = -1;
        bool fusedRan = false,
             fuseSaid =
                 false;   // (fuseAt: the force whose expression rides in the engine's own pair kernel, ommPairFused -
                          // fusedRan: this evaluation's engine pairs ran it)   // (listBeside: the list kernels forked
                          // beside the engine's pair kernel, on sPair - afterPairs joins them)   // (directOnExc: the
                          // step's own evaluation runs the direct passes on the exceptions' stream)
        struct PairSlots {
            void* sprm = nullptr;
            unsigned long long* sgrp = nullptr;
            int* rankS = nullptr;
            size_t bytes = 0;
            int slots = 0;
        };   // (rankS: a slot's place among a direct pass's few, -1 none, -2 no atom)   // (a pair force's parameters
             // in slot order: ommSlotParams)
        std::vector<PairSlots> pairS;
        // (pairVol: their long-range corrections' coefficient - the energy times the volume)
        std::vector<PairForce> pairF; double pairVol = 0;
        // (the custom forces' device arrays, in the order a build asks for them: a build that asks the same sizes again
        // writes into them - the graphs' pointers hold, and a changed parameter or table costs no capture)
        std::vector<std::pair<void*, size_t>> extBuf; unsigned long long termHash = 0; bool termsBuilt = false;
        static bool same(const ExtForce& a, const ExtForce& b) {
            return a.fn == b.fn && a.np == b.np && a.base == b.base && a.arity == b.arity && a.atom == b.atom &&
                a.prm == b.prm && a.glob == b.glob && a.nE == b.nE && a.ng == b.ng && a.eAtom == b.eAtom &&
                a.eGroup == b.eGroup && a.eW == b.eW && a.gSum == b.gSum && a.gPos == b.gPos && a.gF == b.gF &&
                a.tabs == b.tabs && a.cv == b.cv && a.rmsd == b.rmsd && a.refNorm == b.refNorm;
        }
        static bool same(const CVForce& a, const CVForce& b) {
            return a.fn == b.fn && a.n == b.n && a.first == b.first && a.glob == b.glob && a.g == b.g && a.e == b.e &&
                a.tabs == b.tabs;
        }
        std::vector<ExtForce> ext;
        std::map<std::string, CUmodule> extModules;
        std::map<std::string, CUfunction> extKernels;
        int extN = 0;
        int* extAtom = nullptr;
        double* extF = nullptr;
        double* extE = nullptr;   // (extModules: a module by its source; extKernels: a kernel by its source and name)
        void releaseExt() {
            ext.clear();
            cvs.clear();
            pairF.clear();
            pairVol = 0;
            ljTab = nullptr;
            ljClsAtom = nullptr;
            ljNc = 0;
            for (auto& b : extBuf) cudaFree(b.first);
            extBuf.clear();
            extAtom = nullptr;
            extF = nullptr;
            extE = nullptr;
            extN = 0;
        }
        void releaseBuiltin() {
            for (void* p : {(void*)dB, (void*)dA, (void*)dT, (void*)pairs, (void*)dCmap, (void*)dCmapMap,
                     (void*)dCmapCoeff, (void*)dCmapCoeffD, (void*)dRB})
                if (p) cudaFree(p);
            dCmapCoeffD = nullptr;
            dRB = nullptr;
            nRB = 0;
            dB = nullptr;
            dA = nullptr;
            dT = nullptr;
            pairs = nullptr;
            dCmap = nullptr;
            dCmapMap = nullptr;
            dCmapCoeff = nullptr;
            nCmap = 0;
            ts.release();
            termsBuilt = false;
        }
        void releaseTerms() { releaseExt(); releaseBuiltin(); }
        void release() {
            if (sPair) {
                cudaStreamDestroy(sPair);
                cudaEventDestroy(evP0);
                cudaEventDestroy(evP1);
                sPair = nullptr;
            }
            if (ljScls) cudaFree(ljScls);
            ljScls = nullptr;
            for (PairSlots& q : pairS) {
                if (q.sprm) cudaFree(q.sprm);
                if (q.sgrp) cudaFree(q.sgrp);
                if (q.rankS) cudaFree(q.rankS);
            }
            pairS.clear();
            releaseTerms();
            for (void* p :
                {(void*)fD, (void*)dSites, (void*)dLocal, (void*)dSym, (void*)dU, (void*)dShape, (void*)laneSlot,
                    (void*)x, (void*)v, (void*)f, (void*)P, (void*)flags, (void*)bwork, (void*)span, (void*)ident})
                if (p) cudaFree(p);
            dU = nullptr;
            laneSlot = nullptr;
        }
    } nat;
    int seenParam = -1;
    static constexpr int NFL = 2 + omm::EXCAP;   // (a step's flags: relist, the overflow count, the overflow atoms)
    // (atoms: from here the loop's graphs keep the streams' priorities - the mesh's above the pairs')
    static constexpr int NATIVE_PRIORITY_MIN = 200000;
    // (a bonded term this much of the box wide, where OpenMM takes it as it stands: the loop is left)
    static constexpr float NATIVE_SPAN = 0.4f;
    bool nativeCore(std::string* why = nullptr) const {   // (all but the barostat: baroOn asks it)
        auto no = [&](const char* w) { if (why) *why = w; return false; };
        if (!nat.why.empty()) return no(nat.why.c_str());
        if (nat.off) return no("a bonded term without periodic boundary conditions came to 0.4 of the box wide");
        if (!graphable) return no("a force that cannot be captured into a graph");
        if (shared->links.size() != 1 || !shared->links[0]->nextIn)
            return no("not one force openmm-opt computes in the context");
        OmmNextIn N;
        if (!shared->links[0]->nextIn(N, false))
            return no(
                "openmm-opt's engine (not periodic, all pairs, another device's share, or its parts in separate force groups)");
        // (OpenMM's utilities' cutoff: its atoms reordered after a step - not under the loop, whose graphs leave its
        // arrays alone; so only where every such force is one the loop takes itself)
        if (cu.getNonbondedUtilities().getUseCutoff() && !pairForces)
            return no("a force with a cutoff of OpenMM's own (it reorders the atoms)");
        if (!cu.getUseMixedPrecision() && !cu.getUseDoublePrecision()) return no("not mixed or double precision");
        return true;
    }
    bool nativeOn(std::string* why = nullptr) const {
        if (!nativeCore(why)) return false;
        if (barostat && !baroOn()) { if (why) *why = "a barostat whose moves are OpenMM's own"; return false; }
        return true;
    }
    // (a double context: every force sum and the positions the custom kernels take are double - natF, the engine's
    // sysPosD)
    bool dc() const { return cu.getUseDoublePrecision(); }
    void* natF() { return dc() ? (void*)nat.fD : (void*)nat.f; }
    void groupCentres(const Native::ExtForce& E, cudaStream_t s, const void* pos) {   // (pos null: the loop's x)
        if (!pos)
            ommGroupCentres<double3><<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, nat.x, E.eAtom, E.eGroup, E.eW, E.gSum);
        else if (dc())
            ommGroupCentres<double4>
                <<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, (const double4*)pos, E.eAtom, E.eGroup, E.eW, E.gSum);
        else
            ommGroupCentres<float4>
                <<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, (const float4*)pos, E.eAtom, E.eGroup, E.eW, E.gSum);
        if (dc())
            ommGroupPos<double4><<<(E.ng + 127) / 128, 128, 0, s>>>(E.ng, E.gSum, (double4*)E.gPos, (double4*)E.gF);
        else ommGroupPos<float4><<<(E.ng + 127) / 128, 128, 0, s>>>(E.ng, E.gSum, (float4*)E.gPos, (float4*)E.gF);
    }
    void groupSpread(const Native::ExtForce& E, cudaStream_t s) {
        if (dc())
            ommGroupSpread<double4>
                <<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, E.eAtom, E.eGroup, E.eW, (const double4*)E.gF, nat.fD);
        else
            ommGroupSpread<float4>
                <<<(E.nE + 255) / 256, 256, 0, s>>>(E.nE, E.eAtom, E.eGroup, E.eW, (const float4*)E.gF, nat.f);
    }
    void rmsdValue(const Native::ExtForce& E, cudaStream_t s, const void* pos, double* eOut) {
        if (dc())
            ommRmsdSums<double4><<<(E.np + 127) / 128, 128, 0, s>>>(E.np, E.atom, E.prm, (const double4*)pos, E.gSum);
        else ommRmsdSums<float4><<<(E.np + 127) / 128, 128, 0, s>>>(E.np, E.atom, E.prm, (const float4*)pos, E.gSum);
        ommRmsdSolve<<<1, 1, 0, s>>>(E.np, E.refNorm, E.gSum, E.eW, eOut);
    }
    void rmsdForces(const Native::ExtForce& E, cudaStream_t s, const void* pos, const double* scale) {
        if (dc())
            ommRmsdForces<double4>
                <<<(E.np + 127) / 128, 128, 0, s>>>(E.np, E.atom, E.prm, (const double4*)pos, E.eW, nat.fD, scale);
        else
            ommRmsdForces<float4>
                <<<(E.np + 127) / 128, 128, 0, s>>>(E.np, E.atom, E.prm, (const float4*)pos, E.eW, nat.f, scale);
    }
    // a CustomCVForce on stream s: the variables' values (each one's energy, forces off; a centroid's centres from the
    // loop's x or from pos), the expression's derivative by each (and its energy into eOut), then - forces - each
    // variable's forces again, scaled by it, into the loop's
    void cvLaunch(const Native::CVForce& C, cudaStream_t s, const void* pos, bool centresFromX, const double* boxD,
        const double* boxO, bool forces, double* eOut) {
        CK(cudaMemsetAsync(C.e, 0, C.n * 8, s));
        for (int k = 0; k < C.n; k++) {
            const Native::ExtForce& E = nat.ext[C.first + k]; if (!E.fn && !E.rmsd) continue;
            if (E.nE) groupCentres(E, s, centresFromX ? nullptr : pos);
            if (E.rmsd) { rmsdValue(E, s, pos, C.e + k); continue; }
            extLaunch(E, s, E.nE ? E.gPos : pos, boxD, boxO, nullptr, nullptr, C.e + k);
        }
        {
            const double* e = C.e;
            const double* gl = C.glob;
            double* g = C.g;
            void** tabs = C.tabs;
            void* args[] = {&e, &gl, &g, &tabs, &eOut};
            if (cuLaunchKernel(C.fn, 1, 1, 1, 1, 1, 1, 0, (CUstream)s, args, nullptr) != CUDA_SUCCESS)
                throw OpenMMException("openmm-opt: a CustomCVForce's kernel could not be launched");
        }
        if (!forces) return;
        for (int k = 0; k < C.n; k++) {
            const Native::ExtForce& E = nat.ext[C.first + k]; if (!E.fn && !E.rmsd) continue;
            if (E.rmsd) { rmsdForces(E, s, pos, C.g + k); continue; }
            if (E.nE) { extLaunch(E, s, E.gPos, boxD, boxO, E.gF, nullptr, nullptr, C.g + k); groupSpread(E, s); }
            else extLaunch(E, s, pos, boxD, boxO, natF(), nullptr, nullptr, C.g + k);
        }
    }
    void extLaunch(const Native::ExtForce& E, cudaStream_t s, const void* pos, const double* boxD, const double* boxO,
        void* f, double* keep, double* e, const double* scale = nullptr) {
        int np = E.np; const int* atom = E.atom; const double *prm = E.prm, *glob = E.glob;
        void** tabs = E.tabs;
        void* args[] = {&np, &atom, &prm, &glob, &pos, &boxD, &boxO, &f, &keep, &e, &scale, &tabs};
        if (cuLaunchKernel(E.fn, (np + 127) / 128, 1, 1, 128, 1, 1, 0, (CUstream)s, args, nullptr) != CUDA_SUCCESS)
            throw OpenMMException("openmm-opt: a custom force's kernel could not be launched");
    }
    // the System's bonded forces as omm's terms (their parameters as the forces hold them now)
    // (true: the device's arrays or kernels are not those a captured graph holds)
    bool nativeBuild(ContextImpl& context, cudaStream_t gs) {
        const System& system = context.getSystem();
        CK(cudaStreamSynchronize(gs)); bool changed = false;
        std::vector<omm::BondTerm> hb;
        std::vector<omm::AngleTerm> ha;
        std::vector<omm::TorsionTerm> ht;
        std::vector<omm::ExceptionTerm> hx;
        std::vector<int2> pr;
        std::vector<omm::CmapTerm> hc;
        std::vector<omm::CmapMap> hm;
        std::vector<float> hcf;
        std::vector<double> hcfD;
        std::vector<omm::RBTerm> hr;
        for (int i = 0; i < system.getNumForces(); i++) {
            const Force& f = system.getForce(i); const bool plain = !f.usesPeriodicBoundaryConditions();
            if (!((intGroups >> f.getForceGroup()) & 1)) continue;
            // (a double context: the harmonic and torsion forces are compiled kernels in double, as a CustomCVForce's
            // variables are - below; CMAP its own)
            if (dc() && !dynamic_cast<const CMAPTorsionForce*>(&f)) continue;
            if (auto* b = dynamic_cast<const HarmonicBondForce*>(&f))
                for (int k = 0; k < b->getNumBonds(); k++) {
                    int p, q;
                    double r0, kk;
                    b->getBondParameters(k, p, q, r0, kk);
                    hb.push_back({p, q, (float)r0, (float)kk});
                    if (plain) pr.push_back(make_int2(p, q));
                }
            else if (auto* a = dynamic_cast<const HarmonicAngleForce*>(&f))
                for (int k = 0; k < a->getNumAngles(); k++) {
                    int p, q, r;
                    double t0, kk;
                    a->getAngleParameters(k, p, q, r, t0, kk);
                    ha.push_back({p, q, r, (float)t0, (float)kk});
                    if (plain) {
                        pr.push_back(make_int2(p, q));
                        pr.push_back(make_int2(q, r));
                    }
                }
            else if (auto* t = dynamic_cast<const PeriodicTorsionForce*>(&f))
                for (int k = 0; k < t->getNumTorsions(); k++) {
                    int p, q, r, u, per;
                    double ph, kk;
                    t->getTorsionParameters(k, p, q, r, u, per, ph, kk);
                    ht.push_back({p, q, r, u, per, (float)ph, (float)kk});
                    if (plain) {
                        pr.push_back(make_int2(p, q));
                        pr.push_back(make_int2(q, r));
                        pr.push_back(make_int2(r, u));
                    }
                }
            else if (auto* rb = dynamic_cast<const RBTorsionForce*>(&f))
                for (int k = 0; k < rb->getNumTorsions(); k++) {
                    omm::RBTerm T;
                    double c[6];
                    rb->getTorsionParameters(k, T.a[0], T.a[1], T.a[2], T.a[3], c[0], c[1], c[2], c[3], c[4], c[5]);
                    for (int j = 0; j < 6; j++) T.c[j] = (float)c[j];
                    hr.push_back(T);
                    if (plain)
                        for (int j = 0; j < 3; j++) pr.push_back(make_int2(T.a[j], T.a[j + 1]));
                }
            else if (auto* cm = dynamic_cast<const CMAPTorsionForce*>(&f)) {
                const int base = (int)hm.size();
                for (int m = 0; m < cm->getNumMaps(); m++) {
                    int size; std::vector<double> en; cm->getMapParameters(m, size, en);
                    std::vector<std::vector<double>> c; CMAPTorsionForceImpl::calcMapDerivatives(size, en, c);
                    hm.push_back({(int)hcf.size(), size});
                    for (int g = 0; g < size * size; g++)
                        for (int k = 0; k < 16; k++) {
                            hcf.push_back((float)c[g][k]);
                            hcfD.push_back(c[g][k]);
                        }
                }
                for (int k = 0; k < cm->getNumTorsions(); k++) {
                    omm::CmapTerm T;
                    int m;
                    cm->getTorsionParameters(k, m, T.a[0], T.a[1], T.a[2], T.a[3], T.a[4], T.a[5], T.a[6], T.a[7]);
                    T.map = base + m;
                    hc.push_back(T);
                    if (plain) for (int j : {0, 1, 2, 4, 5, 6}) pr.push_back(make_int2(T.a[j], T.a[j + 1]));
                }
            }
        }
        auto up = [](const void* h, size_t bytes) {
            void* d;
            CK(cudaMalloc(&d, std::max<size_t>(bytes, 8)));
            if (bytes) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
            return d;
        };
        // the custom forces: a kernel an expression (with its parameters' names, the kind, whether periodic), the
        // terms' atoms and parameters as the forces hold them now. A bond's, an angle's and a torsion's geometry and
        // forces are OpenMM's own kernels' (bondForce.cc, angleForce.cc, torsionForce.cc), periodic or not as the force
        // says.
        {
            std::vector<int> extAtoms;
            const std::vector<Native::ExtForce> oldExt = nat.ext;
            const std::vector<Native::CVForce> oldCvs = nat.cvs;
            const std::vector<Native::PairForce> oldPair = nat.pairF;
            const float2* oldLj = nat.ljTab;
            const int oldLjNc = nat.ljNc;
            const int* oldLjCls = nat.ljClsAtom;
            nat.ext.clear();
            nat.cvs.clear();
            nat.pairF.clear();
            nat.pairVol = 0;
            nat.ljTab = nullptr;
            nat.ljClsAtom = nullptr;
            nat.ljNc = 0;
            size_t slot = 0;
            auto upR = [&](const void* h, size_t bytes) -> void* {
                const size_t b = std::max<size_t>(bytes, 8);
                void* d;
                if (slot < nat.extBuf.size() && nat.extBuf[slot].second == b) d = nat.extBuf[slot].first;
                else {
                    changed = true;
                    CK(cudaMalloc(&d, b));
                    if (slot < nat.extBuf.size()) {
                        cudaFree(nat.extBuf[slot].first);
                        nat.extBuf[slot] = {d, b};
                    } else nat.extBuf.push_back({d, b});
                }
                slot++;
                if (bytes && h) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
                return d;
            };
            // a compiled source's kernel (by the source itself: a tabulated function's shape is in it, its values are
            // not) (the force sums' precision: the context's)
            const std::string fDef = std::string("#define OMM_F ") + (dc() ? "double" : "float") + "\n";
            auto kernelOf = [&](const std::string& src, const char* name) {
                const std::string key = src + '\0' + name;
                auto it = nat.extKernels.find(key);
                if (it == nat.extKernels.end()) {
                    auto m = nat.extModules.find(src);
                    if (m == nat.extModules.end()) m = nat.extModules.emplace(src, cu.createModule(src)).first;
                    it = nat.extKernels.emplace(key, cu.getKernel(m->second, name)).first;
                }
                return it->second;
            };
            // tabulated functions: OpenMM's placeholders for the parser, its coefficients on the device (a table a
            // pointer in tabs), and the names its generated code reads them by - macros over tabs, typed by the width
            struct Tables {
                std::map<std::string, Lepton::CustomFunction*> fns;
                std::vector<const TabulatedFunction*> tfs;
                std::vector<std::pair<std::string, std::string>> names;
                std::string defs;
                void** tabs = nullptr;
            };
            auto tables = [&](int count, const std::function<const TabulatedFunction&(int)>& get,
                              const std::function<std::string(int)>& name, Tables& T) {
                std::vector<void*> ptrs;
                for (int q = 0; q < count; q++) {
                    const TabulatedFunction& tf = get(q);
                    int width;
                    const std::vector<float> cf = cu.getExpressionUtilities().computeFunctionCoefficients(tf, width);
                    if (width != 1 && width != 2 && width != 4)
                        throw OpenMMException("openmm-opt: a tabulated function of a width not 1, 2 or 4");
                    T.fns[name(q)] = cu.getExpressionUtilities().getFunctionPlaceholder(tf);
                    T.tfs.push_back(&tf);
                    T.names.push_back({name(q), "ommTab" + std::to_string(q)});
                    T.defs += "#define ommTab" + std::to_string(q) + " ((const float" +
                        (width == 1 ? std::string("") : std::to_string(width)) + "*) tabs[" + std::to_string(q) +
                        "])\n";
                    ptrs.push_back(upR(cf.data(), cf.size() * 4));
                }
                if (count) T.tabs = (void**)upR(ptrs.data(), ptrs.size() * sizeof(void*));
            };
            // one force's kernel and arrays (inner: a CustomCVForce's collective variable - no part in a barostat's
            // move)
            auto make = [&](const Force& f, Native::ExtForce& E, bool inner) -> bool {
                // (the listed atoms - every one where none is listed; the reference centred on them, OpenMM's way)
                if (auto* rf = dynamic_cast<const RMSDForce*>(&f)) {
                    std::vector<int> at = rf->getParticles();
                    if (at.empty())
                        for (int a = 0; a < n; a++) at.push_back(a);
                    const std::vector<Vec3>& rp = rf->getReferencePositions();
                    Vec3 mean;
                    for (int a : at) mean += rp[a];
                    mean /= (double)at.size();
                    std::vector<double> hr3(3 * at.size());
                    double norm = 0;
                    for (size_t k = 0; k < at.size(); k++) {
                        const Vec3 q = rp[at[k]] - mean;
                        for (int d = 0; d < 3; d++) {
                            hr3[3 * k + d] = q[d];
                            norm += hr3[3 * k + d] * hr3[3 * k + d];
                        }
                    }
                    E = Native::ExtForce{};
                    E.rmsd = true;
                    E.np = (int)at.size();
                    E.arity = 2;
                    E.refNorm = norm;
                    E.atom = (int*)upR(at.data(), at.size() * 4);
                    E.prm = (double*)upR(hr3.data(), hr3.size() * 8);
                    E.gSum = (double*)upR(nullptr, 13 * 8);
                    CK(cudaMemset(E.gSum, 0, 13 * 8));
                    E.eW = (double*)upR(nullptr, 16 * 8);
                    return true;
                }
                int arity = 0, kind = 0, np = 0, nper = 0, ng = 0;
                const CustomCompoundBondForce* compound = nullptr;
                const CustomCentroidBondForce* centroid = nullptr;
                std::string expr;
                std::vector<std::string> pn, gn;
                std::vector<int> atoms;
                std::vector<double> hp;
                std::vector<double> pv;
                // (the values OpenMM's own kernels compute with, so that a double context's loop is its step to
                // rounding: its harmonic, torsion and custom bond / angle / torsion / external kernels hold their
                // parameters, and every custom force its global parameters, in single precision in any context;
                // compound and centroid bonds' per-bond ones in double)
                auto asFloat = [](std::vector<double>& v) {
                    for (double& q : v) q = (double)(float)q;
                };
                auto take = [&](std::initializer_list<int> at) {
                    for (int a : at) atoms.push_back(a);
                    for (int j = 0; j < nper; j++) hp.push_back(pv[j]);
                };
                if (auto* ce = dynamic_cast<const CustomExternalForce*>(&f)) {
                    arity = 1;
                    np = ce->getNumParticles();
                    nper = ce->getNumPerParticleParameters();
                    ng = ce->getNumGlobalParameters();
                    expr = ce->getEnergyFunction();
                    for (int k = 0; k < nper; k++) pn.push_back(ce->getPerParticleParameterName(k));
                    for (int k = 0; k < ng; k++) gn.push_back(ce->getGlobalParameterName(k));
                    for (int k = 0; k < np; k++) {
                        int a;
                        ce->getParticleParameters(k, a, pv);
                        asFloat(pv);
                        take({a});
                    }
                } else if (auto* cb = dynamic_cast<const CustomBondForce*>(&f)) {
                    arity = 2;
                    np = cb->getNumBonds();
                    nper = cb->getNumPerBondParameters();
                    ng = cb->getNumGlobalParameters();
                    expr = cb->getEnergyFunction();
                    for (int k = 0; k < nper; k++) pn.push_back(cb->getPerBondParameterName(k));
                    for (int k = 0; k < ng; k++) gn.push_back(cb->getGlobalParameterName(k));
                    for (int k = 0; k < np; k++) {
                        int a, b;
                        cb->getBondParameters(k, a, b, pv);
                        asFloat(pv);
                        take({a, b});
                    }
                } else if (auto* ca = dynamic_cast<const CustomAngleForce*>(&f)) {
                    arity = 3;
                    np = ca->getNumAngles();
                    nper = ca->getNumPerAngleParameters();
                    ng = ca->getNumGlobalParameters();
                    expr = ca->getEnergyFunction();
                    for (int k = 0; k < nper; k++) pn.push_back(ca->getPerAngleParameterName(k));
                    for (int k = 0; k < ng; k++) gn.push_back(ca->getGlobalParameterName(k));
                    for (int k = 0; k < np; k++) {
                        int a, b, c;
                        ca->getAngleParameters(k, a, b, c, pv);
                        asFloat(pv);
                        take({a, b, c});
                    }
                } else if (auto* ct = dynamic_cast<const CustomTorsionForce*>(&f)) {
                    arity = 4;
                    np = ct->getNumTorsions();
                    nper = ct->getNumPerTorsionParameters();
                    ng = ct->getNumGlobalParameters();
                    expr = ct->getEnergyFunction();
                    for (int k = 0; k < nper; k++) pn.push_back(ct->getPerTorsionParameterName(k));
                    for (int k = 0; k < ng; k++) gn.push_back(ct->getGlobalParameterName(k));
                    for (int k = 0; k < np; k++) {
                        int a, b, c, d;
                        ct->getTorsionParameters(k, a, b, c, d, pv);
                        asFloat(pv);
                        take({a, b, c, d});
                    }
                } else if (auto* cc = dynamic_cast<const CustomCompoundBondForce*>(&f)) {
                    // (its functions of particles are rewritten by OpenMM as functions of points - prepareExpression -
                    // and the forces are the expression's derivatives by each particle's coordinates)
                    compound = cc;
                    kind = 5;
                    arity = cc->getNumParticlesPerBond();
                    np = cc->getNumBonds();
                    nper = cc->getNumPerBondParameters();
                    ng = cc->getNumGlobalParameters();
                    expr = cc->getEnergyFunction();
                    for (int k = 0; k < nper; k++) pn.push_back(cc->getPerBondParameterName(k));
                    for (int k = 0; k < ng; k++) gn.push_back(cc->getGlobalParameterName(k));
                    std::vector<int> ps;
                    for (int k = 0; k < np; k++) {
                        cc->getBondParameters(k, ps, pv);
                        for (int a : ps) atoms.push_back(a);
                        for (int j = 0; j < nper; j++) hp.push_back(pv[j]);
                    }
                } else if (auto* cg = dynamic_cast<const CustomCentroidBondForce*>(&f)) {
                    centroid = cg;
                    kind = 5;
                    arity = cg->getNumGroupsPerBond();
                    np = cg->getNumBonds();
                    nper = cg->getNumPerBondParameters();
                    ng = cg->getNumGlobalParameters();
                    expr = cg->getEnergyFunction();
                    for (int k = 0; k < nper; k++) pn.push_back(cg->getPerBondParameterName(k));
                    for (int k = 0; k < ng; k++) gn.push_back(cg->getGlobalParameterName(k));
                    std::vector<int> gs_;
                    for (int k = 0; k < np; k++) {
                        cg->getBondParameters(k, gs_, pv);
                        for (int a : gs_) atoms.push_back(a);
                        for (int j = 0; j < nper; j++) hp.push_back(pv[j]);
                    }
                }
                // (as a CustomCVForce's variables: OpenMM's forms as expressions)
                else if (auto* hbf = dynamic_cast<const HarmonicBondForce*>(inner || dc() ? &f : nullptr)) {
                    arity = 2;
                    np = hbf->getNumBonds();
                    nper = 2;
                    expr = "0.5*k*(r-r0)^2";
                    pn = {"r0", "k"};
                    pv.resize(2);
                    for (int k = 0; k < np; k++) {
                        int a, b;
                        hbf->getBondParameters(k, a, b, pv[0], pv[1]);
                        asFloat(pv);
                        take({a, b});
                    }
                } else if (auto* haf = dynamic_cast<const HarmonicAngleForce*>(inner || dc() ? &f : nullptr)) {
                    arity = 3;
                    np = haf->getNumAngles();
                    nper = 2;
                    expr = "0.5*k*(theta-theta0)^2";
                    pn = {"theta0", "k"};
                    pv.resize(2);
                    for (int k = 0; k < np; k++) {
                        int a, b, c;
                        haf->getAngleParameters(k, a, b, c, pv[0], pv[1]);
                        asFloat(pv);
                        take({a, b, c});
                    }
                    // (OpenMM's angle is the dihedral less pi: its cosine the dihedral's, negated)
                } else if (auto* rbf = dynamic_cast<const RBTorsionForce*>(inner || dc() ? &f : nullptr)) {
                    arity = 4;
                    np = rbf->getNumTorsions();
                    nper = 6;
                    expr = "c0-c1*ct+c2*ct^2-c3*ct^3+c4*ct^4-c5*ct^5; ct=cos(theta)";
                    pn = {"c0", "c1", "c2", "c3", "c4", "c5"};
                    pv.resize(6);
                    for (int k = 0; k < np; k++) {
                        int a, b, c, d;
                        rbf->getTorsionParameters(k, a, b, c, d, pv[0], pv[1], pv[2], pv[3], pv[4], pv[5]);
                        asFloat(pv);
                        take({a, b, c, d});
                    }
                } else if (auto* ptf = dynamic_cast<const PeriodicTorsionForce*>(inner || dc() ? &f : nullptr)) {
                    arity = 4;
                    np = ptf->getNumTorsions();
                    nper = 3;
                    expr = "k*(1+cos(n*theta-theta0))";
                    pn = {"n", "theta0", "k"};
                    pv.resize(3);
                    for (int k = 0; k < np; k++) {
                        int a, b, c, d, per;
                        ptf->getTorsionParameters(k, a, b, c, d, per, pv[1], pv[2]);
                        pv[0] = per;
                        asFloat(pv);
                        // (OpenMM's kernel multiplies k and the periodicity in single precision: that product here,
                        // over the periodicity)
                        if (per) pv[2] = (double)((float)pv[2] * (float)per) / per;
                        take({a, b, c, d});
                    }
                }
                if (!kind) kind = arity;
                if (!arity || !np) return false;
                const bool periodic = kind > 1 && f.usesPeriodicBoundaryConditions();
                CUfunction fn = nullptr;
                Tables TB;
                if (compound)
                    tables(
                        compound->getNumTabulatedFunctions(),
                        [&](int q) -> const TabulatedFunction& { return compound->getTabulatedFunction(q); },
                        [&](int q) { return compound->getTabulatedFunctionName(q); }, TB);
                if (centroid)
                    tables(
                        centroid->getNumTabulatedFunctions(),
                        [&](int q) -> const TabulatedFunction& { return centroid->getTabulatedFunction(q); },
                        [&](int q) { return centroid->getTabulatedFunctionName(q); }, TB);
                {
                    std::map<std::string, Lepton::CustomFunction*> fns = TB.fns;
                    if (kind == 1)
                        fns["periodicdistance"] = cu.getExpressionUtilities().getPeriodicDistancePlaceholder();
                    const Lepton::ParsedExpression en = centroid
                        ? CustomCentroidBondForceImpl::prepareExpression(*centroid, fns).optimize()
                        : compound ? CustomCompoundBondForceImpl::prepareExpression(*compound, fns).optimize()
                                   : Lepton::Parser::parse(expr, fns).optimize();
                    std::string geo, app;
                    std::map<std::string, Lepton::ParsedExpression> ex;
                    std::map<std::string, std::string> vars;
                    ex["energy += "] = en;
                    if (kind == 5)
                        for (int q = 1; q <= arity; q++) {
                            const std::string i_ = std::to_string(q);
                            for (const char* ax : {"x", "y", "z"}) {
                                const std::string v = ax + i_;
                                ex["real dEd" + v + " = "] = en.differentiate(v).optimize();
                                vars[v] = "pos" + i_ + "." + ax;
                            }
                            geo += "    const int a" + i_ + " = atom[" + std::to_string(arity) + "*index+" +
                                std::to_string(q - 1) + "];\n    const real4 pos" + i_ + " = posq[a" + i_ + "];\n";
                            app += "    OMM_SUB(a" + i_ + ", make_real3(dEdx" + i_ + ", dEdy" + i_ + ", dEdz" + i_ +
                                "))\n";
                        }
                    else if (kind == 1) {
                        ex["real dEdX = "] = en.differentiate("x").optimize();
                        ex["real dEdY = "] = en.differentiate("y").optimize();
                        ex["real dEdZ = "] = en.differentiate("z").optimize();
                        vars["x"] = "pos1.x";
                        vars["y"] = "pos1.y";
                        vars["z"] = "pos1.z";
                    } else if (kind == 2) {
                        ex["real dEdR = "] = en.differentiate("r").optimize();
                        vars["r"] = "r";
                    } else {
                        ex["real dEdAngle = "] = en.differentiate("theta").optimize();
                        vars["theta"] = "theta";
                    }
                    for (int k = 0; k < nper; k++)
                        vars[pn[k]] = "((real) prm[" + std::to_string(nper) + "*ommI+" + std::to_string(k) + "])";
                    for (int k = 0; k < ng; k++) vars[gn[k]] = "((real) globals[" + std::to_string(k) + "])";
                    const std::string pbc = periodic ? "APPLY_PERIODIC_TO_DELTA" : "OMM_NO_PBC";
                    static const char* geometry[5] = {"",
                        "    const int a1 = atom[index];\n    const real4 pos1 = posq[a1];\n",
                        // (bondForce.cc)
                        "    const int a1 = atom[2*index], a2 = atom[2*index+1];\n    const real4 pos1 = posq[a1], pos2 = posq[a2];\n"
                        "    real3 delta = make_real3(pos2.x-pos1.x, pos2.y-pos1.y, pos2.z-pos1.z);\n    OMM_PBC(delta)\n"
                        "    real r = SQRT(delta.x*delta.x + delta.y*delta.y + delta.z*delta.z);\n",
                        // (angleForce.cc)
                        "    const int a1 = atom[3*index], a2 = atom[3*index+1], a3 = atom[3*index+2];\n    const real4 pos1 = posq[a1], pos2 = posq[a2], pos3 = posq[a3];\n"
                        "    real3 v0 = make_real3(pos2.x-pos1.x, pos2.y-pos1.y, pos2.z-pos1.z);\n    real3 v1 = make_real3(pos2.x-pos3.x, pos2.y-pos3.y, pos2.z-pos3.z);\n    OMM_PBC(v0)\n    OMM_PBC(v1)\n"
                        "    real3 cp = oX(v0, v1);\n    real rp = cp.x*cp.x + cp.y*cp.y + cp.z*cp.z;\n    rp = max(SQRT(rp), (real) 1.0e-06f);\n"
                        "    real r21 = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z;\n    real r23 = v1.x*v1.x + v1.y*v1.y + v1.z*v1.z;\n    real dotp = v0.x*v1.x + v0.y*v1.y + v0.z*v1.z;\n"
                        "    real cosine = min(max(dotp*RSQRT(r21*r23), (real) -1), (real) 1);\n    real theta = ACOS(cosine);\n",
                        // (torsionForce.cc)
                        "    const int a1 = atom[4*index], a2 = atom[4*index+1], a3 = atom[4*index+2], a4 = atom[4*index+3];\n    const real4 pos1 = posq[a1], pos2 = posq[a2], pos3 = posq[a3], pos4 = posq[a4];\n"
                        "    real3 v0 = make_real3(pos1.x-pos2.x, pos1.y-pos2.y, pos1.z-pos2.z);\n    real3 v1 = make_real3(pos3.x-pos2.x, pos3.y-pos2.y, pos3.z-pos2.z);\n    real3 v2 = make_real3(pos3.x-pos4.x, pos3.y-pos4.y, pos3.z-pos4.z);\n"
                        "    OMM_PBC(v0)\n    OMM_PBC(v1)\n    OMM_PBC(v2)\n"
                        "    real3 cp0 = oX(v0, v1);\n    real3 cp1 = oX(v1, v2);\n    real cosangle = oD(cp0, cp1)*RSQRT(oD(cp0, cp0)*oD(cp1, cp1));\n    real theta;\n"
                        "    if (cosangle > 0.99f || cosangle < -0.99f) {\n        real3 cross_prod = oX(cp0, cp1);\n        real scale = oD(cp0, cp0)*oD(cp1, cp1);\n"
                        "        theta = ASIN(SQRT(oD(cross_prod, cross_prod)/scale));\n        if (cosangle < 0)\n            theta = (real) 3.14159265358979323846-theta;\n    }\n    else\n        theta = ACOS(cosangle);\n"
                        "    theta = (oD(v0, cp1) >= 0 ? theta : -theta);\n"};
                    static const char* apply[5] = {"",
                        "    real3 force1 = make_real3(-dEdX, -dEdY, -dEdZ);\n    if (keep) { keep[3*index] = force1.x; keep[3*index+1] = force1.y; keep[3*index+2] = force1.z; }\n    OMM_ADD(a1, force1)\n",
                        "    dEdR = (r > 0) ? (dEdR / r) : 0;\n    real3 force1 = oS(delta, dEdR);\n    OMM_ADD(a1, force1)\n    OMM_SUB(a2, force1)\n",
                        "    real3 force1 = oS(oX(v0, cp), dEdAngle/(r21*rp));\n    real3 force3 = oS(oX(cp, v1), dEdAngle/(r23*rp));\n    OMM_ADD(a1, force1)\n    OMM_SUB(a2, oA(force1, force3))\n    OMM_ADD(a3, force3)\n",
                        "    real normCross1 = oD(cp0, cp0);\n    real normSqrBC = oD(v1, v1);\n    real normBC = SQRT(normSqrBC);\n    real normCross2 = oD(cp1, cp1);\n    real dp = RECIP(normSqrBC);\n"
                        "    real4 ff = make_real4((-dEdAngle*normBC)/normCross1, oD(v0, v1)*dp, oD(v2, v1)*dp, (dEdAngle*normBC)/normCross2);\n"
                        "    real3 force1 = oS(cp0, ff.x);\n    real3 force4 = oS(cp1, ff.w);\n    real3 sv = oA(oS(force1, ff.y), oS(force4, -ff.z));\n"
                        "    OMM_ADD(a1, force1)\n    OMM_ADD(a2, oA(sv, oS(force1, -1)))\n    OMM_SUB(a3, oA(sv, force4))\n    OMM_ADD(a4, force4)\n"};
                    const std::string src = fDef + "#ifndef M_PI\n#define M_PI 3.14159265358979323846\n#endif\n" +
                        CudaKernelSources::vectorOps + CommonKernelSources::pointFunctions + TB.defs +
                        std::string("#define OMM_NO_PBC(d)\n#define OMM_PBC(d) ") + pbc +
                        "(d)\n"
                        "#define OMM_ADD(a_, v_) if (f) { const real3 w_ = v_; atomicAdd(&f[4*(a_)], (OMM_F) (sc_*w_.x)); atomicAdd(&f[4*(a_)+1], (OMM_F) (sc_*w_.y)); atomicAdd(&f[4*(a_)+2], (OMM_F) (sc_*w_.z)); }\n"
                        "#define OMM_SUB(a_, v_) if (f) { const real3 w_ = v_; atomicAdd(&f[4*(a_)], (OMM_F) (-sc_*w_.x)); atomicAdd(&f[4*(a_)+1], (OMM_F) (-sc_*w_.y)); atomicAdd(&f[4*(a_)+2], (OMM_F) (-sc_*w_.z)); }\n"
                        "__device__ real3 oX(real3 a, real3 b) { return make_real3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x); }\n"
                        "__device__ real oD(real3 a, real3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }\n"
                        "__device__ real3 oS(real3 a, real b) { return make_real3(a.x*b, a.y*b, a.z*b); }\n"
                        "__device__ real3 oA(real3 a, real3 b) { return make_real3(a.x+b.x, a.y+b.y, a.z+b.z); }\n"
                        "extern \"C\" __global__ void ommCustom(int np, const int* __restrict__ atom, const double* __restrict__ prm, const double* __restrict__ globals,\n"
                        "        const real4* __restrict__ posq, const double* __restrict__ boxD, const double* __restrict__ boxO, OMM_F* f, double* __restrict__ keep, double* eOut, const double* scale, void** tabs) {\n"
                        "    const int index = blockIdx.x*blockDim.x+threadIdx.x;\n    if (index >= np) return;\n    const int ommI = index;\n    const real sc_ = scale ? (real) *scale : 1;\n"
                        "    const real4 periodicBoxSize = make_real4((real) boxD[0], (real) boxD[1], (real) boxD[2], 0);\n"
                        "    const real4 invPeriodicBoxSize = make_real4((real) (1/boxD[0]), (real) (1/boxD[1]), (real) (1/boxD[2]), 0);\n"
                        "    const real4 periodicBoxVecX = make_real4(periodicBoxSize.x, 0, 0, 0);\n"
                        "    const real4 periodicBoxVecY = make_real4((real) boxO[0], periodicBoxSize.y, 0, 0);\n"
                        "    const real4 periodicBoxVecZ = make_real4((real) boxO[1], (real) boxO[2], periodicBoxSize.z, 0);\n" +
                        (kind == 5 ? geo : std::string(geometry[kind])) + "    mixed energy = 0;\n" +
                        cu.getExpressionUtilities().createExpressions(
                            ex, vars, TB.tfs, TB.names, "temp", "real", periodic) +
                        (kind == 5 ? app : std::string(apply[kind])) +
                        "    if (eOut) atomicAdd(eOut, (double) energy);\n}\n";
                    fn = kernelOf(src, "ommCustom");
                }
                E = Native::ExtForce{};
                E.fn = fn;
                E.tabs = TB.tabs;
                E.np = np;
                E.arity = kind == 1 && !inner ? 1 : 2;
                E.base = (int)extAtoms.size();   // (arity: 1 a CustomExternalForce - the barostat's; else a bonded one)
                std::vector<double> hg(ng);
                for (int k = 0; k < ng; k++) hg[k] = (double)(float)context.getParameter(gn[k]);   // (globals too)
                E.atom = (int*)upR(atoms.data(), atoms.size() * 4);
                E.prm = (double*)upR(hp.data(), hp.size() * 8);
                E.glob = (double*)upR(hg.data(), hg.size() * 8);
                if (kind == 1 && !inner) extAtoms.insert(extAtoms.end(), atoms.begin(), atoms.end());
                if (centroid) {   // (the groups: each atom's normalised weight, OpenMM's)
                    std::vector<std::vector<double>> wts;
                    CustomCentroidBondForceImpl::computeNormalizedWeights(*centroid, system, wts);
                    std::vector<int> ea, eg;
                    std::vector<double> ew;
                    std::vector<int> ps;
                    std::vector<double> ws;
                    for (int g = 0; g < centroid->getNumGroups(); g++) {
                        centroid->getGroupParameters(g, ps, ws);
                        for (size_t k = 0; k < ps.size(); k++) {
                            ea.push_back(ps[k]);
                            eg.push_back(g);
                            ew.push_back(wts[g][k]);
                        }
                    }
                    E.nE = (int)ea.size();
                    E.ng = centroid->getNumGroups();
                    E.eAtom = (int*)upR(ea.data(), ea.size() * 4);
                    E.eGroup = (int*)upR(eg.data(), eg.size() * 4);
                    E.eW = (double*)upR(ew.data(), ew.size() * 8);
                    E.gSum = (double*)upR(nullptr, 3 * (size_t)E.ng * 8);
                    CK(cudaMemset(E.gSum, 0, 3 * (size_t)E.ng * 8));
                    E.gPos = upR(nullptr, E.ng * (dc() ? sizeof(double4) : sizeof(float4)));
                    E.gF = upR(nullptr, E.ng * (dc() ? sizeof(double4) : sizeof(float4)));
                }
                return true;
            };
            for (int i = 0; i < system.getNumForces(); i++) {
                const Force& f = system.getForce(i);
                if (!((intGroups >> f.getForceGroup()) & 1)) continue;
                if (auto* cn = dynamic_cast<const CustomNonbondedForce*>(&f)) {
                    // the pair kernel: the engine's list a group a warp (each entry's image, its mask of the group's
                    // atoms in reach and not excluded), the expression and its derivative by r a pair inside the
                    // force's own cutoff - OpenMM's switching function, its interaction groups (a pair once a group
                    // that holds it) - forces into the engine's slots, the energy into the engine's. A group whose list
                    // overflowed its room (the engine takes its pairs from the columns until the host grows the list):
                    // every later slot, by the nearest image
                    const int nper0 = cn->getNumPerParticleParameters(), ncv = cn->getNumComputedValues(),
                              nper = nper0 + ncv,
                              ng = cn->getNumGlobalParameters();   // (a computed value: one more parameter a particle)
                    Tables TB;
                    tables(
                        cn->getNumTabulatedFunctions(),
                        [&](int q) -> const TabulatedFunction& { return cn->getTabulatedFunction(q); },
                        [&](int q) { return cn->getTabulatedFunctionName(q); }, TB);
                    const Lepton::ParsedExpression en =
                        Lepton::Parser::parse(cn->getEnergyFunction(), TB.fns).optimize();
                    std::map<std::string, Lepton::ParsedExpression> ex;
                    std::map<std::string, std::string> vars;
                    ex["real ommE = "] = en;
                    ex["real dEdR = "] = en.differentiate("r").optimize();
                    vars["r"] = "r";
                    for (int k = 0; k < nper; k++) {
                        std::string nm, ex_;
                        if (k < nper0) nm = cn->getPerParticleParameterName(k);
                        else cn->getComputedValueParameters(k - nper0, nm, ex_);
                        vars[nm + "1"] = "((real) pi_[" + std::to_string(k) + "])";
                        vars[nm + "2"] = "((real) pj_[" + std::to_string(k) + "])";
                    }
                    std::vector<double> hg(ng);
                    for (int k = 0; k < ng; k++) {
                        vars[cn->getGlobalParameterName(k)] = "gl[" + std::to_string(k) + "]";
                        hg[k] = (double)(float)context.getParameter(cn->getGlobalParameterName(k));
                    }
                    // (of Lennard-Jones form with the omm force's cutoff and switch: into the engine's pair kernel -
                    // one such force, a single-precision engine)
                    bool fold = false;
                    std::vector<int> hcls;
                    std::vector<float2> htab;
                    int nc = 0;
                    {
                        const OmmNonbondedForce* of = nullptr;
                        for (int q = 0; q < system.getNumForces(); q++)
                            if (auto* o = asOmm(&system.getForce(q), &cu)) of = o;
                        const omm::Nonbonded& enb = *shared->links[0]->nb;
                        if (of && !nat.ljTab && !dc() && !enb.prm.dbl && !enb.prm.ljpme)
                            fold = pairLJTable(*cn, context, *of, *shared->links[0], hcls, htab, nc);
                    }
                    // (the engine's every pair path takes the table - its list, its overflow atoms, a group past its
                    // room: no kernel of this force's own)
                    if (fold) {
                        nat.ljTab = (float2*)upR(htab.data(), htab.size() * sizeof(float2));
                        nat.ljClsAtom = (int*)upR(hcls.data(), hcls.size() * 4);
                        nat.ljNc = nc;
                        if (!nat.ljSaid) {
                            nat.ljSaid = true;
                            fprintf(stderr,
                                "openmm-opt: the System's CustomNonbondedForce is a Lennard-Jones table of %d classes: in openmm-opt's own pair kernel\n",
                                nc);
                        }
                        if (cn->getUseLongRangeCorrection()) nat.pairVol += pairLongRange(*cn, context);
                        continue;
                    }
                    // (sparse: every interaction group has a set of under a twentieth of the atoms - an alchemical
                    // term's few against the rest)
                    bool sparse = cn->getNumInteractionGroups() > 0;
                    // (the union of each group's smaller set: every pair a group holds has one of these)
                    std::set<int> special;
                    for (int q = 0; q < cn->getNumInteractionGroups(); q++) {
                        std::set<int> s1, s2;
                        cn->getInteractionGroupParameters(q, s1, s2);
                        if (20 * std::min(s1.size(), s2.size()) >= (size_t)n) sparse = false;
                        for (int a : (s1.size() <= s2.size() ? s1 : s2)) special.insert(a);
                    }
                    // (direct: so few of them that each against every slot - by the nearest image, no list - is cheaper
                    // than walking the list) (their excluded partners, as a list of atoms each - slots once a graph -
                    // in the kernel's shared memory)
                    std::vector<int> spExStart, spEx;
                    if (sparse && special.size() <= 128) {
                        std::vector<std::vector<int>> exOf(n);
                        for (int k = 0; k < cn->getNumExclusions(); k++) {
                            int a, b;
                            cn->getExclusionParticles(k, a, b);
                            if (special.count(a)) exOf[a].push_back(b);
                            if (special.count(b)) exOf[b].push_back(a);
                        }
                        for (int a : special) {
                            spExStart.push_back((int)spEx.size());
                            spEx.insert(spEx.end(), exOf[a].begin(), exOf[a].end());
                        }
                        spExStart.push_back((int)spEx.size());
                    }
                    // (and its shared memory under the 48 KB a block takes statically: the special atoms' positions,
                    // forces, parameters, group bits and exclusions - a double context's at 8 bytes)
                    const size_t rb = dc() ? 8 : 4,
                                 spBytes = special.size() * (7 * rb + std::max(nper, 1) * rb + 16) +
                        (special.size() + 1 + spEx.size()) * 4 + 6 * rb;
                    const bool direct = sparse && !special.empty() && special.size() <= 128 && spEx.size() <= 4096 &&
                        spBytes <= 48 * 1024;   // (none special - a group with an empty set - takes the list kernel,
                                                // which finds nothing)
                    char num[768];
                    const double rc = cn->getCutoffDistance(), rs = cn->getSwitchingDistance();
                    snprintf(num, sizeof num,
                        "#define OMM_RC2 ((real) %.17g)\n#define OMM_RS ((real) %.17g)\n#define OMM_RC ((real) %.17g)\n#define OMM_SWITCH %d\n#define OMM_NPER %d\n#define OMM_GROUPS %d\n#define OMM_FT %s\n#define OMM_BOX %s\n#define OMM_PT %s\n#define OMM_NG %d\n#define OMM_ISW ((real) %.17g)\n#define OMM_SPARSE %d\n#define OMM_GOVONLY %d\n#define OMM_NSP %d\n#define OMM_NEX %d\n",
                        rc * rc, rs, rc, cn->getUseSwitchingFunction() ? 1 : 0, std::max(nper, 1),
                        cn->getNumInteractionGroups() ? 1 : 0, shared->links[0]->nb->prm.dbl ? "double" : "float",
                        dc() ? "double" : "float", dc() ? "double" : "float", std::max(ng, 1),
                        cn->getUseSwitchingFunction() ? 1 / (rc - rs) : 0.0, sparse ? 1 : 0, 0,
                        direct ? (int)special.size() : 1,
                        direct ? std::max((int)spEx.size(), 1)
                               : 1);   // (OMM_PT: the parameters' precision, the context's)   // (OMM_BOX: the box the
                                       // images are shifted by - the engine's double constants in a double context) //
                                       // (OMM_FT: the engine's slots' forces - double where its accuracy asks)
                    // (fused: the expression evaluated inside a copy of the engine's own pair kernel - its Coulomb and
                    // Lennard-Jones terms with this force's, one walk of the list for both, where the list kernel was a
                    // second walk: a float engine and context, the list's every entry - not a sparse or direct force's
                    // few)
                    std::string fdef = "#define OMM_FUSE 0\n";
                    {
                        const omm::Nonbonded& fe = *shared->links[0]->nb;
                        const omm::PairConsts& EP = *fe.hPC;
                        // (not OpenMM's PME: the fused kernel's Coulomb is Pg's polynomial - erf's is splitAt's)
                        if (!dc() && !fe.prm.dbl && !fe.prm.ljpme && !fe.prm.pme && !sparse && !direct) {
                            char fb[1024];
                            snprintf(fb, sizeof fb,
                                "#define OMM_FUSE 1\n#define OMM_ERC2 ((float) %.9g)\n#define OMM_EIRC2 ((float) %.9g)\n#define OMM_EIRC ((float) %.9g)\n#define OMM_KC ((float) %.9g)\n#define OMM_ESW %d\n#define OMM_ERSW ((float) %.9g)\n#define OMM_EISW ((float) %.9g)\n#define OMM_ELJ2 ((float) %.9g)\n",
                                // (OMM_ERC2: the engine's Coulomb real-space cutoff; OMM_ELJ2 its LJ's, the longer or
                                // the same)
                                EP.rc2, EP.inv_rc2, EP.inv_rc, EP.k_coul, EP.swOn, EP.rsw, EP.invSw, EP.rcLJ2);
                            fdef = fb;
                            fdef += "__constant__ float OMM_PG[8] = {";
                            for (int q = 0; q < 8; q++) {
                                char t[40];
                                snprintf(t, sizeof t, "(float) %.9g%s", EP.pg[q], q < 7 ? ", " : "};\n");
                                fdef += t;
                            }
                            fdef += "__constant__ float OMM_DPGS[8] = {";
                            for (int q = 0; q < 8; q++) {
                                char t[40];
                                snprintf(t, sizeof t, "(float) %.9g%s", EP.dpgs[q], q < 7 ? ", " : "};\n");
                                fdef += t;
                            }
                            static_assert(omm::NPG == 8, "the fused kernel's polynomials: eight terms");
                        }
                    }
                    // The kernel, as the engine's own pair kernel: the group's atoms and parameters in shared memory (a
                    // broadcast), a lane an entry of each 32 - the next entry's position and parameters loaded a pass
                    // ahead - and every one of the group's eight atoms computed, an excluded or out-of-range pair a
                    // zero by select (a warp's lanes hold different masks: a branch a pair ran whenever any lane took
                    // it).
                    const std::string src = std::string(num) + fdef + TB.defs +
                        "__device__ __forceinline__ real ommPairF(real r2, const OMM_PT* pi_, const OMM_PT* pj_, const real* gl, void** tabs, real& en_) {\n    const real r = SQRT(r2);\n" +
                        cu.getExpressionUtilities().createExpressions(ex, vars, TB.tfs, TB.names, "temp") +
                        OMM_CUSTOM_PAIR_SRC;
                    Native::PairForce P;
                    P.fn = kernelOf(src, "ommPair");
                    if (fdef[17] == '1') {
                        P.fnFused = kernelOf(src, "ommPairFused");
                        P.fnFusedE = kernelOf(src, "ommPairFusedE");
                    }
                    P.tabs = TB.tabs;
                    P.nper = std::max(nper, 1);
                    P.fold = fold;
                    std::vector<double> hp((size_t)n * std::max(nper, 1), 0.0);
                    std::vector<double> pv;
                    std::map<std::vector<double>, std::vector<double>> seenCV;
                    for (int a = 0; a < n; a++) {
                        cn->getParticleParameters(a, pv);
                        for (double& q_ : pv) q_ = (double)(float)q_;
                        for (int k = 0; k < nper0; k++) hp[(size_t)a * nper + k] = pv[k];
                        if (ncv) {
                            const std::vector<double> cvv = pairComputed(*cn, context, pv, seenCV);
                            for (int k = 0; k < ncv; k++) hp[(size_t)a * nper + nper0 + k] = cvv[k];
                        }
                    }
                    P.prm = (double*)upR(hp.data(), hp.size() * 8);
                    P.glob = (double*)upR(hg.data(), hg.size() * 8);
                    if (cn->getNumInteractionGroups()) {
                        std::vector<unsigned long long> bits(2 * (size_t)n, 0ull);
                        std::set<int> s1, s2;
                        for (int q = 0; q < cn->getNumInteractionGroups(); q++) {
                            cn->getInteractionGroupParameters(q, s1, s2);
                            for (int a : s1) bits[2 * a] |= 1ull << q;
                            for (int a : s2) bits[2 * a + 1] |= 1ull << q;
                        }
                        P.grp = (unsigned long long*)upR(bits.data(), bits.size() * 8);
                    }
                    if (direct) {
                        std::vector<int> rank(n, -1);
                        int r = 0;
                        for (int a : special) rank[a] = r++;
                        P.fnDirect = kernelOf(src, "ommPairDirect");
                        P.nsp = r;
                        P.spRank = (int*)upR(rank.data(), rank.size() * 4);
                        std::vector<int> z(r, 0);
                        P.spSlot = (int*)upR(z.data(), z.size() * 4);
                        if (spEx.empty()) spEx.push_back(-1);
                        P.nex = (int)spEx.size();
                        P.spExStart = (int*)upR(spExStart.data(), spExStart.size() * 4);
                        P.spExAtom = (int*)upR(spEx.data(), spEx.size() * 4);
                        std::vector<int> zx(spEx.size(), -1);
                        P.spExSlot = (int*)upR(zx.data(), zx.size() * 4);
                        std::vector<int> za(n, -1);
                        P.aslot = (int*)upR(za.data(), za.size() * 4);
                    }
                    if (cn->getUseLongRangeCorrection()) nat.pairVol += pairLongRange(*cn, context);
                    nat.pairF.push_back(P);
                    continue;
                }
                if (auto* cv = dynamic_cast<const CustomCVForce*>(&f)) {
                    // a CustomCVForce: each collective variable a force of the kinds above - its energy the variable's
                    // value (a first pass, forces off), then the expression's derivative by each variable (one thread;
                    // OpenMM evaluates it on the host), then the variable's forces again, scaled by it, into the loop's
                    Native::CVForce C;
                    C.n = cv->getNumCollectiveVariables();
                    for (int k = 0; k < C.n; k++) {
                        Native::ExtForce E;
                        if (!make(cv->getCollectiveVariable(k), E, true)) E = Native::ExtForce{};
                        nat.ext.push_back(E);
                        nat.ext.back().cv = (int)nat.cvs.size();
                        if (k == 0) C.first = (int)nat.ext.size() - 1;
                    }
                    Tables TB;
                    tables(
                        cv->getNumTabulatedFunctions(),
                        [&](int q) -> const TabulatedFunction& { return cv->getTabulatedFunction(q); },
                        [&](int q) { return cv->getTabulatedFunctionName(q); }, TB);
                    const Lepton::ParsedExpression en =
                        Lepton::Parser::parse(cv->getEnergyFunction(), TB.fns).optimize();
                    std::map<std::string, Lepton::ParsedExpression> ex;
                    std::map<std::string, std::string> vars;
                    std::string store, load;
                    ex["energy += "] = en;
                    for (int k = 0; k < C.n; k++) {
                        const std::string k_ = std::to_string(k), nm = cv->getCollectiveVariableName(k);
                        ex["real ommD" + k_ + " = "] = en.differentiate(nm).optimize();
                        vars[nm] = "ommV" + k_;
                        load += "    const real ommV" + k_ + " = (real) e[" + k_ + "];\n";
                        store += "    g[" + k_ + "] = ommD" + k_ + ";\n";
                    }
                    std::vector<double> hg(cv->getNumGlobalParameters());
                    for (int k = 0; k < cv->getNumGlobalParameters(); k++) {
                        vars[cv->getGlobalParameterName(k)] = "((real) globals[" + std::to_string(k) + "])";
                        hg[k] = (double)(float)context.getParameter(cv->getGlobalParameterName(k));
                    }
                    const std::string src = TB.defs +
                        "extern \"C\" __global__ void ommCVOuter(const double* __restrict__ e, const double* __restrict__ globals, double* __restrict__ g, void** tabs, double* eOut) {\n" +
                        load + "    mixed energy = 0;\n" +
                        cu.getExpressionUtilities().createExpressions(ex, vars, TB.tfs, TB.names, "temp") + store +
                        "    if (eOut) *eOut += (double) energy;\n}\n";
                    C.fn = kernelOf(src, "ommCVOuter");
                    C.tabs = TB.tabs;
                    C.glob = (double*)upR(hg.data(), hg.size() * 8);
                    C.e = (double*)upR(nullptr, C.n * 8);
                    C.g = (double*)upR(nullptr, C.n * 8);
                    nat.cvs.push_back(C);
                    continue;
                }
                Native::ExtForce E;
                if (make(f, E, false)) nat.ext.push_back(E);
            }
            nat.extN = (int)extAtoms.size();
            nat.extAtom = nullptr;
            nat.extF = nullptr;
            nat.extE = nullptr;
            if (nat.extN) {
                nat.extAtom = (int*)upR(extAtoms.data(), extAtoms.size() * 4);
                nat.extF = (double*)upR(nullptr, 6 * (size_t)nat.extN * 8);
            }
            if (nat.extN || !nat.cvs.empty()) nat.extE = (double*)upR(nullptr, 16);
            if (slot < nat.extBuf.size()) {
                for (size_t k = slot; k < nat.extBuf.size(); k++) cudaFree(nat.extBuf[k].first);
                nat.extBuf.resize(slot);
                changed = true;
            }
            if (oldExt.size() != nat.ext.size() || oldCvs.size() != nat.cvs.size() ||
                oldPair.size() != nat.pairF.size())
                changed = true;
            if (oldLj != nat.ljTab || oldLjNc != nat.ljNc || oldLjCls != nat.ljClsAtom) changed = true;
            for (size_t k = 0; k < nat.pairF.size() && !changed; k++)
                changed = oldPair[k].fn != nat.pairF[k].fn || oldPair[k].prm != nat.pairF[k].prm ||
                    oldPair[k].glob != nat.pairF[k].glob || oldPair[k].grp != nat.pairF[k].grp ||
                    oldPair[k].tabs != nat.pairF[k].tabs || oldPair[k].fnDirect != nat.pairF[k].fnDirect ||
                    oldPair[k].spRank != nat.pairF[k].spRank;
            for (size_t k = 0; k < nat.ext.size() && !changed; k++) changed = !Native::same(oldExt[k], nat.ext[k]);
            for (size_t k = 0; k < nat.cvs.size() && !changed; k++) changed = !Native::same(oldCvs[k], nat.cvs[k]);
        }
        // the exceptions the constraints leave, with the bonded terms (omm-md's way: no atomics, one kernel) - the
        // engine's own values, as its kernel would take them; with LJPME or without a mesh they stay the engine's
        // kernel's
        OmmLink& L = *shared->links[0]; omm::Nonbonded& nb = *L.nb; const int nx = L.excFree();
        nat.excTerms = nb.meshOn() && !nb.prm.ljpme && !nb.prm.dbl;
        if (nat.excTerms && nx > 0) {
            std::vector<int> ei(nx), ej(nx); std::vector<float4> ep(nx);
            CK(cudaMemcpy(ei.data(), nb.ei, nx * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ej.data(), nb.ej, nx * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ep.data(), nb.eprm, nx * sizeof(float4), cudaMemcpyDeviceToHost));
            // (under a barostat only where every one is inside a molecule: a move's energies are the engine's, and a
            // rigid molecule's own exceptions do not change with it)
            if (barostat) {
                const auto& mols = context.getMolecules();
                std::vector<int> mo(n);
                for (size_t m = 0; m < mols.size(); m++)
                    for (int a : mols[m]) mo[a] = (int)m;
                for (int e = 0; e < nx && nat.excTerms; e++) nat.excTerms = mo[ei[e]] == mo[ej[e]];
            }
            for (int e = 0; e < nx && nat.excTerms; e++) {
                hx.push_back({ei[e], ej[e], ep[e].x, ep[e].y, ep[e].z});
                if (!nb.prm.excPBC) pr.push_back(make_int2(ei[e], ej[e]));
            }
        }
        // the bonded terms: built again only where what the forces hold is not what was built (a custom force's update
        // reads the System's every force - the terms' arrays, and the graphs over them, kept)
        unsigned long long h = 1469598103934665603ull;
        auto mix = [&](const void* q, size_t bytes) {
            const unsigned char* c = (const unsigned char*)q;
            h ^= bytes;
            h *= 1099511628211ull;
            for (size_t k = 0; k < bytes; k++) {
                h ^= c[k];
                h *= 1099511628211ull;
            }
        };
        mix(hb.data(), hb.size() * sizeof(omm::BondTerm));
        mix(ha.data(), ha.size() * sizeof(omm::AngleTerm));
        mix(ht.data(), ht.size() * sizeof(omm::TorsionTerm));
        mix(hx.data(), hx.size() * sizeof(omm::ExceptionTerm));
        mix(hc.data(), hc.size() * sizeof(omm::CmapTerm));
        mix(hm.data(), hm.size() * sizeof(omm::CmapMap));
        mix(hcf.data(), hcf.size() * 4);
        mix(hr.data(), hr.size() * sizeof(omm::RBTerm));
        mix(pr.data(), pr.size() * sizeof(int2));
        { const int e_ = nat.excTerms; mix(&e_, 4); }
        if (!nat.termsBuilt || h != nat.termHash) {
            nat.releaseBuiltin(); changed = true;
            nat.dB = (omm::BondTerm*)up(hb.data(), hb.size() * sizeof(omm::BondTerm));
            nat.dA = (omm::AngleTerm*)up(ha.data(), ha.size() * sizeof(omm::AngleTerm));
            nat.dT = (omm::TorsionTerm*)up(ht.data(), ht.size() * sizeof(omm::TorsionTerm));
            nat.dCmap = (omm::CmapTerm*)up(hc.data(), hc.size() * sizeof(omm::CmapTerm));
            nat.dCmapMap = (omm::CmapMap*)up(hm.data(), hm.size() * sizeof(omm::CmapMap));
            nat.dCmapCoeff = (float*)up(hcf.data(), hcf.size() * 4);
            if (dc()) nat.dCmapCoeffD = (double*)up(hcfD.data(), hcfD.size() * 8);
            nat.nCmap = (int)hc.size();
            nat.dRB = (omm::RBTerm*)up(hr.data(), hr.size() * sizeof(omm::RBTerm)); nat.nRB = (int)hr.size();
            nat.pairs = (int2*)up(pr.data(), pr.size() * sizeof(int2)); nat.npairs = (int)pr.size();
            nat.ts.build(n, hb, ha, ht, hx);
            nat.termHash = h; nat.termsBuilt = true;
        }
        nat.dirty = false; nat.checked = false;
        return changed;
    }
    void nativeIn(cudaStream_t gs) {
        OmmNextIn N; shared->links[0]->nextIn(N, false);
        CK(cudaMemsetAsync(nat.P, 0, (3 + 4 * omm::PBINS) * 8, gs));
        if (dc())
            ommNativeIn<double4><<<(n + 255) / 256, 256, 0, gs>>>(n, internal,
                (const double4*)cu.getPosq().getDevicePointer(), nullptr,
                (const double4*)cu.getVelm().getDevicePointer(), nat.x, nat.v, N.out, nat.P + 3, N.blown, N.outD);
        else
            ommNativeIn<float4><<<(n + 255) / 256, 256, 0, gs>>>(n, internal,
                (const float4*)cu.getPosq().getDevicePointer(),
                (const float4*)cu.getPosqCorrection().getDevicePointer(),
                (const double4*)cu.getVelm().getDevicePointer(), nat.x, nat.v, N.out, nat.P + 3, N.blown, N.outD);
        nat.live = true;
    }
    void nativeSpan(cudaStream_t gs) {
        if (nat.npairs) ommNativeSpan<<<(nat.npairs + 255) / 256, 256, 0, gs>>>(nat.npairs, nat.pairs, nat.x, nat.span);
    }
    // (read after the stream is idle: the loop left for good where a term came that wide)
    void nativeSpanRead() {
        unsigned b; CK(cudaMemcpy(&b, nat.span, 4, cudaMemcpyDeviceToHost)); float w; memcpy(&w, &b, 4);
        if (w > NATIVE_SPAN && !nat.off) {
            nat.off = true; dropGraphs();
            fprintf(stderr,
                "openmm-opt: a bonded term without periodic boundary conditions is %.2f of the box wide: the step on OpenMM's arrays from here (openmm-opt's loop takes bonded terms by the nearest image)\n",
                w);
        }
    }
    void nativeOut(cudaStream_t gs) {
        if (!nat.live) return;
        if (dc())
            ommNativeOut<<<(n + 255) / 256, 256, 0, gs>>>(n, internal, nat.x, nat.v, nullptr, nullptr,
                (double4*)cu.getVelm().getDevicePointer(), (double4*)cu.getPosq().getDevicePointer());
        else
            ommNativeOut<<<(n + 255) / 256, 256, 0, gs>>>(n, internal, nat.x, nat.v,
                (float4*)cu.getPosq().getDevicePointer(), (float4*)cu.getPosqCorrection().getDevicePointer(),
                (double4*)cu.getVelm().getDevicePointer());
        nativeSpan(gs);
        nat.live = false;
    }
    // the loop's slot-order arrays for the engine's slots (the LJ table's classes, the pair forces' parameters) -
    // called before a capture begins, as baroSize, and again in nativeCapture (a no-op then)
    void nativeSize(omm::Nonbonded& nb) {
        if (nat.ljTab && nat.ljSlots != nb.maxSlots) {
            if (nat.ljScls) cudaFree(nat.ljScls);
            nat.ljScls = nullptr;
            nat.ljSlots = 0;
            CK(cudaMalloc(&nat.ljScls, (size_t)nb.maxSlots * 4));
            nat.ljSlots = nb.maxSlots;
        }
        nat.pairS.resize(nat.pairF.size());
        for (size_t q = 0; q < nat.pairF.size(); q++) {
            Native::PairSlots& Q = nat.pairS[q];
            const size_t bytes = (size_t)nb.maxSlots * nat.pairF[q].nper * (dc() ? 8 : 4);
            if (Q.bytes != bytes || Q.slots != nb.maxSlots || (bool)Q.sgrp != (bool)nat.pairF[q].grp ||
                (bool)Q.rankS != (bool)nat.pairF[q].fnDirect) {
                if (Q.sprm) cudaFree(Q.sprm);
                if (Q.sgrp) cudaFree(Q.sgrp);
                if (Q.rankS) cudaFree(Q.rankS);
                Q.sprm = nullptr;
                Q.sgrp = nullptr;
                Q.rankS = nullptr;
                Q.bytes = 0;
                Q.slots = 0;
                CK(cudaMalloc(&Q.sprm, bytes));
                if (nat.pairF[q].grp) CK(cudaMalloc(&Q.sgrp, 2 * (size_t)nb.maxSlots * 8));
                if (nat.pairF[q].fnDirect) CK(cudaMalloc(&Q.rankS, (size_t)nb.maxSlots * 4));
                Q.bytes = bytes;
                Q.slots = nb.maxSlots;
            }
        }
    }
    // len steps of omm-md's loop into the capture on gs (md.cu's graph)
    // (sortFirst false: the slots as the last graph left them - nat.chain)   // (dev: the barostat's moves on the
    // device, the graph's first step `phase` steps after the last)
    void nativeCapture(int len, cudaStream_t gs, bool dev, int phase, bool sortFirst) {
        OmmLink& L = *shared->links[0]; omm::Nonbonded& nb = *L.nb; OmmNextIn N; L.nextIn(N, false);
        float4* posq = N.out;
        const int cap = std::all_of(nat.pairF.begin(), nat.pairF.end(),
                            [](const Native::PairForce& P) { return P.fnDirect != nullptr; })
            ? std::min(N.cap, nb.ovCap)
            : 0;   // (a CustomNonbondedForce's list kernel takes the list alone: no overflow atoms - an atom past its
                   // half skin is a relist; a direct pass reads the slots, not the list)
        const bool rf = nb.relistFirst, eh = nb.exceptionsHere; const int nx = nb.nexcNow;
        // (the relist beside the mesh: ahead of it loses with the bonded terms on the exception stream; the exceptions
        // the constraints leave - the engine's kernel's only where they are not among the terms)
        nb.relistFirst = false; nb.nexcNow = L.excFree(); nb.exceptionsHere = !nat.excTerms;
        struct Restore {
            omm::Nonbonded& nb;
            bool rf, eh;
            int nx;
            ~Restore() {
                nb.relistFirst = rf;
                nb.exceptionsHere = eh;
                nb.nexcNow = nx;
                nb.extra = nullptr;
                nb.besidePairs = nullptr;
                nb.beforePairs = nullptr;
                nb.overflow = nullptr;
                nb.afterPairs = nullptr;
                nb.ownPairs = nullptr;
                nb.ljTab = nullptr;
                nb.ljCls = nullptr;
                nb.ljNc = 0;
            }
        } restore{nb, rf, eh, nx};
        nativeSize(nb);
        // (the engine's table for these graphs' evaluations - not a step taken directly's: OpenMM's own kernel takes
        // the force there)
        if (nat.ljTab) {
            nb.ljTab = nat.ljTab; nb.ljCls = nat.ljScls; nb.ljNc = nat.ljNc;
        }
        if (!nat.pairF.empty()) {
            void* pcp;
            CK(cudaGetSymbolAddress(&pcp, omm::PC));
            const void* pcBox = (const char*)pcp + offsetof(omm::PairConsts, L);
            if (dc()) {
                void* pd;
                CK(cudaGetSymbolAddress(&pd, omm::PCD));
                pcBox = (const char*)pd + offsetof(omm::PairConstsD, L);
                static_assert(offsetof(omm::PairConstsD, bx) == offsetof(omm::PairConstsD, L) + 6 * sizeof(double) &&
                        offsetof(omm::PairConstsD, cy) == offsetof(omm::PairConstsD, L) + 8 * sizeof(double),
                    "L, invL, bx, cx, cy");
            }
            const int* lcapP = (const int*)((const char*)pcp + offsetof(omm::PairConsts, lcap));
            static_assert(offsetof(omm::PairConsts, bx) == offsetof(omm::PairConsts, L) + 6 * sizeof(float) &&
                    offsetof(omm::PairConsts, cy) == offsetof(omm::PairConsts, L) + 8 * sizeof(float),
                "L, invL, bx, cx, cy");
            const omm::DirectArgs da = nb.directArgs();
            if (!nat.sPair) {
                int lo, hi;
                CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
                int pr = lo;
                CK(cudaStreamGetPriority(gs, &pr));
                CK(cudaStreamCreateWithPriority(&nat.sPair, cudaStreamNonBlocking, pr));
                CK(cudaEventCreateWithFlags(&nat.evP0, cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&nat.evP1, cudaEventDisableTiming));
            }   // (the list kernels' stream beside the pairs: besidePairs)
            // (a sparse group's few atoms - their slots found once a graph - each against every slot: the list not
            // walked)
            nat.directLaunch = [this, &nb, pcBox](size_t pi_, cudaStream_t s1, bool withEnergy) {
                const Native::PairForce& P = nat.pairF[pi_]; const Native::PairSlots& Q = nat.pairS[pi_];
                int ns = nb.maxSlots;
                const void* spos = dc() ? (const void*)nb.sposD : (const void*)nb.spos;
                const void* box = pcBox;
                const void* sprm = Q.sprm;
                const double* glob = P.glob;
                void** tabs = P.tabs;
                const unsigned long long* sgrp = Q.sgrp;
                void* force = nb.prm.dbl ? (void*)nb.fslotD : (void*)nb.fslot;
                double* en = withEnergy ? nb.energy : nullptr;
                const int *rankS = Q.rankS, *spSlot = P.spSlot, *spExStart = P.spExStart, *spExSlot = P.spExSlot;
                void* a2[] = {
                    &ns, &spos, &box, &sprm, &glob, &tabs, &sgrp, &force, &en, &rankS, &spSlot, &spExStart, &spExSlot};
                const CUresult r2 =
                    cuLaunchKernel(P.fnDirect, (ns + 127) / 128, 1, 1, 128, 1, 1, 0, (CUstream)s1, a2, nullptr);
                if (r2 != CUDA_SUCCESS) {
                    const char* nm = nullptr;
                    cuGetErrorName(r2, &nm);
                    throw OpenMMException(
                        std::string(
                            "openmm-opt: a CustomNonbondedForce's kernel (its sparse groups' direct pass) could not be launched: ") +
                        (nm ? nm : "?"));
                }
            };
            nat.listLaunch = [this, &nb, pcBox, lcapP, da](size_t pi_, cudaStream_t s1, bool withEnergy) {
                    const Native::PairForce& P = nat.pairF[pi_]; const Native::PairSlots& Q = nat.pairS[pi_];
                    int ng = nb.maxGroups, ns = nb.maxSlots;
                    const int *list = nb.list, *llen = nb.llen, *slotAtom = nb.slotAtom, *govf = nb.govf,
                              *exStart = da.exStart, *exList = da.exList, *lc = lcapP;
                    const unsigned char* lexcl = (const unsigned char*)nb.lexcl;
                    const void* spos = dc() ? (const void*)nb.sposD : (const void*)nb.spos;
                    const void* box = pcBox;
                    const void* sprm = Q.sprm;
                    const double* glob = P.glob;
                    void** tabs = P.tabs;
                    const unsigned long long* sgrp = Q.sgrp;   // (the slots' positions at the context's precision)
                    void* force = nb.prm.dbl ? (void*)nb.fslotD : (void*)nb.fslot;
                    double* en = withEnergy ? nb.energy : nullptr;
                    void* args[] = {&ng, &ns, &list, &lexcl, &llen, &lc, &spos, &slotAtom, &box, &sprm, &glob, &tabs,
                        &sgrp, &force, &en, &govf, &exStart, &exList};
                    if (cuLaunchKernel(P.fn, (ng * 32 + 127) / 128, 1, 1, 128, 1, 1, 0, (CUstream)s1, args, nullptr) !=
                        CUDA_SUCCESS)
                        throw OpenMMException("openmm-opt: a CustomNonbondedForce's kernel could not be launched");
            };
            // (one force's expression inside the engine's own pair kernel: a float engine on its plain list path, no
            // table)
            nat.fuseAt = -1; nat.fusedRan = false;
            if (!nb.prm.dbl && !nb.prm.ljpme && !nb.prm.pme && !nb.prm.allPairs && !nb.prm.internalBox && !nb.sorted &&
                !nat.ljTab)
                for (size_t q = 0; q < nat.pairF.size(); q++) if (nat.pairF[q].fnFused) { nat.fuseAt = (int)q; break; }
            if (nat.fuseAt >= 0 && !nat.fuseSaid) {
                nat.fuseSaid = true;
                fprintf(stderr,
                    "openmm-opt: the System's CustomNonbondedForce's expression is evaluated in openmm-opt's own pair kernel, beside its Coulomb and Lennard-Jones\n");
            }
            if (nat.fuseAt >= 0) nb.ownPairs = [this, &nb, pcBox, lcapP, da](cudaStream_t s1, bool withEnergy) {
                const Native::PairForce& P = nat.pairF[nat.fuseAt]; const Native::PairSlots& Q = nat.pairS[nat.fuseAt];
                int ng = nb.maxGroups, ns = nb.maxSlots;
                const int *list = nb.list, *llen = nb.llen, *slotAtom = nb.slotAtom, *govf = nb.govf,
                          *exStart = da.exStart, *exList = da.exList, *lc = lcapP;
                const unsigned char* lexcl = (const unsigned char*)nb.lexcl;
                const void* spos = nb.spos;
                const void* slj = nb.slj;
                const void* box = pcBox;
                const void* sprm = Q.sprm;
                const double* glob = P.glob;
                void** tabs = P.tabs;
                const unsigned long long* sgrp = Q.sgrp;
                void* force = nb.fslot; double* en = withEnergy ? nb.energy : nullptr;
                void* args[] = {&ng, &ns, &list, &lexcl, &llen, &lc, &spos, &slj, &slotAtom, &box, &sprm, &glob, &tabs,
                    &sgrp, &force, &en, &govf, &exStart, &exList};
                if (cuLaunchKernel(withEnergy ? P.fnFusedE : P.fnFused, (ng * 32 + 127) / 128, 1, 1, 128, 1, 1, 0,
                        (CUstream)s1, args, nullptr) != CUDA_SUCCESS)
                    throw OpenMMException(
                        "openmm-opt: a CustomNonbondedForce's kernel (in the engine's pairs) could not be launched");
                nat.fusedRan = true; return true;
            };
            nb.afterPairs = [this](cudaStream_t s1, bool withEnergy) {
                const bool beside = nat.listBeside;
                nat.listBeside = false;
                const bool fused = nat.fusedRan;
                nat.fusedRan = false;
                // (the list kernels ran beside the pairs: joined here)
                if (beside) CK(cudaStreamWaitEvent(s1, nat.evP1, 0));
                for (size_t pi_ = 0; pi_ < nat.pairF.size(); pi_++) {
                    const Native::PairForce& P = nat.pairF[pi_];
                    // (the step's own: on the exceptions' stream - beside the engine's pairs, not after them)
                    if (P.fnDirect) {
                        if (!nat.directOnExc) nat.directLaunch(pi_, s1, withEnergy);
                        continue;
                    }
                    if ((int)pi_ == nat.fuseAt) {
                        if (!fused)
                            throw OpenMMException(
                                "openmm-opt: the engine's pairs did not take the CustomNonbondedForce they were to (an evaluation off the plain pair path)");
                        continue;
                    }
                    // (forked beside the engine's pair kernel where the evaluation calls besidePairs: the step's own)
                    if (!beside) nat.listLaunch(pi_, s1, withEnergy);
                }
            };
        }
        const omm::TermSet& T = nat.ts;
        // (the custom kernels' positions, the context's precision)
        const void* cpos = dc() ? (const void*)N.outD : (const void*)posq;
        void* icp;
        CK(cudaGetSymbolAddress(&icp, omm::IC));
        const double* icL =
            (const double*)((const char*)icp + offsetof(omm::IntegratorConsts, L));   // (the step kernel's box)
        const double* icOff = (const double*)((const char*)icp + offsetof(omm::IntegratorConsts, off));
        // (bonded.cuh: where the plain grid is many times what the device holds)
        const int plain = (T.nTerms + 255) / 256; const bool persistent = plain > 16 * nat.nSM;
        const double w = std::min({nb.width(0), nb.width(1), nb.width(2)});
        if (sortFirst) {
        nb.rebuild(posq, gs);
        // (the re-sort lays the slots out - a relist rebuilds lists, not slots: the pair forces' parameters, and the
        // engine's table's classes, into slot order here, once a graph)
        if (nat.ljTab)
            ommSlotClass<<<(nb.maxSlots + 255) / 256, 256, 0, gs>>>(
                nb.maxSlots, nb.slotAtom, nat.ljClsAtom, nat.ljScls);
        for (size_t q = 0; q < nat.pairF.size(); q++) {
            const Native::PairForce& P = nat.pairF[q]; const Native::PairSlots& Q = nat.pairS[q];
            if (dc())
                ommSlotParams<double><<<(nb.maxSlots + 255) / 256, 256, 0, gs>>>(
                    nb.maxSlots, nb.slotAtom, P.nper, P.prm, (double*)Q.sprm, P.grp, Q.sgrp);
            else
                ommSlotParams<float><<<(nb.maxSlots + 255) / 256, 256, 0, gs>>>(
                    nb.maxSlots, nb.slotAtom, P.nper, P.prm, (float*)Q.sprm, P.grp, Q.sgrp);
            if (P.fnDirect) {
                ommSpSlots<<<(nb.maxSlots + 255) / 256, 256, 0, gs>>>(
                    nb.maxSlots, nb.slotAtom, P.spRank, P.spSlot, Q.rankS, P.aslot);
                ommSpExcl<<<(P.nex + 255) / 256, 256, 0, gs>>>(P.nex, P.spExAtom, P.aslot, P.spExSlot);
            }
        }
        }
        // (each unit lane's slot, from the slots as they are now: every graph's start, after its re-sort if any; the
        // sorted layout moves them every step - slotOf there)
        if (nat.nU && !nb.sorted) {
            ommLaneSlots<<<(4 * nat.nU + 255) / 256, 256, 0, gs>>>(4 * nat.nU, nat.dU, nb.inv, nat.laneSlot);
        }
        for (int s = 0; s < len; s++) {
            int* seen = nat.flags + (s + 1) % 2 * NFL;   // set by the step before
            int* mine = nat.flags + s % 2 * NFL;         // this step's integration sets it; cleared by its gather first
            // (this step moves the box: OmmBarostat.cuh)
            const bool mv = dev && (phase + s) % baroFreq == baroFreq - 1;
            // (the step after a move: the list, the old box's, rebuilt if the move was accepted)
            if (dev && (s > 0 || !sortFirst) && (phase + s + baroFreq - 1) % baroFreq == baroFreq - 1)
                ommOrFlag<<<1, 1, 0, gs>>>(seen, &baroS->accept);
            nb.gatherAndClear(posq, nat.f, n, gs,
                omm::StepStart{mine, stepCount, nat.P, nullptr, nat.P + 3, nat.bwork, std::max(1, cmFreq)});
            if (dc()) CK(cudaMemsetAsync(nat.fD, 0, n * sizeof(double4), gs));   // (a double context's force sums)
            if (s > 0 || !sortFirst)
                nb.beforePairs = [&nb, posq, seen, mv](cudaStream_t s1) {
                    nb.relist(posq, s1, mv ? nullptr : seen, nullptr);
                };   // (before a move the list is rebuilt whatever the drift: its trial reuses it)
            else nb.beforePairs = [&nb, posq](cudaStream_t s1) { nb.relistIfNotTaken(posq, s1); };
              // (a layout that did not fit is not taken: the old one's lists from where the atoms are)
            nb.extra = [&](cudaStream_t s2) {
                if (nat.directOnExc)
                    for (size_t q = 0; q < nat.pairF.size(); q++)
                        if (nat.pairF[q].fnDirect)
                            nat.directLaunch(
                                q, s2, mv);   // (no list: from the gathered slots, beside the engine's pairs)
                if (mv && nat.extE) CK(cudaMemsetAsync(nat.extE, 0, 16, s2));
                // (a CustomCVForce: on a step that moves the box its energy alone here - its forces after the choice,
                // where the atoms then are: baroHook)
                for (const Native::CVForce& C : nat.cvs)
                    cvLaunch(C, s2, cpos, true, icL, icOff, !mv, mv ? nat.extE : nullptr);
                for (const Native::ExtForce& E : nat.ext) {
                    if (E.cv < 0 && E.rmsd) {
                        rmsdValue(E, s2, cpos, nullptr);
                        rmsdForces(E, s2, cpos, nullptr);
                        continue;
                    }
                    if (E.cv >= 0 || !E.fn) continue;
                    // (a CustomCentroidBondForce: the centres, the bonds over them, the groups' forces to their atoms)
                    if (E.nE) {
                        groupCentres(E, s2, nullptr);
                        extLaunch(E, s2, E.gPos, icL, icOff, E.gF, nullptr, nullptr);
                        groupSpread(E, s2);
                        continue;
                    }
                    const bool keep = mv && E.arity == 1;
                    extLaunch(E, s2, cpos, icL, icOff, natF(), keep ? nat.extF + 3 * E.base : nullptr,
                        keep ? nat.extE : nullptr);
                }
                if (nat.nCmap && dc())
                    ommCmapD<<<(nat.nCmap + 127) / 128, 128, 0, s2>>>(
                        nat.nCmap, nat.dCmap, nat.dCmapMap, nat.dCmapCoeffD, nat.x, nat.fD);
                else if (nat.nCmap)
                    omm::cmapForces<<<(nat.nCmap + 127) / 128, 128, 0, s2>>>(
                        nat.nCmap, nat.dCmap, nat.dCmapMap, nat.dCmapCoeff, posq, nat.f);
                if (nat.nRB) omm::rbForces<<<(nat.nRB + 127) / 128, 128, 0, s2>>>(nat.nRB, nat.dRB, posq, nat.f);
                if (!T.nTerms) return;
                omm::termForces<false><<<persistent ? nat.nSM : plain, 256, 0, s2>>>(
                    T.TB, nat.dB, nat.dA, nat.dT, T.x, T.tl, posq, T.slot, nullptr, persistent ? nat.bwork : nullptr);
                omm::sumSlotsChunk<<<((T.nSlots + omm::SCH - 1) / omm::SCH * 32 + 127) / 128, 128, 0, s2>>>(
                    T.nSlots, T.slot, nat.f);
            };
            // (a graph that starts with a re-sort: nothing overflows)
            nb.overflow = (s > 0 || !sortFirst) && cap > 0 && !mv ? seen : nullptr;
            // (the list kernels beside the engine's pair kernel: DHFR's is a partial wave)
            nb.besidePairs = [&](cudaStream_t s1, bool withEnergy) {
                bool any = false;
                for (size_t q = 0; q < nat.pairF.size(); q++) {
                    if (nat.pairF[q].fnDirect || (int)q == nat.fuseAt) continue;
                    if (!any) {
                        any = true;
                        CK(cudaEventRecord(nat.evP0, s1));
                        CK(cudaStreamWaitEvent(nat.sPair, nat.evP0, 0));
                    }
                    nat.listLaunch(q, nat.sPair, withEnergy);
                }
                if (any) { CK(cudaEventRecord(nat.evP1, nat.sPair)); nat.listBeside = true; }
            };
            nat.directOnExc = true; nb.forces(mv, gs, true);   // (a move's: with the energy)
            nat.directOnExc = false;
            nb.besidePairs = nullptr;
            nb.extra = nullptr;
            nb.beforePairs = nullptr;
            nb.overflow = nullptr;
            // (the trial and the choice on the engine; an accepted move's scaling on the loop's positions, and the step
            // kernel's box)
            if (mv) {
                baroHook(gs, true);
                ommBaroApply<double3>
                    <<<(n + 255) / 256, 256, 0, gs>>>(n, nat.x, nat.ident, baroMol, baroCentre, baroInv, baroS);
                void* ic;
                CK(cudaGetSymbolAddress(&ic, omm::IC));
                ommBaroIC<<<1, 1, 0, gs>>>(baroS, (omm::IntegratorConsts*)ic);
            }
            omm::StepArgs sa{nat.nU, nat.dU, nat.dShape, nat.x, nat.v, nat.f, nb.fslot, nb.inv, posq, nb.ref, 0.f, mine,
                nat.P, nat.P + 3, nat.invM, stepCount, nb.sortRef, nb.driftBits, cap};
            sa.blown = nb.blown; sa.far2 = (float)(0.25 * w * w); sa.laneSlot = nb.sorted ? nullptr : nat.laneSlot;
            // (the engine in double - an accuracy float cannot reach: its forces and the positions it takes)
            const bool dblE = nb.prm.dbl; if (dblE) { sa.fslotD = nb.fslotD; sa.posqD = N.outD; }
            if (dc()) { sa.fD = nat.fD;
                if (nat.nSites)
                    ommSiteForces<double4><<<(nat.nSites + 127) / 128, 128, 0, gs>>>(
                        nat.nSites, nat.dSites, nat.x, nat.fD, nb.fslot, nb.inv, sa.fslotD);
                if (nat.nLocal)
                    ommLocalForces<double4><<<(nat.nLocal + 127) / 128, 128, 0, gs>>>(
                        nat.nLocal, nat.dLocal, nat.x, nat.fD, nb.fslot, nb.inv, sa.fslotD);
                if (nat.nSym)
                    ommSymForces<double4><<<(nat.nSym + 127) / 128, 128, 0, gs>>>(
                        nat.nSym, nat.dSym, nat.fD, nb.fslot, nb.inv, sa.fslotD);
            } else {
                if (nat.nSites)
                    ommSiteForces<float4><<<(nat.nSites + 127) / 128, 128, 0, gs>>>(
                        nat.nSites, nat.dSites, nat.x, nat.f, nb.fslot, nb.inv, sa.fslotD);
                if (nat.nLocal)
                    ommLocalForces<float4><<<(nat.nLocal + 127) / 128, 128, 0, gs>>>(
                        nat.nLocal, nat.dLocal, nat.x, nat.f, nb.fslot, nb.inv, sa.fslotD);
                if (nat.nSym)
                    ommSymForces<float4><<<(nat.nSym + 127) / 128, 128, 0, gs>>>(
                        nat.nSym, nat.dSym, nat.f, nb.fslot, nb.inv, sa.fslotD);
            }
            // (Nose-Hoover: the kick, the chain from its kinetic energy, the rest of the step - phases 1 and 2. The
            // constraint components past a water or a star: their kernels beside the units', on the loop's arrays)
            static_assert(OMM_PBINS == omm::PBINS, "the kinetic energy's bins");
            sa.nhScale = nhState ? nhState + 16 : nullptr; sa.keBins = keBins;
            for (int ph = nh ? 1 : 0; ph <= (nh ? 2 : 0); ph++) {
                if (nat.nU) {
                    const int ub = (nat.lanes * nat.nU + 31) / 32;   // (lanes a unit: omm::stepLanes, at setup)
                    if (nat.lanes == 4) {
                        if (dblE) {
                            if (ph == 0) omm::stepUnitsD<4><<<ub, 32, 0, gs>>>(sa);
                            else if (ph == 1) omm::stepUnitsKickD<4><<<ub, 32, 0, gs>>>(sa);
                            else omm::stepUnitsRestD<4><<<ub, 32, 0, gs>>>(sa);
                        } else if (ph == 0) omm::stepUnits<4><<<ub, 32, 0, gs>>>(sa);
                        else if (ph == 1) omm::stepUnitsKick<4><<<ub, 32, 0, gs>>>(sa);
                        else omm::stepUnitsRest<4><<<ub, 32, 0, gs>>>(sa);
                    } else {
                        if (dblE) {
                            if (ph == 0) omm::stepUnitsD<1><<<ub, 32, 0, gs>>>(sa);
                            else if (ph == 1) omm::stepUnitsKickD<1><<<ub, 32, 0, gs>>>(sa);
                            else omm::stepUnitsRestD<1><<<ub, 32, 0, gs>>>(sa);
                        } else if (ph == 0) omm::stepUnits<1><<<ub, 32, 0, gs>>>(sa);
                        else if (ph == 1) omm::stepUnitsKick<1><<<ub, 32, 0, gs>>>(sa);
                        else omm::stepUnitsRest<1><<<ub, 32, 0, gs>>>(sa);
                    }
                }
                // (the kernel the context's precision set up - its shared memory's size is that instantiation's
                // attribute; the loop's arrays either way)
                if (big.ncomp && dc())
                    ommBigStep<double4><<<big.ncomp, OMM_BIGT, bigShared, gs>>>(big, nullptr, nullptr, nullptr, nullptr,
                        nullptr, 0, stepCount, -1, nullptr, nullptr, 0, nullptr, ph, sa.nhScale, keBins, sa);
                else if (big.ncomp)
                    ommBigStep<float4><<<big.ncomp, OMM_BIGT, bigShared, gs>>>(big, nullptr, nullptr, nullptr, nullptr,
                        nullptr, 0, stepCount, -1, nullptr, nullptr, 0, nullptr, ph, sa.nhScale, keBins, sa);
                if (grid.NC) {
                    const int cb = (grid.NC + 255) / 256, ab = (grid.NA + 255) / 256;
                    auto solve = [&](int q) {
                        ommGridStart<<<cb, 256, 0, gs>>>(grid, q);
                        for (int k = 0; k <= grid.P[q]; k++) {
                            ommGridRes<<<cb, 256, 0, gs>>>(grid, q, k);
                            if (k < grid.P[q]) ommGridPass<<<cb, 256, 0, gs>>>(grid, q, k);
                        }
                        ommGridTail<<<1, 1024, 0, gs>>>(grid, q);
                    };
                    if (ph != 2) {
                        ommGridIn<float4><<<ab, 256, 0, gs>>>(
                            grid, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, 0, sa);
                        solve(0);
                        if (ph == 1) ommGridKE<<<ab, 256, 0, gs>>>(grid, keBins);
                    }
                    if (ph != 1) {
                        ommGridMid<<<ab, 256, 0, gs>>>(grid, stepCount, -1, ph == 2 ? sa.nhScale : nullptr);
                        solve(1);
                        ommGridOut<float4><<<ab, 256, 0, gs>>>(grid, nullptr, nullptr, nullptr, nullptr, nullptr, sa);
                    }
                }
                if (ph == 1) switch (nhK.len) {
#define OMM_CHAIN(L) case L: ommChain<L><<<1, OMM_PBINS, 0, gs>>>(nhK, keBins, nhState, nhState + 16); break;
                        OMM_CHAIN(1)
                        OMM_CHAIN(2) OMM_CHAIN(3) OMM_CHAIN(4) OMM_CHAIN(5) OMM_CHAIN(6) OMM_CHAIN(7) OMM_CHAIN(8)
#undef OMM_CHAIN
                }
            }
            if (nat.nSites) ommSitePlace<<<(nat.nSites + 127) / 128, 128, 0, gs>>>(nat.nSites, nat.dSites, sa);
            if (nat.nLocal) ommLocalPlace<<<(nat.nLocal + 127) / 128, 128, 0, gs>>>(nat.nLocal, nat.dLocal, sa);
            if (nat.nSym) ommSymPlace<<<(nat.nSym + 127) / 128, 128, 0, gs>>>(nat.nSym, nat.dSym, sa);
        }
        ommAdvanceCtx<<<1, 1, 0, gs>>>(ctxStep, len);   // (the noise's counter moved with each step's gather)
        CK(cudaGetLastError());
    }
    void setBoxConstants(const Vec3* b, cudaStream_t st) {   // (the step kernel's box: wrapd)
        double L[6] = {b[0][0], b[1][1], b[2][2], 1 / b[0][0], 1 / b[1][1], 1 / b[2][2]};
        CK(cudaMemcpyToSymbolAsync(
            omm::IC, L, sizeof L, offsetof(omm::IntegratorConsts, L), cudaMemcpyHostToDevice, st));
        for (int k = 0; k < 3; k++) icBox[k] = b[k];
        const double off[3] = {b[1][0], b[2][0], b[2][1]};   // (a triclinic box's off-diagonal: wrapv)
        CK(cudaMemcpyToSymbolAsync(
            omm::IC, off, sizeof off, offsetof(omm::IntegratorConsts, off), cudaMemcpyHostToDevice, st));
        static_assert(offsetof(omm::IntegratorConsts, invL) == offsetof(omm::IntegratorConsts, L) + 3 * sizeof(double),
            "L then invL");
    }
};

#include "OmmIntegratorRun.cuh"

#include "OmmIntegratorApi.cuh"

}  // namespace OmmPlugin
