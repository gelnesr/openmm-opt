// OmmNonbondedForce: a NonbondedForce computed on CUDA with prolate-spheroidal electrostatics and the engine's pair
// list. Constructed from a NonbondedForce (Python: omm_openmm.NonbondedForce(force)).
#pragma once
#include "openmm/Force.h"
#include "openmm/NonbondedForce.h"
#include <vector>

namespace OmmPlugin {

class OmmNonbondedForce : public OpenMM::Force {
public:
    OmmNonbondedForce() {}
    explicit OmmNonbondedForce(const OpenMM::NonbondedForce& src);
    OpenMM::NonbondedForce toNonbondedForce() const;     // the same parameters as a NonbondedForce, for serialization
    bool usesPeriodicBoundaryConditions() const override {
        return method != OpenMM::NonbondedForce::NoCutoff && method != OpenMM::NonbondedForce::CutoffNonPeriodic;
    }
    bool ewaldLike() const {
        return method == OpenMM::NonbondedForce::PME || method == OpenMM::NonbondedForce::Ewald ||
            method == OpenMM::NonbondedForce::LJPME;
    }
    // Pair-list skins in nm (heavy atoms, hydrogens) and the overflow cap (atoms past half their skin computed directly
    // before a rebuild). Negative: chosen automatically.
    double skin = -1, skinH = -1; int overflowCap = -1;
    // Mesh window points, split shape, window shape. Negative: chosen automatically.
    int meshP = -1; double splitC = -1, windowC1 = -1;
    // The parameters as NonbondedForce holds them.
    double cutoff = 1.0, ewaldTolerance = 5e-4;
    bool dispersionCorrection = true;
    int method = OpenMM::NonbondedForce::PME;
    bool useSwitching = false; double switchingDistance = -1;   // OpenMM's LJ switching function
    // Reciprocal-space force group (negative: the force's own) and setIncludeDirectSpace. The prolate split divides the
    // energy between groups differently from OpenMM's erfc split; the sum is the same.
    int reciprocalGroup = -1; bool includeDirectSpace = true;
    // OpenMM's reaction-field dielectric and setExceptionsUsePeriodicBoundaryConditions.
    double rfDielectric = 78.3; bool exceptionsPBC = false;
    // setLJPMEParameters (0: chosen). Only alpha is used; the mesh is the engine's own.
    double ljAlpha = 0; int ljGrid[3] = {0, 0, 0};
    // setPMEParameters (0: chosen). Only the accuracy they imply is used.
    double pmeAlpha = 0; int pmeGrid[3] = {0, 0, 0};
    // OpenMM's global parameters and parameter offsets (parameter = base + global value * scale).
    struct Offset { int param, index; double q, sig, eps; };
    std::vector<std::string> globalNames; std::vector<double> globalDefaults;
    std::vector<Offset> particleOffsets, exceptionOffsets;
    // Like NonbondedForce::updateParametersInContext.
    void updateParametersInContext(OpenMM::Context& context);
    // The same, from a changed copy of the source NonbondedForce (Python: omm_openmm.updateParametersInContext).
    static void updateFromNonbondedForce(
        const OpenMM::NonbondedForce& changed, OpenMM::Context& context, int source = 0);
    // omm_openmm's id for the source NonbondedForce (not its address, which may be reused); 0 means none.
    int source = 0;
private:
    void updateContextsForce(OpenMM::Context& context) const;   // copies this force's values into the context's copy
public:
    std::vector<double> q, sig, eps;
    std::vector<int> ei, ej; std::vector<double> eqq, esig, eeps;
protected:
    OpenMM::ForceImpl* createImpl() const override;
};

}  // namespace OmmPlugin
