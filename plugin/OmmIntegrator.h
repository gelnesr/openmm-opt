// A LangevinMiddle integrator for OpenMM: OpenMM's LangevinMiddleIntegrator scheme with the update fused with
// constraints (SETTLE, SHAKE for X-H stars), run as CUDA graphs when every force can be captured. MonteCarloBarostat
// moves run on the device (OmmBarostat.cuh) or through OpenMM's barostat between graphs.
#pragma once
#include "openmm/Integrator.h"
#include "openmm/Kernel.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/OpenMMException.h"
#include <iostream>
#include <memory>
#include <string>

namespace OmmPlugin {
// Thrown for contexts the native kernel does not support; initialize() then falls back to OpenMM's kernel.
struct OmmNotNative : OpenMM::OpenMMException { using OpenMM::OpenMMException::OpenMMException; };

class OmmLangevinMiddleIntegrator : public OpenMM::Integrator {
public:
    OmmLangevinMiddleIntegrator(
        double temperature, double friction, double stepSize, int graphSteps = 50, bool tuneList = true);
    double getTemperature() const { return temperature; }
    double getFriction() const { return friction; }
    void setTemperature(double t) { temperature = t; }   // takes effect at the next step
    void setFriction(double g) { friction = g; }
    int getRandomNumberSeed() const { return seed; }
    void setRandomNumberSeed(int s) { seed = s; }
    int getGraphSteps() const { return graphSteps; }
    void step(int steps) override;
    // Fills out with the device barostat's counts, largest change and last move; false if no moves run on the device.
    bool barostatState(double* out);
    double getVelocityTimeOffset() const override { return getStepSize() / 2; }
    double temperature, friction; int seed = 0, graphSteps = 50;
    // Choose the neighbour-list settings by timing the first graphs (when the user did not set them).
    bool tuneList = true;
    // Run the native loop inside the graphs (its own double state, bonded terms and step kernel). Needs one plugin
    // nonbonded force, standard bonded forces, a CMMotionRemover of frequency 1 or none, only water and X-H constraints,
    // no barostat or a device barostat, and mixed precision. false: step on OpenMM's arrays.
    bool nativeLoop = true;
    bool nativeState(std::string& why);
    bool listTuned();    // false while the list settings are still being timed
    // Re-time the list settings in the next graphs (e.g. after equilibration).
    void retuneList();
    // Run MonteCarloBarostat moves on the device where possible; false: OpenMM's barostat on direct steps.
    bool deviceBarostat = true;
    // Kernel for constraint clusters larger than a water or star: 0 one block each when it fits in shared memory,
    // otherwise grid-wide kernels; 1 always blocks; 2 always grid-wide.
    int constraintKernel = 0;
    // nhChain > 0 replaces the Langevin thermostat with OpenMM's NoseHooverIntegrator scheme: the same middle step, with
    // the chain's velocity scaling in place of friction and noise. temperature is the bath's; friction is unused.
    int nhChain = 0, nhMTS = 3, nhYS = 7; double nhFrequency = 1.0;
    // Report kinetic energy as OpenMM's VerletIntegrator does (half-step velocities advanced half a step by the forces);
    // false: as LangevinMiddleIntegrator does. Set by openmm_opt.VerletIntegrator for better NVE energy conservation.
    bool verletKinetic = false;
    // Random-noise counter; reset only by loading a checkpoint or binding a new context.
    mutable long long noiseUsed = 0;
    // What changed in the context since the last step(); systemChanged: a force called updateParametersInContext.
    mutable bool positionsChanged = false, parametersChanged = false, systemChanged = false;
    void stateChanged(OpenMM::State::DataType changed) override {
        if (changed == OpenMM::State::Positions) positionsChanged = true;
        if (changed == OpenMM::State::Parameters || changed == OpenMM::State::ParameterDerivatives)
            parametersChanged = true;
        if (changed == OpenMM::State::Energy) systemChanged = true;
    }
protected:
    void initialize(OpenMM::ContextImpl& context) override;
    void cleanup() override;
    std::vector<std::string> getKernelNames() override;
    double computeKineticEnergy() override;
    bool kineticEnergyRequiresForce() const override { return verletKinetic; }
    // Saves the noise counter, then any Nose-Hoover chain state.
    void createCheckpoint(std::ostream& s) const override;
    void loadCheckpoint(std::istream& s) override;
private:
    OpenMM::Kernel kernel;
    std::unique_ptr<OpenMM::LangevinMiddleIntegrator> openmmInteg;   // set when OpenMM's kernel steps this context
};

}  // namespace OmmPlugin
