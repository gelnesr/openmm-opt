// A LangevinMiddle integrator for OpenMM. It uses the same scheme as OpenMM's LangevinMiddleIntegrator (thermostat in
// the middle, half-step velocities), fuses the update with constraints (SETTLE for waters, SHAKE for X-H stars) into
// one kernel per cluster, and replays runs of steps, force evaluation included, as one CUDA graph when every force can
// be captured. A MonteCarloBarostat's moves run on the device inside the graphs (OmmBarostat.cuh) or, failing that, as
// OpenMM's own barostat on steps taken between graphs. For supported systems the graphs run the native loop
// (nativeLoop), which keeps its own state and reads/writes OpenMM's arrays only at the start and end of each call.
#pragma once
#include "openmm/Integrator.h"
#include "openmm/Kernel.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/OpenMMException.h"
#include <iostream>
#include <memory>
#include <string>

namespace OmmPlugin {
// Thrown for contexts the native step kernel does not support (single precision, several GPUs, a non-CUDA platform).
// initialize() then falls back to OpenMM's LangevinMiddleIntegrator kernel and prints the reason once.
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
    // Run the native loop inside the graphs: its own state (double positions and velocities in system order), its own
    // bonded terms and step kernel, syncing OpenMM's arrays only at the start and end of a call. Used when the system has
    // one plugin nonbonded force, standard bonded forces (HarmonicBond/Angle, PeriodicTorsion, RBTorsion, CMAPTorsion),
    // a CMMotionRemover of frequency 1 or none, only water and X-H constraints, no barostat or a device barostat, and
    // mixed precision. false: step on OpenMM's arrays.
    bool nativeLoop = true;
    bool nativeState(std::string& why);
    bool listTuned();    // false while the list settings are still being timed
    // Re-time the list settings in the next graphs (e.g. after equilibration).
    void retuneList();
    // Run MonteCarloBarostat moves on the device inside the graphs where possible; false: use OpenMM's barostat on
    // directly taken steps.
    bool deviceBarostat = true;
    // Kernel for constraint clusters larger than a water or star: 0 one block each when it fits in shared memory,
    // otherwise grid-wide kernels; 1 always blocks; 2 always grid-wide.
    int constraintKernel = 0;
    // nhChain > 0 replaces the Langevin thermostat with OpenMM's NoseHooverIntegrator scheme: the same middle step, with
    // the chain's velocity scaling in place of friction and noise. temperature is the bath's; friction is unused.
    int nhChain = 0, nhMTS = 3, nhYS = 7; double nhFrequency = 1.0;
    // Report kinetic energy as OpenMM's VerletIntegrator does: the half-step velocities are advanced half a step by the
    // forces (and velocity constraints), giving the kinetic energy at the same time as the potential. false: report the
    // half-step velocities' kinetic energy, as LangevinMiddleIntegrator does. Set by openmm_opt.VerletIntegrator, since
    // the half-step value gives a noticeably worse NVE total energy.
    bool verletKinetic = false;
    // Random-noise counter; reset only by loading a checkpoint or binding a new context.
    mutable long long noiseUsed = 0;
    // What changed in the context since the last step(); set via stateChanged, read by the kernel.
    // systemChanged means a force called updateParametersInContext.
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
