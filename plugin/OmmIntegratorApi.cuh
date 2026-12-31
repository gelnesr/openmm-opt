// OmmLangevinMiddleIntegrator's methods, checkpointing, serialization proxy, and kernel factory.
// Not a standalone header: included by OmmIntegrator.cuh inside namespace OmmPlugin.

// ---- the integrator
OmmLangevinMiddleIntegrator::OmmLangevinMiddleIntegrator(double T, double gamma, double dt, int k, bool tune)
    : temperature(T), friction(gamma), graphSteps(k), tuneList(tune) {
    setStepSize(dt); setConstraintTolerance(1e-5);
}
void OmmLangevinMiddleIntegrator::initialize(ContextImpl& c) {
    context = &c; owner = &c.getOwner(); noiseUsed = 0;
    std::string why;
    if (c.getPlatform().getName() != "CUDA")
        why = "the " + c.getPlatform().getName() + " platform (openmm-opt's step kernel is CUDA's)";
    else try {
        kernel = c.getPlatform().createKernel(IntegrateOmmLangevinMiddleKernel::Name(), c);
        kernel.getAs<IntegrateOmmLangevinMiddleKernel>().initialize(c.getSystem(), *this);
    } catch (OmmNotNative& e) { why = e.what(); kernel = Kernel(); }
    if (why.empty()) return;
    if (nhChain > 0)
        throw OpenMMException(
            "openmm-opt's NoseHooverIntegrator: " + why + " - openmm.NoseHooverIntegrator steps such a context");
    // Fall back to OpenMM's LangevinMiddleIntegrator kernel with the same settings; step() then runs OpenMM's loop.
    fprintf(stderr, "openmm-opt: %s: OpenMM's LangevinMiddleIntegrator kernel steps this context\n", why.c_str());
    openmmInteg = std::make_unique<LangevinMiddleIntegrator>(temperature, friction, getStepSize());
    openmmInteg->setConstraintTolerance(getConstraintTolerance()); openmmInteg->setRandomNumberSeed(seed);
    openmmInteg->setIntegrationForceGroups(getIntegrationForceGroups());
    kernel = c.getPlatform().createKernel(IntegrateLangevinMiddleStepKernel::Name(), c);
    kernel.getAs<IntegrateLangevinMiddleStepKernel>().initialize(c.getSystem(), *openmmInteg);
}
// Checkpoint layout: the noise counter, then for a Nose-Hoover chain a tag and the chain's 17 doubles. The integrator's
// data is last in the stream, so a missing tag at the end means there is no chain state.
static const unsigned long long OMM_NH_TAG = 0x31304E48544D4D4FULL;   // "OMMTHN01"
void OmmLangevinMiddleIntegrator::createCheckpoint(std::ostream& s) const {
    s.write((const char*)&noiseUsed, sizeof noiseUsed);
    double nh[17];
    if (nhChain > 0 && context && !openmmInteg &&
        const_cast<Kernel&>(kernel).getAs<IntegrateOmmLangevinMiddleKernel>().nhGet(
            nh)) {   // bound, and using the native kernel
        s.write((const char*)&OMM_NH_TAG, sizeof OMM_NH_TAG); s.write((const char*)nh, sizeof nh);
    }
}
void OmmLangevinMiddleIntegrator::loadCheckpoint(std::istream& s) {
    noiseUsed = 0; s.read((char*)&noiseUsed, sizeof noiseUsed);
    unsigned long long tag = 0; double nh[17];
    s.read((char*)&tag, sizeof tag);
    // No chain state saved.
    if (s.gcount() != (std::streamsize)sizeof tag || tag != OMM_NH_TAG) { s.clear(); return; }
    s.read((char*)nh, sizeof nh);
    if (s.gcount() != (std::streamsize)sizeof nh)
        throw OpenMMException("openmm-opt: the checkpoint's Nose-Hoover state is cut short");
    if (nhChain > 0 && context && !openmmInteg) kernel.getAs<IntegrateOmmLangevinMiddleKernel>().nhSet(nh);
}
void OmmLangevinMiddleIntegrator::cleanup() { kernel = Kernel(); openmmInteg.reset(); }
// Report OpenMM's step kernel name so a context can be created on any platform; on CUDA initialize() swaps in the
// native kernel.
std::vector<std::string> OmmLangevinMiddleIntegrator::getKernelNames() {
    return {IntegrateLangevinMiddleStepKernel::Name()};
}
void OmmLangevinMiddleIntegrator::step(int steps) {
    if (context == nullptr) throw OpenMMException("openmm-opt: not bound to a context");
    if (openmmInteg) {   // mirrors LangevinMiddleIntegrator::step, re-syncing settings each call
        openmmInteg->setTemperature(temperature);
        openmmInteg->setFriction(friction);
        openmmInteg->setStepSize(getStepSize());
        openmmInteg->setConstraintTolerance(getConstraintTolerance());
        openmmInteg->setIntegrationForceGroups(getIntegrationForceGroups());
        for (int i = 0; i < steps; i++) {
            context->updateContextState();
            context->calcForcesAndEnergy(true, false, getIntegrationForceGroups());
            kernel.getAs<IntegrateLangevinMiddleStepKernel>().execute(*context, *openmmInteg);
        }
        return;
    }
    kernel.getAs<IntegrateOmmLangevinMiddleKernel>().execute(*context, *this, steps);
}
bool OmmLangevinMiddleIntegrator::listTuned() {
    if (context == nullptr) throw OpenMMException("openmm-opt: not bound to a context");
    return openmmInteg || !kernel.getAs<IntegrateOmmLangevinMiddleKernel>().tunePending();
}
void OmmLangevinMiddleIntegrator::retuneList() {
    if (context == nullptr) throw OpenMMException("openmm-opt: not bound to a context");
    if (!openmmInteg) kernel.getAs<IntegrateOmmLangevinMiddleKernel>().retune();
}
bool OmmLangevinMiddleIntegrator::nativeState(std::string& why) {
    if (context == nullptr) { why = "not bound to a context"; return false; }
    if (openmmInteg) { why = "OpenMM's LangevinMiddleIntegrator kernel steps this context"; return false; }
    return kernel.getAs<IntegrateOmmLangevinMiddleKernel>().nativeInfo(why);
}
bool OmmLangevinMiddleIntegrator::barostatState(double* out) {
    if (openmmInteg || context == nullptr) return false;
    return kernel.getAs<IntegrateOmmLangevinMiddleKernel>().baroState(out);
}
double OmmLangevinMiddleIntegrator::computeKineticEnergy() {
    if (openmmInteg)
        return kernel.getAs<IntegrateLangevinMiddleStepKernel>().computeKineticEnergy(*context, *openmmInteg);
    // verletKinetic: forces are current (kineticEnergyRequiresForce), so advance velocities half a step.
    if (verletKinetic) return kernel.getAs<IntegrateOmmLangevinMiddleKernel>().kineticEnergyShifted(0.5 * getStepSize());
    return kernel.getAs<IntegrateOmmLangevinMiddleKernel>().kineticEnergy();
}

class OmmLangevinMiddleIntegratorProxy : public SerializationProxy {
public:
    OmmLangevinMiddleIntegratorProxy() : SerializationProxy("OmmLangevinMiddleIntegrator") {}
    void serialize(const void* object, SerializationNode& node) const override {
        const OmmLangevinMiddleIntegrator& i = *static_cast<const OmmLangevinMiddleIntegrator*>(object);
        node.setIntProperty("version", 1)
            .setDoubleProperty("stepSize", i.getStepSize())
            .setDoubleProperty("constraintTolerance", i.getConstraintTolerance())
            .setDoubleProperty("temperature", i.temperature)
            .setDoubleProperty("friction", i.friction)
            .setIntProperty("randomSeed", i.seed)
            .setIntProperty("graphSteps", i.graphSteps)
            .setIntProperty("tuneList", i.tuneList)
            .setIntProperty("constraintKernel", i.constraintKernel)
            .setIntProperty("deviceBarostat", i.deviceBarostat)
            .setIntProperty("nativeLoop", i.nativeLoop)
            .setIntProperty("nhChain", i.nhChain)
            .setIntProperty("nhMTS", i.nhMTS)
            .setIntProperty("nhYS", i.nhYS)
            .setDoubleProperty("nhFrequency", i.nhFrequency)
            .setIntProperty("verletKinetic", i.verletKinetic)
            .setIntProperty("integrationForceGroups", i.getIntegrationForceGroups());
    }
    void* deserialize(const SerializationNode& node) const override {
        auto* i = new OmmLangevinMiddleIntegrator(node.getDoubleProperty("temperature"),
            node.getDoubleProperty("friction"), node.getDoubleProperty("stepSize"),
            node.getIntProperty("graphSteps", 50), node.getIntProperty("tuneList", 1) != 0);
        i->setConstraintTolerance(node.getDoubleProperty("constraintTolerance", 1e-5));
        i->seed = node.getIntProperty("randomSeed", 0);
        i->constraintKernel = node.getIntProperty("constraintKernel", 0);
        i->deviceBarostat = node.getIntProperty("deviceBarostat", 1) != 0;
        i->nativeLoop = node.getIntProperty("nativeLoop", 1) != 0;
        i->nhChain = node.getIntProperty("nhChain", 0);
        i->nhMTS = node.getIntProperty("nhMTS", 3);
        i->nhYS = node.getIntProperty("nhYS", 7);
        i->nhFrequency = node.getDoubleProperty("nhFrequency", 1.0);
        i->verletKinetic = node.getIntProperty("verletKinetic", 0) != 0;
        i->setIntegrationForceGroups(node.getIntProperty("integrationForceGroups", -1));
        return i;
    }
};

KernelImpl* createIntegrator(std::string name, const Platform& platform, CudaContext& cu) {
    return new IntegrateOmmLangevinMiddleKernel(name, platform, cu);
}
