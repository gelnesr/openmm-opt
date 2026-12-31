// OmmApplyMonteCarloBarostatKernel: OpenMM's CommonApplyMonteCarloBarostatKernel (saved/restored state, kinetic
// energy) with the molecule-centre scaling replaced. OpenMM's scalePositions uses one thread per molecule and walks its
// atoms serially, so a large protein is one thread over thousands of atoms. Here every atom adds its position to its
// molecule's centre (double atomics), then moves by centre * (scale - 1). The arithmetic matches OpenMM's: geometric
// centre, and only posq moves, keeping mixed precision's correction. Used for contexts whose System has an
// OmmNonbondedForce (see the factory in OmmForce.cu); other contexts get OpenMM's kernel.
#include "openmm/common/CommonKernels.h"
#include "../src/integrate.cuh"

namespace OmmPlugin {

template <typename P>
__global__ void ommBaroCentres(int n, const P* __restrict__ posq, const int* __restrict__ atomIndex,
    const int* __restrict__ molOf, double* centre) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int m = molOf[atomIndex[k]]; const P p = posq[k];
    atomicAdd(&centre[3 * m], (double)p.x);
    atomicAdd(&centre[3 * m + 1], (double)p.y);
    atomicAdd(&centre[3 * m + 2], (double)p.z);
}
template <typename P>
__global__ void ommBaroScale(int n, P* posq, const int* __restrict__ atomIndex, const int* __restrict__ molOf,
    const double* __restrict__ centre, const double* __restrict__ invCount, double sx, double sy, double sz) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int m = molOf[atomIndex[k]]; const double w = invCount[m];
    P p = posq[k];
    p.x += centre[3 * m] * w * (sx - 1);
    p.y += centre[3 * m + 1] * w * (sy - 1);
    p.z += centre[3 * m + 2] * w * (sz - 1);
    posq[k] = p;
}

// ---- The barostat move on the device, inside the integrator's CUDA graphs (OmmIntegrator.cuh, evaluate in
// OmmForce.cu), with no host round trip. It is OpenMM's Monte Carlo move: draw a volume change, scale the molecules'
// centres, accept on w = dE + P dV - N kT ln(V'/V).
// Sequence: forces and energy at the current positions (with the list rebuilt first so its skins are full);
// ommBaroPropose and ommBaroTrial hand the trial positions and box to the nonbonded engine, which recomputes pairs and
// mesh; ommBaroDecide chooses. On rejection the engine's forces, influence function and box are restored
// (ommCopyWords); on acceptance OpenMM's positions are scaled (ommBaroApply) before the step integrates.
// Bonded terms are not re-evaluated: each lies inside a rigidly moving molecule, so its energy and forces are
// unchanged. CustomExternalForces do change and are evaluated at the trial too (ExtForce in OmmIntegrator.cuh).
// The trial reuses the current list. A pair's distance changes by at most |s - 1| (r + rho_i + rho_j), where s is the
// axis scale furthest from 1 and rho an atom's distance from its molecule's centre. Pairs are listed to the cutoff plus
// both half skins, so each atom needs |s - 1| (reach / 2 + rho) within its half skin. A trial that exceeds this is
// "tight": it is not taken, and the largest volume change is cut to what fits (ommBaroDecide).
// kind selects OpenMM's barostat, each following its Impl's arithmetic:
//   0 MonteCarloBarostat: all three axes together.
//   1 MonteCarloAnisotropicBarostat: one axis per move, chosen among those it scales.
//   2 MonteCarloMembraneBarostat: x and y together or apart; z free, fixed, or keeping the volume; surface tension.
//   3 MonteCarloFlexibleBarostat: every box element moves by up to volScale[0] (a length). Centres are scaled by the
//     diagonal ratios only. The shear moves no atom, but changes pair distances across a face, so it is added to what
//     the skins must cover. A trial whose box would need re-reduction is not taken, since the list's images depend on it.
// w = dE + P dV - tension dA - N kT ln(V'/V); the largest change is adapted per axis.
struct OmmBaroState {
    double box[6], old[6];        // box (diagonal, then b_x, c_x, c_y), and the box before the trial
    // Trial length scales, volume and area changes; energies before and at the trial.
    double scale[3], dV, dA, eOld, eNew;
    double trial[6], shear;       // trial box; how far its shear moves a pair across the box faces
    // Largest volume change per axis (OpenMM: 1% of the volume initially, adapted for 25-75% acceptance).
    double volScale[3];
    // Pressure in kJ/mol/nm^3 (per axis for the anisotropic barostat), tension in kJ/mol/nm^2, kT in kJ/mol. eVol / V
    // is the energy part that scales with volume (background and dispersion correction).
    double pressure[3], tension, kT, eVol;
    long long count, nTried, nAccepted, nTight;   // random draw counter; totals
    int nMol, tried[3], accepted[3], accept, tight, axis; unsigned seed;
    // The change this trial drew, in volScale's units (dV is reported as zero when the volume is kept).
    double drawn;
    // For a tight trial: the worst atom's need relative to its half skin (float bits, ratio > 1).
    unsigned over;
    // Largest slot image in b and c (recordImages). A pair's slots across the box differ by up to twice this in each.
    int imgM;
    // flags. Anisotropic: bit k set means axis k is scaled. Membrane: bit 0 means x and y together; bits 1-2 are the z
    // mode (0 free, 1 fixed, 2 constant volume).
    int kind, flags;
};
__device__ __forceinline__ double ommBaroUniform(unsigned seed, long long count, unsigned which) {
    const uint4 r = omm::philox(
        make_uint4((unsigned)count, (unsigned)(count >> 32), which, 0x6261726fu), make_uint2(seed, 0xba05u));
    return ((double)r.x * 4294967296.0 + (double)r.y + 0.5) * (1.0 / 18446744073709551616.0);
}
// Sums each molecule's atom positions into centre. order lists system atoms grouped by molecule; internal maps each to
// its place in OpenMM's arrays. Lanes of one molecule within a warp are combined by a prefix sum and the run's last lane
// does the atomic add, so a large molecule costs one atomic per warp rather than per atom.
template <typename P>
__global__ void ommBaroCentresSorted(int n, const P* __restrict__ posq, const int* __restrict__ order,
    const int* __restrict__ internal, const int* __restrict__ molOf, double* centre) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    int m = -1; double x = 0, y = 0, z = 0;
    if (i < n) { const int a = order[i]; m = molOf[a]; const P p = posq[internal[a]]; x = p.x; y = p.y; z = p.z; }
    for (int o = 1; o < 32; o <<= 1) {
        const double tx = __shfl_up_sync(0xffffffffu, x, o), ty = __shfl_up_sync(0xffffffffu, y, o),
                     tz = __shfl_up_sync(0xffffffffu, z, o);
        if (lane >= o) { x += tx; y += ty; z += tz; }
    }
    const int before = __shfl_up_sync(0xffffffffu, m, 1), after = __shfl_down_sync(0xffffffffu, m, 1);
    const unsigned starts = __ballot_sync(0xffffffffu, lane == 0 || before != m);
    const int first = 31 - __clz(starts & (0xffffffffu >> (31 - lane)));   // the run's first lane
    double bx = __shfl_sync(0xffffffffu, x, first > 0 ? first - 1 : 0),
           by = __shfl_sync(0xffffffffu, y, first > 0 ? first - 1 : 0),
           bz = __shfl_sync(0xffffffffu, z, first > 0 ? first - 1 : 0);
    if (first == 0) bx = by = bz = 0;
    if (m >= 0 && (lane == 31 || after != m)) {
        atomicAdd(&centre[3 * m], x - bx);
        atomicAdd(&centre[3 * m + 1], y - by);
        atomicAdd(&centre[3 * m + 2], z - bz);
    }
}
// ext: other energies a move changes (CustomExternalForces), before and at the trial.
__global__ void ommBaroPropose(OmmBaroState* S, const double* energy, const double* ext) {
    S->eOld = *energy + (ext ? ext[0] : 0); S->tight = 0; S->shear = 0; S->over = 0;
    for (int k = 0; k < 6; k++) S->old[k] = S->box[k];
    const double V = S->box[0] * S->box[1] * S->box[2];
    if (S->kind == 3) {   // MonteCarloFlexibleBarostatImpl's six draws, in its order: a_x, b_x, b_y, c_x, c_y, c_z
        const double ls = S->volScale[0]; const double* o = S->old; S->drawn = ls;
        auto u = [&](unsigned k) { return ls * 2 * (ommBaroUniform(S->seed, S->count, 16u + k) - 0.5); };
        double ax = o[0] + u(0), bx = o[3] + u(1), by = o[1] + u(2), cx = o[4] + u(3), cy = o[5] + u(4),
               cz = o[2] + u(5);
        const bool reduced =
            ax > 0 && by > 0 && cz > 0 && rint(cy / by) == 0 && rint(cx / ax) == 0 && rint(bx / ax) == 0;
        // A trial outside reduced form (OpenMM would re-reduce it) is not taken, and the scale is kept. Shrinking it as
        // for a tight trial would collapse it for a dodecahedron or octahedron, whose c_y = b_y / 2 sits on that edge.
        if (!reduced) { S->tight = 2; ax = o[0]; bx = o[3]; by = o[1]; cx = o[4]; cy = o[5]; cz = o[2]; }
        const double s[3] = {ax / o[0], by / o[1], cz / o[2]};
        const double dx = fabs(bx - s[0] * o[3]) + fabs(cx - s[0] * o[4]), dy = cy - s[1] * o[5];
        S->shear = sqrt(dx * dx + dy * dy); S->dV = ax * by * cz - V; S->axis = 0; S->dA = 0;
        for (int k = 0; k < 3; k++) S->scale[k] = s[k];
        S->box[0] = ax; S->box[1] = by; S->box[2] = cz; S->box[3] = bx; S->box[4] = cx; S->box[5] = cy;
        for (int k = 0; k < 6; k++) S->trial[k] = S->box[k];
        return;
    }
    // Choose the axis as OpenMM does: each with probability 1/3, redrawn when the barostat does not move that one.
    int axis = 0; const bool xyTogether = S->flags & 1; const int zMode = S->flags >> 1;
    for (unsigned it = 0; S->kind && it < 256; it++) {
        const double rnd = ommBaroUniform(S->seed, S->count, 2u + it) * 3.0;
        const int a = rnd < 1.0 ? 0 : rnd < 2.0 ? 1 : 2;
        if (S->kind == 1) { if ((S->flags >> a) & 1) { axis = a; break; } }
        else if (a == 0) { axis = 0; break; }
        else if (a == 1) { axis = xyTogether ? 0 : 1; break; }
        else if (zMode == 0) { axis = 2; break; }
    }
    double dV = S->volScale[axis] * 2 * (ommBaroUniform(S->seed, S->count, 0u) - 0.5);
    const double r = (V + dV) / V;
    S->drawn = fabs(dV);
    double s[3] = {1, 1, 1};
    if (S->kind == 0) s[0] = s[1] = s[2] = cbrt(r);
    else if (S->kind == 1) s[axis] = r;
    else {
        if (axis < 2 && xyTogether) s[0] = s[1] = sqrt(r); else s[axis] = r;
        if (zMode == 2) { s[2] = 1.0 / (s[0] * s[1]); dV = 0; }
    }
    S->dV = dV; S->axis = axis; S->dA = S->old[0] * s[0] * S->old[1] * s[1] - S->old[0] * S->old[1];
    for (int k = 0; k < 3; k++) { S->scale[k] = s[k]; S->box[k] = S->old[k] * s[k]; }
    // Off-diagonal components scale with their axes, as the atoms do: b_x, c_x by x; c_y by y.
    S->box[3] = S->old[3] * s[0]; S->box[4] = S->old[4] * s[0]; S->box[5] = S->old[5] * s[1];
    for (int k = 0; k < 6; k++) S->trial[k] = S->box[k];
}
// Writes trial positions into the engine's system-order array (charge kept), each atom moved by its molecule's centre
// times (s - 1), as ommBaroApply does to OpenMM's positions on acceptance. Also flags a tight trial.
template <typename P>
__global__ void ommBaroTrial(int n, const P* __restrict__ pos, const float4* __restrict__ corr,
    const int* __restrict__ atomIndex, const int* __restrict__ molOf, const double* __restrict__ centre,
    const double* __restrict__ invCount, OmmBaroState* S, float4* out, double4* outD, const float* halfSkin,
    int* blown) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int a = atomIndex[k], m = molOf[a];
    const double w = invCount[m], sx = S->scale[0] - 1, sy = S->scale[1] - 1, sz = S->scale[2] - 1;
    const double s1 = fmax(fabs(sx), fmax(fabs(sy), fabs(sz)));
    const P p = pos[k]; double x = p.x, y = p.y, z = p.z;
    const double cx = centre[3 * m] * w, cy = centre[3 * m + 1] * w, cz = centre[3 * m + 2] * w;
    const double rho = sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz));
    // Shear moves a pair across the box by its image difference in b and c: one for the neighbouring image, plus up to
    // twice the slots' largest image, since slot positions are not wrapped between re-sorts.
    const float need =
        (float)((s1 * (0.5 * omm::PC.reach + rho) + 0.5 * S->shear * (1 + 2 * S->imgM)) / (0.9 * halfSkin[a]));
    if (!(need <= 1.f)) { if (S->tight != 2) S->tight = 1; atomicMax(&S->over, __float_as_uint(need)); }
    if (corr) { const float4 c = corr[k]; x += c.x; y += c.y; z += c.z; }
    x += cx * sx; y += cy * sy; z += cz * sz;
    // Non-finite positions (a blown-up run) are not passed on, because the mesh spread indexes by them and would write
    // outside the grid. The run fails at the next check.
    if (!(fabs(x) < 1e6 && fabs(y) < 1e6 && fabs(z) < 1e6)) {
        omm::markBlown(blown, a, (float)x, (float)y, (float)z, 0.f, 0.f, 0.f);
        x = y = z = 0;
    }
    float4 o = out[a]; o.x = (float)x; o.y = (float)y; o.z = (float)z; out[a] = o;
    if (outD) { double4 d = outD[a]; d.x = x; d.y = y; d.z = z; outD[a] = d; }
}
__global__ void ommBaroDecide(OmmBaroState* S, const double* energy, const double* ext) {
    S->eNew = *energy + (ext ? ext[1] : 0);
    const double V = S->old[0] * S->old[1] * S->old[2], newV = V + S->dV; const int ax = S->axis;
    bool acc = false;
    if (S->tight == 2) {}   // not in reduced form (see ommBaroPropose)
    else if (S->tight) {
        // Not taken. The need is proportional to the change, so cut the largest change to what the worst atom's half
        // skin covers, less 2%, and by at least a factor of 1.1.
        const double over = __uint_as_float(S->over);
        S->volScale[ax] = over > 1 ? fmin(S->volScale[ax] / 1.1, S->drawn / (1.02 * over)) : S->volScale[ax] / 1.1;
        S->nTight++;
    }
    else {
        double w = (S->eNew - S->eOld) + S->eVol * (1 / newV - 1 / V) + S->pressure[S->kind == 1 ? ax : 0] * S->dV -
            S->tension * S->dA - S->nMol * S->kT * log(newV / V);
        if (S->kind == 3)   // flexible barostat: N - 2 molecules plus the box's own measure term
            w = (S->eNew - S->eOld) + S->eVol * (1 / newV - 1 / V) + S->pressure[0] * S->dV -
                (S->nMol - 2) * S->kT * log(newV / V) -
                S->kT * log((S->trial[0] * S->trial[0] * S->trial[1]) / (S->old[0] * S->old[0] * S->old[1]));
        // A NaN energy or a box with no volume is never accepted (OpenMM's test, w > 0 && ..., would accept it).
        acc = isfinite(w) && newV > 0 && !(w > 0 && ommBaroUniform(S->seed, S->count, 1u) > exp(-w / S->kT));
        S->tried[ax]++; S->nTried++; if (acc) { S->accepted[ax]++; S->nAccepted++; }
        if (S->tried[ax] >= 10) {   // OpenMM's step-size adaptation
            if (S->accepted[ax] < 0.25 * S->tried[ax]) { S->volScale[ax] /= 1.1; S->tried[ax] = S->accepted[ax] = 0;
            } else if (S->accepted[ax] > 0.75 * S->tried[ax]) {
                S->volScale[ax] = fmin(S->volScale[ax] * 1.1, (S->kind == 3 ? cbrt(newV) : V) * 0.3);
                S->tried[ax] = S->accepted[ax] = 0;
            }
        }
    }
    S->count++; S->accept = acc;
    if (!acc) for (int k = 0; k < 6; k++) S->box[k] = S->old[k];
}
// Copies n 4-byte words unless *unless is set (restores after a rejected move: unless = accepted).
__global__ void ommCopyWords(
    size_t n, const unsigned* __restrict__ src, unsigned* __restrict__ dst, const int* unless) {
    if (unless && *unless) return;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) dst[i] = src[i];
}
// On acceptance, scales OpenMM's positions as its barostat would (posq only; the mixed-precision correction is kept).
template <typename P>
__global__ void ommBaroApply(int n, P* posq, const int* __restrict__ atomIndex, const int* __restrict__ molOf,
    const double* __restrict__ centre, const double* __restrict__ invCount, const OmmBaroState* S) {
    if (!S->accept) return;
    const int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return;
    const int m = molOf[atomIndex[k]]; const double w = invCount[m];
    P p = posq[k];
    p.x += centre[3 * m] * w * (S->scale[0] - 1);
    p.y += centre[3 * m + 1] * w * (S->scale[1] - 1);
    p.z += centre[3 * m + 2] * w * (S->scale[2] - 1);
    posq[k] = p;
}
// Copies the device box into the step kernel's constants (used by wrapd, wrapv).
__global__ void ommBaroIC(const OmmBaroState* S, omm::IntegratorConsts* ic) {
    for (int k = 0; k < 3; k++) { ic->L[k] = S->box[k]; ic->invL[k] = 1 / S->box[k]; ic->off[k] = S->box[3 + k]; }
}

class OmmApplyMonteCarloBarostatKernel : public CommonApplyMonteCarloBarostatKernel {
    OmmCtxGuard ctxGuard;   // declared first so it is destroyed last
public:
    OmmApplyMonteCarloBarostatKernel(std::string name, const Platform& platform, CudaContext& cu)
        : CommonApplyMonteCarloBarostatKernel(name, platform, cu), cu(cu) {}
    ~OmmApplyMonteCarloBarostatKernel() {
        ctxGuard.enter(cu);
        for (void* p : {(void*)molOf, (void*)centre, (void*)invCount, savedForce})
            if (p) cudaFree(p);
    }
// OpenMM < 8.3 has no box-component count; 1 covers the isotropic, anisotropic and membrane barostats.
#ifdef OMMOPT_NO_BARO_COMPONENTS
    void initialize(const System& system, const Force& barostat, bool rigidMolecules) override {
        const int components = 1;
        CommonApplyMonteCarloBarostatKernel::initialize(system, barostat, rigidMolecules);
#else
    void initialize(const System& system, const Force& barostat, int components, bool rigidMolecules) override {
        CommonApplyMonteCarloBarostatKernel::initialize(system, barostat, components, rigidMolecules);
#endif
        rigid = ommSharedOf(cu).baroRigid = rigidMolecules; comps = components;
    }
    // Forces are saved and restored along with the coordinates (see OmmShared in OmmForce.cu).
    void saveCoordinates(ContextImpl& context) override {
        CommonApplyMonteCarloBarostatKernel::saveCoordinates(context); savedOrder = cu.getAtomIndex();
        ContextSelector selector(cu);
        const size_t bytes = 3 * (size_t)cu.getPaddedNumAtoms() * sizeof(long long);
        if (bytes != savedBytes) {
            if (savedForce) CK(cudaFree(savedForce));
            savedForce = nullptr;
            savedBytes = 0;
            CK(cudaMalloc(&savedForce, bytes));
            savedBytes = bytes;
        }
        CK(cudaMemcpyAsync(savedForce, (const void*)cu.getLongForceBuffer().getDevicePointer(), bytes,
            cudaMemcpyDeviceToDevice, (cudaStream_t)cu.getCurrentStream()));
        OmmShared& sh = ommSharedOf(cu); sh.baroForcesOk = sh.evalsSinceStep > 0;
    }
    void restoreCoordinates(ContextImpl& context) override {
        CommonApplyMonteCarloBarostatKernel::restoreCoordinates(context);
        ContextSelector selector(cu);
        // Setting the trial box may have reordered the atoms.
        if (cu.getAtomIndex() != savedOrder) cu.setAtomIndex(savedOrder);
        if (savedForce)
            CK(cudaMemcpyAsync((void*)cu.getLongForceBuffer().getDevicePointer(), savedForce, savedBytes,
                cudaMemcpyDeviceToDevice, (cudaStream_t)cu.getCurrentStream()));
        ommSharedOf(cu).baroRejected = true;
    }
#ifdef OMM_BAROSTAT_SHEARS   // OpenMM 8.6 and later (set by build.sh)
    void scaleCoordinates(
        ContextImpl& context, double sx, double sy, double sz, double xy, double xz, double yz) override {
        if (xy == 0 && xz == 0 && yz == 0) return scaleCoordinates(context, sx, sy, sz);
        { OmmShared& sh = ommSharedOf(cu); sh.baroMoved = true; sh.baroRejected = false; }
        CommonApplyMonteCarloBarostatKernel::scaleCoordinates(context, sx, sy, sz, xy, xz, yz);
    }
#endif
    void scaleCoordinates(ContextImpl& context, double sx, double sy, double sz) {
        // Make the context current here, covering setup's allocations too: OpenMM's call before this leaves none
        // current, which an exclusive-process GPU refuses.
        ContextSelector selector(cu);
        { OmmShared& sh = ommSharedOf(cu); sh.baroMoved = true; sh.baroRejected = false; }
        // The first call goes through OpenMM's kernel at scale 1, a no-op that sets up state its other methods share.
        // A barostat that also shears the box always uses OpenMM's kernel.
        if (!molOf || comps == 6) {
            CommonApplyMonteCarloBarostatKernel::scaleCoordinates(
                context, comps == 6 ? sx : 1, comps == 6 ? sy : 1, comps == 6 ? sz : 1);
            if (comps == 6) return;
            setup(context);
        }
        cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
        const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer();
        const int G = (n + 255) / 256;
        CK(cudaMemsetAsync(centre, 0, 3 * nm * sizeof(double), st));
        if (cu.getUseDoublePrecision()) {
            double4* p = (double4*)cu.getPosq().getDevicePointer();
            ommBaroCentres<double4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre);
            ommBaroScale<double4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre, invCount, sx, sy, sz);
        } else {
            float4* p = (float4*)cu.getPosq().getDevicePointer();
            ommBaroCentres<float4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre);
            ommBaroScale<float4><<<G, 256, 0, st>>>(n, p, atomIndex, molOf, centre, invCount, sx, sy, sz);
        }
        CK(cudaGetLastError());
    }
private:
    // Maps each atom to its molecule (OpenMM's molecules, or the atom itself when molecules are not rigid).
    void setup(ContextImpl& context) {
        n = context.getSystem().getNumParticles();
        std::vector<int> mo(n); std::vector<double> ic;
        if (rigid) {
            const auto& mols = context.getMolecules();
            for (size_t m = 0; m < mols.size(); m++) {
                for (int a : mols[m]) mo[a] = m;
                ic.push_back(1.0 / mols[m].size());
            }
        } else {
            for (int a = 0; a < n; a++) mo[a] = a;
            ic.assign(n, 1.0);
        }
        nm = ic.size();
        CK(cudaMalloc(&molOf, n * sizeof(int)));
        CK(cudaMalloc(&centre, 3 * nm * sizeof(double)));
        CK(cudaMalloc(&invCount, nm * sizeof(double)));
        CK(cudaMemcpy(molOf, mo.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(invCount, ic.data(), nm * sizeof(double), cudaMemcpyHostToDevice));
    }
    CudaContext& cu; bool rigid = true; int comps = 1, n = 0, nm = 0;
    int* molOf = nullptr;
    double *centre = nullptr, *invCount = nullptr;
    void* savedForce = nullptr;
    size_t savedBytes = 0;
    std::vector<int> savedOrder;
};

}  // namespace OmmPlugin
