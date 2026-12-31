// libOpenMMOptOpenCL: faster PME reciprocal space on OpenMM's OpenCL platform.
// Wraps OpenMM's OpenCL NonbondedForce kernel, which keeps direct space. Reciprocal space uses OpenMM's alpha, mesh and
// order-5 B-splines (Essmann et al., J. Chem. Phys. 103, 8577 (1995)), with the charge grid summed exactly in fixed
// point. OpenMM's kernel does everything for other methods, several devices, NVIDIA devices using OpenMM's PME queue,
// and with OPENMM_OPT_OPENCL=0.
#include "openmm/KernelFactory.h"
#include "openmm/NonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include "openmm/System.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/kernels.h"
#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeSort.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/opencl/OpenCLContext.h"
#include "openmm/opencl/OpenCLKernels.h"
#include "openmm/opencl/OpenCLParallelKernels.h"
#include "openmm/opencl/OpenCLPlatform.h"
#include "openmm/reference/SimTKOpenMMRealType.h"
#include <cmath>
#include <map>
#include <cstdlib>
#include <string>
#include <vector>

using namespace OpenMM;

namespace {

const int ORDER = 5;          // B-spline order, as OpenMM's PME
const int BLOCK = 8;          // mesh cells per side of a spreading block (its local tile is (BLOCK + ORDER - 1)^3)
const int SPREAD_GROUP = 256; // work-group size of the spreading kernel
const int SORT_EVERY = 10;    // evaluations between sorts of the atoms by block

// Grid index is x*NY*NZ + y*NZ + z. An atom at mesh coordinate t covers points floor(t) + 0..ORDER-1.
const char* const SOURCE = R"CL(
// B-spline weights for fractional offsets d, and optionally their derivatives.
DEVICE void bspline3(real3 d, real3* w, real3* dw) {
    w[0] = make_real3(1) - d; w[1] = d;
#pragma unroll
    for (int k = 3; k < ORDER; k++) {
        const real div = RECIP((real) (k - 1));
        w[k - 1] = div * d * w[k - 2];
#pragma unroll
        for (int j = 1; j < k - 1; j++)
            w[k - j - 1] = div * ((d + make_real3(j)) * w[k - j - 2] + (make_real3(k - j) - d) * w[k - j - 1]);
        w[0] = div * (make_real3(1) - d) * w[0];
    }
    if (dw != 0) {
        dw[0] = -w[0];
#pragma unroll
        for (int j = 1; j < ORDER - 1; j++) dw[j] = w[j - 1] - w[j];
        dw[ORDER - 1] = w[ORDER - 2];
    }
    const real div = RECIP((real) (ORDER - 1));
    w[ORDER - 1] = div * d * w[ORDER - 2];
#pragma unroll
    for (int j = 1; j < ORDER - 1; j++)
        w[ORDER - j - 1] = div * ((d + make_real3(j)) * w[ORDER - j - 2] + (make_real3(ORDER - j) - d) * w[ORDER - j - 1]);
    w[0] = div * (make_real3(1) - d) * w[0];
}

DEVICE real3 meshCoord(real4 pos, real4 rx, real4 ry, real4 rz) {
    real3 t = make_real3(pos.x * rx.x + pos.y * ry.x + pos.z * rz.x, pos.y * ry.y + pos.z * rz.y, pos.z * rz.z);
    t.x = (t.x - floor(t.x)) * NX;
    t.y = (t.y - floor(t.y)) * NY;
    t.z = (t.z - floor(t.z)) * NZ;
    return t;
}

// Sort key: each atom's block of BLK^3 mesh cells, then its cell within the block.
#define BLK3 (BLK * BLK * BLK)
KERNEL void blockKeys(GLOBAL const real4* RESTRICT posq, GLOBAL int2* RESTRICT order, real4 rx, real4 ry, real4 rz) {
    for (int atom = GLOBAL_ID; atom < NUM_ATOMS; atom += GLOBAL_SIZE) {
        const real3 t = meshCoord(posq[atom], rx, ry, rz);
        const int gx = min((int) t.x, NX - 1), gy = min((int) t.y, NY - 1), gz = min((int) t.z, NZ - 1);
        const int block = ((gx / BLK) * NBY + gy / BLK) * NBZ + gz / BLK;
        order[atom] = make_int2(atom, block * BLK3 + ((gx % BLK) * BLK + gy % BLK) * BLK + gz % BLK);
    }
}

// start[b] = first position in the sorted order of block b's atoms; start[NBLOCKS] = NUM_ATOMS.
KERNEL void blockBounds(GLOBAL const int2* RESTRICT order, GLOBAL int* RESTRICT start) {
    for (int i = GLOBAL_ID; i < NUM_ATOMS; i += GLOBAL_SIZE) {
        const int k = order[i].y / BLK3, prev = i > 0 ? order[i - 1].y / BLK3 : -1;
        for (int b = prev + 1; b <= k; b++) start[b] = i;
        if (i == NUM_ATOMS - 1)
            for (int b = k + 1; b <= NBLOCKS; b++) start[b] = NUM_ATOMS;
    }
}

// One work-group per block: its atoms add into a local tile, then the tile into the grid. Atoms that left their block
// since the last sort add to the grid directly. Each fixed-point value is split as hi * 2^20 + lo (0 <= lo < 2^20),
// so 32-bit atomic sums are exact (the second half of the grid holds lo).
#define TW (BLK + ORDER - 1)
DEVICE void addGlobal(GLOBAL int* grid, int index, long v) {
    atomic_add(&grid[index], (int) (v >> 20));
    atomic_add(&grid[index + NX * NY * NZ], (int) (v & 0xFFFFF));
}
KERNEL void spread(GLOBAL const real4* RESTRICT posq, GLOBAL int* RESTRICT grid, real4 rx, real4 ry, real4 rz,
        GLOBAL const int2* RESTRICT order, GLOBAL const int* RESTRICT start) {
    LOCAL int tile[2 * TW * TW * TW];
    for (int b = GROUP_ID; b < NBLOCKS; b += NUM_GROUPS) {
        const int bx = b / (NBY * NBZ), by = (b / NBZ) % NBY, bz = b % NBZ;
        const int ox = bx * BLK, oy = by * BLK, oz = bz * BLK;
        for (int i = LOCAL_ID; i < 2 * TW * TW * TW; i += LOCAL_SIZE) tile[i] = 0;
        SYNC_THREADS;
        const int first = start[b], count = start[b + 1] - first;
        for (int i = LOCAL_ID; i < count * ORDER; i += LOCAL_SIZE) {
            const int k = i / ORDER, iz = i - k * ORDER, atom = order[first + k].x;
            const real4 pos = posq[atom];
            const real q = pos.w * EPSILON_FACTOR;
            if (q == 0) continue;
            const real3 t = meshCoord(pos, rx, ry, rz);
            const int gx = min((int) t.x, NX - 1), gy = min((int) t.y, NY - 1), gz = min((int) t.z, NZ - 1);
            real3 w[ORDER];
            bspline3(t - make_real3(gx, gy, gz), w, 0);
            real wz = 0;
#pragma unroll
            for (int j = 0; j < ORDER; j++) wz = (j == iz ? w[j].z : wz);
            const real qz = q * wz;
            const int lx = gx - ox, ly = gy - oy, lz = gz - oz;
            const bool inTile = lx >= 0 && lx < BLK && ly >= 0 && ly < BLK && lz >= 0 && lz < BLK;
            int z = gz + iz; z -= (z >= NZ ? NZ : 0);
#pragma unroll
            for (int ix = 0; ix < ORDER; ix++) {
                int x = gx + ix; x -= (x >= NX ? NX : 0);
                const real qzx = qz * w[ix].x;
#pragma unroll
                for (int iy = 0; iy < ORDER; iy++) {
                    const long v = realToFixedPoint(qzx * w[iy].y);
                    if (inTile) {
                        const int l = ((lx + ix) * TW + ly + iy) * TW + lz + iz;
                        atomic_add(&tile[l], (int) (v >> 20));
                        atomic_add(&tile[l + TW * TW * TW], (int) (v & 0xFFFFF));
                    }
                    else {
                        int y = gy + iy; y -= (y >= NY ? NY : 0);
                        addGlobal(grid, (x * NY + y) * NZ + z, v);
                    }
                }
            }
        }
        SYNC_THREADS;
        if (count > 0)
            for (int i = LOCAL_ID; i < TW * TW * TW; i += LOCAL_SIZE) {
                const int hi = tile[i], lo = tile[i + TW * TW * TW];
                if (hi == 0 && lo == 0) continue;
                const int tx = i / (TW * TW), ty = (i / TW) % TW, tz = i % TW;
                const int x = (ox + tx) % NX, y = (oy + ty) % NY, z = (oz + tz) % NZ;
                const int index = (x * NY + y) * NZ + z;
                atomic_add(&grid[index], hi);
                atomic_add(&grid[index + NX * NY * NZ], lo);
            }
        SYNC_THREADS;
    }
}

// Fixed point to real, clearing the fixed-point grid for the next spread.
KERNEL void finish(GLOBAL int* RESTRICT fixedGrid, GLOBAL real* RESTRICT grid) {
    const real scale = 1 / (real) 0x100000000;
    for (int i = GLOBAL_ID; i < NX * NY * NZ; i += GLOBAL_SIZE) {
        const long v = ((long) fixedGrid[i] << 20) + (long) fixedGrid[i + NX * NY * NZ];
        grid[i] = scale * (real) v;
        fixedGrid[i] = 0;
        fixedGrid[i + NX * NY * NZ] = 0;
    }
}

// Multiply by the influence function; optionally sum the energy.
KERNEL void convolve(GLOBAL real2* RESTRICT grid, GLOBAL mixed* RESTRICT energyBuffer, GLOBAL const real* RESTRICT bx,
        GLOBAL const real* RESTRICT by, GLOBAL const real* RESTRICT bz, real4 rx, real4 ry, real4 rz, int withEnergy) {
    const int NZH = NZ / 2 + 1;
    const real scale = rx.x * ry.y * rz.z * (real) 0.31830988618379067;   // 1 / (pi V)
    mixed energy = 0;
    for (int i = GLOBAL_ID; i < NX * NY * NZH; i += GLOBAL_SIZE) {
        const int kx = i / (NY * NZH), rem = i - kx * NY * NZH, ky = rem / NZH, kz = rem - ky * NZH;
        if (kx == 0 && ky == 0 && kz == 0) { grid[i] = make_real2(0, 0); continue; }
        const int mx = kx < (NX + 1) / 2 ? kx : kx - NX;
        const int my = ky < (NY + 1) / 2 ? ky : ky - NY;
        const int mz = kz < (NZ + 1) / 2 ? kz : kz - NZ;
        const real m1 = mx * rx.x;
        const real m2 = mx * ry.x + my * ry.y;
        const real m3 = mx * rz.x + my * rz.y + mz * rz.z;
        const real m2sum = m1 * m1 + m2 * m2 + m3 * m3;
        const real g = scale * exp(-RECIP_EXP_FACTOR * m2sum) / (m2sum * bx[kx] * by[ky] * bz[kz]);
        const real2 s = grid[i];
        if (withEnergy) {
            const real w = (kz == 0 || 2 * kz == NZ) ? 1 : 2;   // the half grid stands for the conjugate half
            energy += 0.5f * w * g * (s.x * s.x + s.y * s.y);
        }
        grid[i] = make_real2(s.x * g, s.y * g);
    }
    if (withEnergy) energyBuffer[GLOBAL_ID] += energy;
}

// Force: -q times the gradient of the convolved potential.
KERNEL void interpolate(GLOBAL const real4* RESTRICT posq, GLOBAL mm_long* RESTRICT forceBuffers,
        GLOBAL const real* RESTRICT grid, real4 rx, real4 ry, real4 rz, GLOBAL const int2* RESTRICT order) {
    for (int k = GLOBAL_ID; k < NUM_ATOMS; k += GLOBAL_SIZE) {
        const int atom = order[k].x;
        const real4 pos = posq[atom];
        const real q = pos.w * EPSILON_FACTOR;
        if (q == 0) continue;
        const real3 t = meshCoord(pos, rx, ry, rz);
        const int gx = min((int) t.x, NX - 1), gy = min((int) t.y, NY - 1), gz = min((int) t.z, NZ - 1);
        real3 w[ORDER], dw[ORDER];
        bspline3(t - make_real3(gx, gy, gz), w, dw);
        real fx = 0, fy = 0, fz = 0;
#pragma unroll
        for (int ix = 0; ix < ORDER; ix++) {
            int x = gx + ix; x -= (x >= NX ? NX : 0);
#pragma unroll
            for (int iy = 0; iy < ORDER; iy++) {
                int y = gy + iy; y -= (y >= NY ? NY : 0);
                const int base = (x * NY + y) * NZ;
                const real ax = dw[ix].x * w[iy].y, ay = w[ix].x * dw[iy].y, az = w[ix].x * w[iy].y;
#pragma unroll
                for (int iz = 0; iz < ORDER; iz++) {
                    int z = gz + iz; z -= (z >= NZ ? NZ : 0);
                    const real v = grid[base + z];
                    fx += ax * w[iz].z * v;
                    fy += ay * w[iz].z * v;
                    fz += az * dw[iz].z * v;
                }
            }
        }
        // mesh to Cartesian coordinates
        fx *= NX; fy *= NY; fz *= NZ;
        const real Fx = -q * (fx * rx.x);
        const real Fy = -q * (fx * ry.x + fy * ry.y);
        const real Fz = -q * (fx * rz.x + fy * rz.y + fz * rz.z);
        forceBuffers[atom] += (mm_long) realToFixedPoint(Fx);
        forceBuffers[atom + PADDED_NUM_ATOMS] += (mm_long) realToFixedPoint(Fy);
        forceBuffers[atom + 2 * PADDED_NUM_ATOMS] += (mm_long) realToFixedPoint(Fz);
    }
}
)CL";

// |b(k)|^2 (Essmann et al. eq. 4.4), zeros replaced by the mean of their neighbours.
std::vector<double> bsplineModuli(int n) {
    // M_ORDER at the integers 1..ORDER-1
    std::vector<double> m(ORDER, 0.0);
    m[0] = 1.0;   // order 2 at 1
    for (int k = 3; k <= ORDER; k++) {
        std::vector<double> nm(ORDER, 0.0);
        for (int j = 0; j < k; j++) {   // value at integer j+1
            const double u = j + 1;
            const double a = (j >= 0 && j < k - 1) ? m[j] : 0.0;          // M_{k-1}(u)
            const double b = (j - 1 >= 0 && j - 1 < k - 1) ? m[j - 1] : 0.0;   // M_{k-1}(u-1)
            nm[j] = (u * a + (k - u) * b) / (k - 1);
        }
        m = nm;
    }
    std::vector<double> mod(n);
    for (int i = 0; i < n; i++) {
        double re = 0, im = 0;
        for (int j = 0; j < ORDER - 1; j++) {
            const double arg = 2.0 * M_PI * i * j / n;
            re += m[j] * std::cos(arg);
            im += m[j] * std::sin(arg);
        }
        mod[i] = re * re + im * im;
    }
    for (int i = 0; i < n; i++)
        if (mod[i] < 1e-7) mod[i] = 0.5 * (mod[(i - 1 + n) % n] + mod[(i + 1) % n]);
    return mod;
}

// Sorts (atom, mesh cell) pairs by cell.
class CellSortTrait : public ComputeSortImpl::SortTrait {
    int getDataSize() const override { return 8; }
    int getKeySize() const override { return 4; }
    const char* getDataType() const override { return "int2"; }
    const char* getKeyType() const override { return "int"; }
    const char* getMinKey() const override { return "(-2147483647 - 1)"; }
    const char* getMaxKey() const override { return "2147483647"; }
    const char* getMaxValue() const override { return "make_int2(2147483647, 2147483647)"; }
    const char* getSortKey() const override { return "value.y"; }
};

class OmmClNonbonded : public CalcNonbondedForceKernel {
public:
    OmmClNonbonded(const std::string& name, const Platform& platform, OpenCLContext& cl, const System& system)
        : CalcNonbondedForceKernel(name, platform), cl(cl), inner(new OpenCLCalcNonbondedForceKernel(name, platform, cl, system)) {}
    CalcNonbondedForceKernel& in() { return inner.getAs<CalcNonbondedForceKernel>(); }
    const CalcNonbondedForceKernel& in() const { return inner.getAs<CalcNonbondedForceKernel>(); }

    void initialize(const System& system, const NonbondedForce& force) override {
        in().initialize(system, force);
        const char* off = std::getenv("OPENMM_OPT_OPENCL");
        enabled = force.getNonbondedMethod() == NonbondedForce::PME && !(off && std::string(off) == "0");
        // on NVIDIA, OpenMM's own PME queue already overlaps PME with direct space
        const std::string vendor = cl.getDevice().getInfo<CL_DEVICE_VENDOR>();
        const OpenCLPlatform::PlatformData& pd = cl.getPlatformData();
        if (vendor.rfind("NVIDIA", 0) == 0 && !pd.disablePmeStream && !pd.useCpuPme) enabled = false;
        if (!enabled) return;
        // charges and offsets, for the self energy and the posq check
        for (int i = 0; i < force.getNumParticles(); i++) {
            double q, s, e; force.getParticleParameters(i, q, s, e); charge.push_back(q);
        }
        for (int k = 0; k < force.getNumParticleParameterOffsets(); k++) {
            std::string p; int i; double dq, ds, de;
            force.getParticleParameterOffset(k, p, i, dq, ds, de);
            if (dq != 0) offsets.push_back({p, i, dq});
        }
        in().getPMEParameters(alpha, nx, ny, nz);
        ContextSelector selector(cl);
        const bool dbl = cl.getUseDoublePrecision();
        const int elem = dbl ? sizeof(double) : sizeof(float);
        fixedGrid.initialize<int>(cl, 2 * nx * ny * nz, "ommFixedGrid");
        cl.clearBuffer(fixedGrid);
        grid1.initialize(cl, nx * ny * nz, 2 * elem, "ommGrid1");   // the FFT uses its input as workspace
        grid2.initialize(cl, nx * ny * nz, 2 * elem, "ommGrid2");
        for (int d = 0; d < 3; d++) {
            const std::vector<double> m = bsplineModuli(d == 0 ? nx : d == 1 ? ny : nz);
            ComputeArray& a = d == 0 ? modX : d == 1 ? modY : modZ;
            a.initialize(cl, m.size(), elem, "ommModuli");
            if (dbl) a.upload(m);
            else { std::vector<float> f(m.begin(), m.end()); a.upload(f); }
        }
        fft = cl.createFFT(nx, ny, nz, true);
        order.initialize<mm_int2>(cl, cl.getNumAtoms(), "ommCellOrder");
        nbx = (nx + BLOCK - 1) / BLOCK; nby = (ny + BLOCK - 1) / BLOCK; nbz = (nz + BLOCK - 1) / BLOCK;
        blockStart.initialize<int>(cl, nbx * nby * nbz + 1, "ommBlockStart");
        cl.addReorderListener(new Resort(*this));
        sort = cl.createSort(new CellSortTrait(), cl.getNumAtoms());

        std::map<std::string, std::string> defs;
        defs["ORDER"] = std::to_string(ORDER);
        defs["NX"] = std::to_string(nx); defs["NY"] = std::to_string(ny); defs["NZ"] = std::to_string(nz);
        defs["NUM_ATOMS"] = std::to_string(cl.getNumAtoms());
        defs["BLK"] = std::to_string(BLOCK);
        defs["NBY"] = std::to_string(nby); defs["NBZ"] = std::to_string(nbz);
        defs["NBLOCKS"] = std::to_string(nbx * nby * nbz);
        defs["PADDED_NUM_ATOMS"] = std::to_string(cl.getPaddedNumAtoms());
        defs["EPSILON_FACTOR"] = cl.doubleToString(std::sqrt(ONE_4PI_EPS0));
        defs["RECIP_EXP_FACTOR"] = cl.doubleToString(M_PI * M_PI / (alpha * alpha));
        ComputeProgram prog = cl.compileProgram(SOURCE, defs);
        kKeys = prog->createKernel("blockKeys");
        kBounds = prog->createKernel("blockBounds");
        kBounds->addArg(order); kBounds->addArg(blockStart);
        kKeys->addArg(cl.getPosq()); kKeys->addArg(order); for (int i = 0; i < 3; i++) kKeys->addArg();
        kSpread = prog->createKernel("spread");
        kFinish = prog->createKernel("finish");
        kConvolve = prog->createKernel("convolve");
        kInterp = prog->createKernel("interpolate");
        kSpread->addArg(cl.getPosq()); kSpread->addArg(fixedGrid); for (int i = 0; i < 3; i++) kSpread->addArg();
        kSpread->addArg(order); kSpread->addArg(blockStart);
        kFinish->addArg(fixedGrid); kFinish->addArg(grid1);
        kConvolve->addArg(grid2); kConvolve->addArg(cl.getEnergyBuffer());
        kConvolve->addArg(modX); kConvolve->addArg(modY); kConvolve->addArg(modZ);
        for (int i = 0; i < 4; i++) kConvolve->addArg();
        kInterp->addArg(cl.getPosq()); kInterp->addArg(cl.getLongForceBuffer()); kInterp->addArg(grid1);
        for (int i = 0; i < 3; i++) kInterp->addArg();
        kInterp->addArg(order);
    }

    double execute(ContextImpl& context, bool includeForces, bool includeEnergy, bool includeDirect, bool includeReciprocal) override {
        if (!enabled) return in().execute(context, includeForces, includeEnergy, includeDirect, includeReciprocal);
        double energy = in().execute(context, includeForces, includeEnergy, includeDirect, false);
        if (!includeReciprocal) return energy;
        ContextSelector selector(cl);
        updateCharges(context);
        if (!checked) checkPosqCharges();
        if (!enabled) return energy + in().execute(context, includeForces, includeEnergy, false, true);
        Vec3 a, b, c; cl.getPeriodicBoxVectors(a, b, c);
        const double det = a[0] * b[1] * c[2], s = 1.0 / det;
        const double r[3][3] = {{b[1] * c[2] * s, 0, 0}, {-b[0] * c[2] * s, a[0] * c[2] * s, 0},
                                {(b[0] * c[1] - b[1] * c[0]) * s, -a[0] * c[1] * s, a[0] * b[1] * s}};
        auto setBox = [&](ComputeKernel& k, int first) {
            for (int i = 0; i < 3; i++) {
                if (cl.getUseDoublePrecision()) k->setArg(first + i, mm_double4(r[i][0], r[i][1], r[i][2], 0));
                else k->setArg(first + i, mm_float4((float) r[i][0], (float) r[i][1], (float) r[i][2], 0));
            }
        };
        if (sinceSort++ % SORT_EVERY == 0) {   // any atom order is correct; sorting is for speed
            setBox(kKeys, 2);
            kKeys->execute(cl.getNumAtoms());
            sort->sort(order);
            kBounds->execute(cl.getNumAtoms());
        }
        setBox(kSpread, 2);
        kSpread->execute(nbx * nby * nbz * SPREAD_GROUP, SPREAD_GROUP);
        kFinish->execute(nx * ny * nz);
        fft->execFFT(grid1, grid2, true);
        setBox(kConvolve, 5);
        kConvolve->setArg(8, (int) includeEnergy);
        kConvolve->execute(nx * ny * (nz / 2 + 1));
        if (includeForces) {
            fft->execFFT(grid2, grid1, false);
            setBox(kInterp, 3);
            kInterp->execute(cl.getNumAtoms());
        }
        if (includeEnergy) {
            const double volume = a[0] * b[1] * c[2];
            energy += selfEnergy - ONE_4PI_EPS0 * M_PI * totalCharge * totalCharge / (2 * volume * alpha * alpha);
        }
        return energy;
    }

    void copyParametersToContext(ContextImpl& context, const NonbondedForce& force, int firstParticle, int lastParticle,
                                 int firstException, int lastException) override {
        in().copyParametersToContext(context, force, firstParticle, lastParticle, firstException, lastException);
        if (!enabled) return;
        for (int i = 0; i < force.getNumParticles(); i++) {
            double q, s, e; force.getParticleParameters(i, q, s, e); charge[i] = q;
        }
        offsets.clear();
        for (int k = 0; k < force.getNumParticleParameterOffsets(); k++) {
            std::string p; int i; double dq, ds, de;
            force.getParticleParameterOffset(k, p, i, dq, ds, de);
            if (dq != 0) offsets.push_back({p, i, dq});
        }
        haveCharges = false;
    }
    void getPMEParameters(double& a, int& x, int& y, int& z) const override { in().getPMEParameters(a, x, y, z); }
    void getLJPMEParameters(double& a, int& x, int& y, int& z) const override { in().getLJPMEParameters(a, x, y, z); }

private:
    struct Offset { std::string param; int atom; double dq; };

    // Self energy and total charge, recomputed when an offset's parameter changes.
    void updateCharges(ContextImpl& context) {
        std::vector<double> key;
        for (auto& o : offsets) key.push_back(context.getParameter(o.param));
        if (haveCharges && key == paramsKey) return;
        paramsKey = key; haveCharges = true;
        current = charge;
        for (size_t k = 0; k < offsets.size(); k++) current[offsets[k].atom] += key[k] * offsets[k].dq;
        double q2 = 0; totalCharge = 0;
        for (double q : current) { q2 += q * q; totalCharge += q; }
        selfEnergy = -ONE_4PI_EPS0 * alpha / std::sqrt(M_PI) * q2;
        checked = false;
    }

    // Use OpenMM's kernel if posq.w does not hold this force's charges.
    void checkPosqCharges() {
        checked = true;
        std::vector<mm_float4> pf; std::vector<mm_double4> pd;
        const std::vector<int>& order = cl.getAtomIndex();
        double worst = 0;
        if (cl.getUseDoublePrecision()) cl.getPosq().download(pd); else cl.getPosq().download(pf);
        for (int i = 0; i < cl.getNumAtoms(); i++) {
            const double w = cl.getUseDoublePrecision() ? pd[i].w : pf[i].w;
            worst = std::max(worst, std::fabs(w - current[order[i]]));
        }
        if (worst > 1e-5) enabled = false;
    }

    OpenCLContext& cl;
    Kernel inner;
    bool enabled = false, checked = false, haveCharges = false;
    double alpha = 0, selfEnergy = 0, totalCharge = 0;
    int nx = 0, ny = 0, nz = 0;
    std::vector<double> charge, current, paramsKey;
    std::vector<Offset> offsets;
    ComputeArray fixedGrid, grid1, grid2, modX, modY, modZ;
    FFT3D fft;
    ComputeKernel kKeys, kSpread, kFinish, kConvolve, kInterp;
    ComputeArray order, blockStart;
    ComputeKernel kBounds;
    int nbx = 0, nby = 0, nbz = 0;
    // After OpenMM reorders the atoms, sort again at the next evaluation.
    struct Resort : public ComputeContext::ReorderListener {
        OmmClNonbonded& k;
        explicit Resort(OmmClNonbonded& k) : k(k) {}
        void execute() override { k.sinceSort = 0; }
    };
    ComputeSort sort;
    long sinceSort = 0;
};

class OmmClFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        auto& data = *static_cast<OpenCLPlatform::PlatformData*>(context.getPlatformData());
        if (data.contexts.size() > 1)
            return new OpenCLParallelCalcNonbondedForceKernel(name, platform, data, context.getSystem());
        return new OmmClNonbonded(name, platform, *data.contexts[0], context.getSystem());
    }
};

}  // namespace

extern "C" OPENMM_EXPORT void registerPlatforms() {}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    for (int i = 0; i < Platform::getNumPlatforms(); i++) {
        Platform& p = Platform::getPlatform(i);
        if (p.getName() == "OpenCL") p.registerKernelFactory(CalcNonbondedForceKernel::Name(), new OmmClFactory());
    }
}
