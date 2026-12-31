// Step kernels: Langevin middle integration, centre-of-mass momentum removal, and the Nose-Hoover chain.
// Not a standalone header: included by OmmIntegrator.cuh inside namespace OmmPlugin.

constexpr int OMM_PBINS = 256;   // momentum bins: filled by ommIntegrate, summed by ommMomentumBins
// Writes an atom's new position to the native loop's position array (used instead of OpenMM's when StepArgs.x is set)
// and does the neighbour-list bookkeeping: an atom that moved past its half skin (ref.w) is queued for relisting, and a
// non-finite or far-moved atom is reset to its reference and the run marked blown. Returns the squared drift from the
// sort reference for the caller to reduce.
__device__ __forceinline__ float ommNatOut(const omm::StepArgs& A, int at, double x, double y, double z) {
    float3 pf = make_float3((float)x, (float)y, (float)z); float drift = 0.f;
    if (A.ref) {
        const float4 r0 = A.ref[at], r1 = A.sortRef[at];
        float dx = pf.x - r0.x, dy = pf.y - r0.y, dz = pf.z - r0.z;
        if (!(dx * dx + dy * dy + dz * dz < A.far2)) {
            omm::markBlown(A.blown, at, pf.x, pf.y, pf.z, r0.x, r0.y, r0.z);
            pf = make_float3(r0.x, r0.y, r0.z);
            dx = dy = dz = 0.f;
        }
        if (dx * dx + dy * dy + dz * dz > r0.w * r0.w) {
            const int k = atomicAdd(A.moved + 1, 1);
            if (k < A.ovCap) A.moved[2 + k] = at;
            else atomicOr(A.moved, 1);
        }
        const float ex = pf.x - r1.x, ey = pf.y - r1.y, ez = pf.z - r1.z; drift = ex * ex + ey * ey + ez * ez;
    }
    float4* q4 = A.posq + at; q4->x = pf.x; q4->y = pf.y; q4->z = pf.z;
    if (A.posqD) {
        double4* qd = A.posqD + at;
        if (pf.x == (float)x && pf.y == (float)y && pf.z == (float)z) {
            qd->x = x;
            qd->y = y;
            qd->z = z;
        } else {
            qd->x = pf.x;
            qd->y = pf.y;
            qd->z = pf.z;
        }
    }   // double copy; a blown atom gets the reference
    return drift;
}
// Warp reduction: the largest drift goes to driftBits, the summed momentum into the next step's bins.
__device__ __forceinline__ void ommNatReduce(
    const omm::StepArgs& A, float drift, double px, double py, double pz, int bin) {
    for (int o = 16; o; o >>= 1) {
        drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
        px += __shfl_xor_sync(0xffffffffu, px, o);
        py += __shfl_xor_sync(0xffffffffu, py, o);
        pz += __shfl_xor_sync(0xffffffffu, pz, o);
    }
    if ((threadIdx.x & 31) == 0) {
        if (drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
        double* q = A.Pnext + 4 * (bin & (omm::PBINS - 1));
        atomicAdd(q, px);
        atomicAdd(q + 1, py);
        atomicAdd(q + 2, pz);
    }
}
// Maps each atom to its internal (possibly reordered) index; run when OpenMM may have reordered its arrays.
__global__ void ommInternal(int n, const int* atomIndex, int* internal) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) internal[atomIndex[k]] = k;
}
// The System's CMMotionRemover inside a graph. On steps whose number (ctxStep + offset) is a multiple of freq, the
// centre-of-mass velocity is removed from every atom with mass, as OpenMM does. This kernel sums the momentum (warp
// shuffles, shared memory, then four atomics per block); ommIntegrate applies the removal. OpenMM removes it before the
// force evaluation, but forces do not read velocities, so the result is the same. mom[2] is double-buffered: one slot
// accumulates while the other is zeroed for the next removal.
__global__ void ommMomentum(int n, const double4* velm, double4* mom, const long long* ctxStep, int offset, int freq) {
    const long long t = *ctxStep + offset; if (t % freq) return;
    double4* m = mom + ((t / freq) & 1);
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double4 p = make_double4(0, 0, 0, 0);
    if (k < n) {
        const double4 v = velm[k];
        if (v.w != 0) {
            const double ms = 1 / v.w;
            p = make_double4(ms * v.x, ms * v.y, ms * v.z, ms);
        }
    }
    for (int o = 16; o; o >>= 1) {
        p.x += __shfl_xor_sync(0xffffffffu, p.x, o);
        p.y += __shfl_xor_sync(0xffffffffu, p.y, o);
        p.z += __shfl_xor_sync(0xffffffffu, p.z, o);
        p.w += __shfl_xor_sync(0xffffffffu, p.w, o);
    }
    __shared__ double4 w[8];
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = p;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < (int)(blockDim.x >> 5); j++) { p.x += w[j].x; p.y += w[j].y; p.z += w[j].z; p.w += w[j].w; }
        if (p.w != 0) { atomicAdd(&m->x, p.x); atomicAdd(&m->y, p.y); atomicAdd(&m->z, p.z); atomicAdd(&m->w, p.w); }
    }
}
// Sums and zeroes the bins ommIntegrate filled, storing the total for a step due a removal. use=false on a graph's first
// step: velocities may have been set since the last graph, so ommMomentum sums them directly and the bins are only
// emptied.
__global__ void ommMomentumBins(double4* bins, double4* mom, const long long* ctxStep, int offset, int freq, bool use) {
    __shared__ double4 w[OMM_PBINS / 32];
    double4 p = bins[threadIdx.x]; bins[threadIdx.x] = make_double4(0, 0, 0, 0);
    for (int o = 16; o; o >>= 1) {
        p.x += __shfl_xor_sync(0xffffffffu, p.x, o);
        p.y += __shfl_xor_sync(0xffffffffu, p.y, o);
        p.z += __shfl_xor_sync(0xffffffffu, p.z, o);
        p.w += __shfl_xor_sync(0xffffffffu, p.w, o);
    }
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = p;
    __syncthreads();
    const long long t = *ctxStep + offset;
    if (threadIdx.x == 0 && use && t % freq == 0) {
        for (int j = 1; j < OMM_PBINS / 32; j++) { p.x += w[j].x; p.y += w[j].y; p.z += w[j].z; p.w += w[j].w; }
        mom[(t / freq) & 1] = p;
    }
    // On a graph's first step ommMomentum accumulates into this slot, which may still hold a stale sum from steps taken
    // directly since the last removal, so clear it.
    if (threadIdx.x == 0 && !use && t % freq == 0) mom[(t / freq) & 1] = make_double4(0, 0, 0, 0);
}
// Advances the noise and context step counters past a run of steps (each step uses counter + its offset in the run).
__global__ void ommAdvance(unsigned long long* step, long long* ctxStep, int by) { *step += by; *ctxStep += by; }
// One LangevinMiddle step per unit (a water, an X-H star, or a lone atom), one unit per thread, on OpenMM's arrays:
// positions are posq + corr in mixed precision (posq alone in double), velocities velm.xyz, forces 64-bit fixed point
// (scaled by 2^-32).
template <typename P>
__global__ void ommIntegrate(int nunits, const omm::Cluster* units, const int* internal, P* posq, float4* corr,
    double4* velm, const long long* force, int padded, const double* invm, const unsigned long long* stepPtr,
    int stepOffset, double4* mom, const long long* ctxStep, int cmFreq, double4* bins, int phase = 0,
    const double* scalePtr = nullptr, double* keBins = nullptr, OmmNextIn N = OmmNextIn{},
    OmmSlotForces F = OmmSlotForces{}) {
    // phase 0: the whole Langevin step. Nose-Hoover uses two passes: phase 1 does the kick and velocity constraints,
    // stores the velocities and sums their kinetic energy into keBins (which ommChain turns into a scale); phase 2 does
    // the rest of the step, scaling velocities by *scalePtr in place of friction and noise.
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    // Centre-of-mass velocity to remove on steps due a CMMotionRemover removal.
    double3 vcm = make_double3(0, 0, 0);
    if (cmFreq) {
        const long long t = *ctxStep + stepOffset;
        if (t % cmFreq == 0) {
            const int which = (t / cmFreq) & 1; const double4 m = mom[which];
            if (m.w != 0) vcm = make_double3(m.x / m.w, m.y / m.w, m.z / m.w);
            if (u == 0) mom[which ^ 1] = make_double4(0, 0, 0, 0);
        }
    }
    // Launched with no units only to perform the momentum bookkeeping above.
    if (!nunits) return;
    // Lanes past the last unit compute unit 0 but store nothing, so the warp reductions below stay converged.
    const bool live = u < nunits;
    const omm::Cluster C = units[live ? u : 0];
    double3 x0[4], v0[4], xp[4], xu[4]; double w[4]; int k4[4];
    const unsigned long long st = *stepPtr + stepOffset + 1;
    const double scale = 1.0 / 4294967296.0;
    // Issue loads in rounds (unit, atom indices, atom state) rather than per atom behind a branch, so their latency
    // overlaps.
    int ia[4]; P pq[4]; double4 vm[4]; float4 cr[4]; long long fq[4][3];
#pragma unroll
    for (int a = 0; a < 4; a++) ia[a] = C.atom[a < C.na ? a : 0];
#pragma unroll
    for (int a = 0; a < 4; a++) { k4[a] = internal[ia[a]]; w[a] = invm[ia[a]]; }
#pragma unroll
    for (int a = 0; a < 4; a++) {
        const int k = k4[a];
        pq[a] = posq[k]; vm[a] = velm[k]; if (corr) cr[a] = corr[k];
        fq[a][0] = force[k]; fq[a][1] = force[k + padded]; fq[a][2] = force[k + 2 * padded];
    }
    // F: extra float forces from the nonbonded force's slots, added to the fixed-point forces (OmmSlotForces).
    // N: where to write positions for the next force evaluation (OmmNextIn).
    float4 fs[4];
#pragma unroll
    for (int a = 0; a < 4; a++) fs[a] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (F.fslot && phase != 2) {
        int sl[4];
#pragma unroll
        for (int a = 0; a < 4; a++) sl[a] = F.slotOf[ia[a]];
#pragma unroll
        for (int a = 0; a < 4; a++) fs[a] = F.fslot[sl[a]];
    }
    float4 nr[4], ns[4]; float drift = 0.f;
    if (N.out && phase != 1) {
#pragma unroll
        // ref.w holds the atom's half skin.
        for (int a = 0; a < 4; a++) { const int i = ia[a]; nr[a] = N.ref[i]; ns[a] = N.sortRef[i]; }
    }
#pragma unroll
    for (int a = 0; a < 4; a++) {
        if (a >= C.na) { w[a] = 0; x0[a] = v0[a] = make_double3(0, 0, 0); continue; }
        double3 x = make_double3(pq[a].x, pq[a].y, pq[a].z);
        if (corr) { x.x += cr[a].x; x.y += cr[a].y; x.z += cr[a].z; }
        x0[a] = x;
        double3 vv = make_double3(vm[a].x, vm[a].y, vm[a].z);
        if (w[a] != 0 && phase != 2) {
            vv.x -= vcm.x; vv.y -= vcm.y; vv.z -= vcm.z;
            vv.x += omm::IC.dt * (fq[a][0] * scale + fs[a].x) * w[a];
            vv.y += omm::IC.dt * (fq[a][1] * scale + fs[a].y) * w[a];
            vv.z += omm::IC.dt * (fq[a][2] * scale + fs[a].z) * w[a];
        }
        v0[a] = vv;
    }
    if (phase != 2) {
    if (C.water) omm::velocityConstraints<true, 3>(x0, v0, w);
    else if (C.nc == 1) omm::velocityConstraints<false, 1>(x0, v0, w);
    else if (C.nc == 2) omm::velocityConstraints<false, 2>(x0, v0, w);
    else if (C.nc == 3) omm::velocityConstraints<false, 3>(x0, v0, w);
    }
    if (phase == 1) {
        double e = 0;
#pragma unroll
        for (int a = 0; a < 4; a++) {
            if (a >= C.na || !live) continue;
            velm[k4[a]] = make_double4(v0[a].x, v0[a].y, v0[a].z, vm[a].w);
            if (w[a] != 0) e += 0.5 * (v0[a].x * v0[a].x + v0[a].y * v0[a].y + v0[a].z * v0[a].z) / w[a];
        }
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(keBins + ((u >> 5) & (OMM_PBINS - 1)), e);
        return;
    }
    const double oa = phase == 2 ? *scalePtr : omm::IC.a,
                 ob2 = phase == 2 ? 0.0 : omm::IC.kT * (1 - omm::IC.a * omm::IC.a);
    const double hdt = 0.5 * omm::IC.dt;
#pragma unroll
    for (int a = 0; a < 4; a++) {
        if (a >= C.na) continue;
        double3 p = x0[a], vv = v0[a];
        if (w[a] != 0) {
            p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
            const double3 gn = omm::gauss3(omm::IC.seed, C.atom[a], st);
            const double b = sqrt(ob2 * w[a]);
            vv.x = oa * vv.x + b * gn.x; vv.y = oa * vv.y + b * gn.y; vv.z = oa * vv.z + b * gn.z;
            p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
        }
        xp[a] = p; xu[a] = p; v0[a] = vv;
    }
    if (C.water) omm::settleLocal(C, x0, w, xp);
    else if (C.nc == 1) omm::shakeStar<1>(C, x0, w, xp);
    else if (C.nc == 2) omm::shakeStar<2>(C, x0, w, xp);
    else if (C.nc == 3) omm::shakeStar<3>(C, x0, w, xp);
    double4 pm = make_double4(0, 0, 0, 0);
#pragma unroll
    for (int a = 0; a < 4; a++) {
        if (a >= C.na || !live) continue;
        const int k = k4[a];
        double3 vv = v0[a];
        vv.x += (xp[a].x - xu[a].x) * omm::IC.inv_dt;
        vv.y += (xp[a].y - xu[a].y) * omm::IC.inv_dt;
        vv.z += (xp[a].z - xu[a].z) * omm::IC.inv_dt;
        P p = pq[a];   // keeps w (the charge)
        if (corr) {
            const float fx = (float)xp[a].x, fy = (float)xp[a].y, fz = (float)xp[a].z;
            p.x = fx; p.y = fy; p.z = fz;
            corr[k] = make_float4((float)(xp[a].x - fx), (float)(xp[a].y - fy), (float)(xp[a].z - fz), 0.f);
        } else { p.x = xp[a].x; p.y = xp[a].y; p.z = xp[a].z; }
        posq[k] = p;
        velm[k] = make_double4(vv.x, vv.y, vv.z, vm[a].w);
        if (N.out) {   // a non-finite or far-moved position is replaced by its reference and the run marked blown
            float3 e = make_float3((float)xp[a].x, (float)xp[a].y, (float)xp[a].z);
            const float4 r = nr[a];
            float dx = e.x - r.x, dy = e.y - r.y, dz = e.z - r.z;
            if (!(fabsf(e.x) < 1e6f && fabsf(e.y) < 1e6f && fabsf(e.z) < 1e6f) ||
                !(dx * dx + dy * dy + dz * dz < N.far2)) {
                omm::markBlown(N.blown, ia[a], e.x, e.y, e.z, r.x, r.y, r.z);
                e.x = r.x;
                e.y = r.y;
                e.z = r.z;
                dx = dy = dz = 0.f;
            }
            *(float3*)&N.out[ia[a]] = e;   // leaves w (the charge) untouched
            if (dx * dx + dy * dy + dz * dz > r.w * r.w) {
                const int m = atomicAdd(N.flags + 1, 1);
                if (m < N.cap) N.flags[2 + m] = ia[a];
                else atomicOr(N.flags, 1);
            }
            const float ex = e.x - ns[a].x, ey = e.y - ns[a].y, ez = e.z - ns[a].z;
            drift = fmaxf(drift, ex * ex + ey * ey + ez * ez);
        }
        if (w[a] != 0) {
            const double ms = 1 / w[a];
            pm.x += ms * vv.x;
            pm.y += ms * vv.y;
            pm.z += ms * vv.z;
            pm.w += ms;
        }
    }
    if (N.out) {
        for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
        if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(N.driftBits, __float_as_uint(sqrtf(drift)));
    }
    // Momentum after this step, for the next step's removal: each warp adds its sum into one of OMM_PBINS bins, which
    // avoids a separate pass over all velocities.
    if (bins) {
        for (int o = 16; o; o >>= 1) {
            pm.x += __shfl_xor_sync(0xffffffffu, pm.x, o);
            pm.y += __shfl_xor_sync(0xffffffffu, pm.y, o);
            pm.z += __shfl_xor_sync(0xffffffffu, pm.z, o);
            pm.w += __shfl_xor_sync(0xffffffffu, pm.w, o);
        }
        if ((threadIdx.x & 31) == 0) {
            double4* q = bins + ((u >> 5) & (OMM_PBINS - 1));
            atomicAdd(&q->x, pm.x);
            atomicAdd(&q->y, pm.y);
            atomicAdd(&q->z, pm.z);
            atomicAdd(&q->w, pm.w);
        }
    }
}
// OpenMM's propagateNoseHooverChain (noseHooverChain.cc) for a single chain over all atoms. Sums and zeroes keBins,
// advances the chain, and writes the velocity scale for this step. Arithmetic matches OpenMM's in double, with dt and
// the frequency rounded through float as OpenMM's kernel takes them.
struct OmmChainConsts { int len, mts, nys, ndof; double w[7], kT; float dt, freq; };
// exp(x) by its Taylor series for |x| <= 0.03, exact to double rounding. The chain's arguments are small and a single
// thread evaluates hundreds of them per step, so this is much cheaper than exp().
__device__ __forceinline__ double ommExpSmall(double x) {
    if (fabs(x) > 0.03) return exp(x);
    return 1 +
        x *
        (1 +
            x * (1.0 / 2) *
                (1 +
                    x * (1.0 / 3) *
                        (1 +
                            x * (1.0 / 4) *
                                (1 +
                                    x * (1.0 / 5) * (1 + x * (1.0 / 6) * (1 + x * (1.0 / 7) * (1 + x * (1.0 / 8))))))));
}
// L is the chain length as a template argument so the beads stay in registers.
template <int L>
__global__ void ommChain(OmmChainConsts K, double* keBins, double* chain /* x, y a bead */, double* scaleOut) {
    __shared__ double sh[OMM_PBINS / 32];
    double e = keBins[threadIdx.x]; keBins[threadIdx.x] = 0;
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = e;
    __syncthreads();
    if (threadIdx.x) return;
    double ke = 0; for (int k = 0; k < OMM_PBINS / 32; k++) ke += sh[k];
    if (ke < 1e-8) { *scaleOut = 1; return; }
    // Beads are kept in registers and masses as reciprocals.
    double mass[L], im[L], frc[L], X[L], Y[L], scale = 1;
#pragma unroll
    for (int b = 0; b < L; b++) {
        mass[b] = K.kT / ((double)K.freq * (double)K.freq);
        X[b] = chain[2 * b];
        Y[b] = chain[2 * b + 1];
    }
    mass[0] *= K.ndof;
#pragma unroll
    for (int b = 0; b < L; b++) im[b] = 1 / mass[b];
    const double KE2 = 2.0 * ke, tm = (double)K.dt / K.mts;
    frc[0] = (KE2 - K.ndof * K.kT) * im[0];
#pragma unroll
    for (int b = 0; b < L - 1; b++) frc[b + 1] = (mass[b] * Y[b] * Y[b] - K.kT) * im[b + 1];
    for (int m = 0; m < K.mts; m++)
        for (int y = 0; y < K.nys; y++) {
            const double wdt = K.w[y] * tm;
            Y[L - 1] += 0.5 * wdt * frc[L - 1];
#pragma unroll
            for (int b = L - 2; b >= 0; b--) {
                const double aa = ommExpSmall(-0.25 * wdt * Y[b + 1]);
                Y[b] = aa * (Y[b] * aa + 0.5 * wdt * frc[b]);
            }
            scale *= ommExpSmall(-wdt * Y[0]);
        #pragma unroll
    for (int b = 0; b < L; b++) X[b] += Y[b] * wdt;
            frc[0] = (scale * scale * KE2 - K.ndof * K.kT) * im[0];
        #pragma unroll
    for (int b = 0; b < L - 1; b++) {
                const double aa = ommExpSmall(-0.25 * wdt * Y[b + 1]);
                Y[b] = aa * (aa * Y[b] + 0.5 * wdt * frc[b]);
                frc[b + 1] = (mass[b] * Y[b] * Y[b] - K.kT) * im[b + 1];
            }
            Y[L - 1] += 0.5 * wdt * frc[L - 1];
        }
#pragma unroll
    for (int b = 0; b < L; b++) { chain[2 * b] = X[b]; chain[2 * b + 1] = Y[b]; }
    *scaleOut = scale;
}
