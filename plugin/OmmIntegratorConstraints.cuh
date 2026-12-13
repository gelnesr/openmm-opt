// Constraint components past a water or an X-H star, stepped whole: in one block (OmmBig) or across blocks (OmmGrid).
// (part of OmmIntegrator.cuh, included there inside namespace OmmPlugin after its includes: not a standalone header)

// ---- constraint components past a water or an X-H star (AllBonds, HAngles): the whole step of such a component in one
// block, every pass of its constraints inside the kernel behind a barrier and repeated until the worst constraint is
// within the tolerance: no host in the loop (OpenMM's CCMA reads its convergence back each iteration: its solver was
// most of an AllBonds step, DHFR 372 ns/day over omm's force). The scheme is the unit kernel's (ommIntegrate): the
// kick, the velocities' constraints, half a drift, the thermostat, half a drift, the positions' constraints, the
// velocities corrected by what the constraints moved. A pass is CCMA's (Eastman & Pande 2010): the constraints'
// residuals r, the solution K r - K the host's inverse of the coupling matrix S B M^-1 B^T S at the reference angles,
// its small elements dropped - and each atom moved by its constraints' solutions along their directions B (the
// positions' at the step's start). The positions' first pass is LINCS's projection, the later ones its correction for
// the rotation. A block is one SM, and an SM reads about a cache line of device memory a cycle - a load whose 32 lanes
// are 32 lines is 32 cycles. So (every vector in device memory, a record a constraint: 115,000 lines a pass, 1.1 ms a
// step on DHFR)
// - what a pass gathers - the atoms' corrections, the residuals, the constraints' corrections - is in the block's
//   shared memory, in float (corrections of 1e-3 nm to 1e-10: the positions and velocities they are added to stay
//   double);
// - what a pass reads of a constraint or an atom is an array a field, a warp's lanes side by side in it (thread t
//   has the constraints t, t + 1024, ...: 32 consecutive ones a warp);
// - K a warp's 32 rows at a time, element q of the 32 side by side (a line: the constraint's place and the value in 16
//   bits each), the rows padded to the longest of the 32 (the host numbers a component's constraints by their rows'
//   lengths: little padding) and to a multiple of 4, the 4 loaded together; an atom's constraints the same way (the
//   atoms numbered by how many they have, in the shared arrays - in the device's, they keep the system's order, as the
//   context's arrays have them: perm between the two);
// - where the constraints need their atoms' positions or velocities in double (the directions, the velocities along
//   them, the differences after the drift), the atoms put them in the shared memory first, over the three arrays.
struct OmmBig {
    int ncomp, maxA, maxC; float kScale;
    const int *aOff, *cOff /* a component's first atom and constraint (multiples of 32), */, *aCnt,
        *cCnt /* and their numbers */, *atom, *aiOff,
        *aiDeg /* a group of 32 atoms (shared order): its constraints' start, their number */,
        *aInc /* constraint << 1 | end */, *kOff, *kLen /* a group of 32 constraints */;
    const unsigned *kE;   // place | value << 16 (in kScale)
    const unsigned short *cA, *cB, *perm; const float *cS, *cInvD, *aWf /* shared order */; const double *cD, *aW;
    // the step's, a constraint: its direction (3 arrays), its last pass's solution, B.(v_a - v_b) before the
    // corrections, x_a - x_b before them (3 arrays)
    float *cBv, *cPrev; double *cRV, *cDU;
    size_t NC; double *X, *V;   // 3 an atom
    int* flag; int maxIt; float tol;
};
constexpr int OMM_BIGT = 1024;
template <typename P>
__global__ void __launch_bounds__(OMM_BIGT) ommBigStep(OmmBig G, const int* internal, P* posq, float4* corr,
    double4* velm, const long long* force, int padded, const unsigned long long* stepPtr, int stepOffset, double4* mom,
    const long long* ctxStep, int cmFreq, double4* bins, int phase = 0, const double* scalePtr = nullptr,
    double* keBins = nullptr, omm::StepArgs A = omm::StepArgs{}) {
    // (A.x: omm-md's loop's arrays, not OpenMM's - ommNatOut)
    // (phase: ommIntegrate's - 0 the whole Langevin step; Nose-Hoover's 1, to the velocities' constraints, their
    // kinetic energy into keBins for the chain, and 2, the rest from those velocities (kept in V, the positions in X,
    // the directions in cBv) scaled by *scalePtr)
    extern __shared__ double shd[];
    __shared__ float shm[OMM_BIGT / 32];
    // an atom's correction (3), a constraint's residual, a constraint's correction S sol B (3; one more, zero)
    float *u = (float*)shd, *r = u + 3 * G.maxA, *f = r + G.maxC;
    const int m = blockIdx.x, t = threadIdx.x, lane = t & 31, a0 = G.aOff[m], na = G.aCnt[m], c0 = G.cOff[m],
              nc = G.cCnt[m];
    double *X = G.X + 3 * (size_t)a0, *V = G.V + 3 * (size_t)a0;
    const double* W = G.aW + a0;
    const unsigned short* perm = G.perm + a0;
    const float* Wf = G.aWf + a0;
    const unsigned short *cA = G.cA + c0, *cB = G.cB + c0;
    const float *cS = G.cS + c0, *cInvD = G.cInvD + c0;
    const double* cD = G.cD + c0;
    float *bx = G.cBv + c0, *by = bx + G.NC, *bz = by + G.NC;
    double *cRV = G.cRV + c0, *dux = G.cDU + c0, *duy = dux + G.NC, *duz = duy + G.NC;
    auto blockMax = [&](float v) {
        for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) shm[t >> 5] = v;
        __syncthreads();
        float q = 0;
        for (int k = 0; k < OMM_BIGT / 32; k++) q = fmaxf(q, shm[k]);
        __syncthreads();
        return q;
    };
    auto zero = [&]() {
        for (int i = t; i < na; i += OMM_BIGT) u[3 * i] = u[3 * i + 1] = u[3 * i + 2] = 0;
        if (t < 3) f[3 * nc + t] = 0;
        __syncthreads();
    };
    double3 vcm = make_double3(0, 0, 0);
    if (cmFreq) {
        const long long ts = *ctxStep + stepOffset;
        if (ts % cmFreq == 0) {
            const double4 mm = mom[(ts / cmFreq) & 1];
            if (mm.w != 0) vcm = make_double3(mm.x / mm.w, mm.y / mm.w, mm.z / mm.w);
        }
    }
    const unsigned long long st = *stepPtr + stepOffset + 1;
    const double scale = 1.0 / 4294967296.0, hdt = 0.5 * omm::IC.dt;
    if (A.x) vcm = make_double3(A.Pprev[0] * A.invM, A.Pprev[1] * A.invM, A.Pprev[2] * A.invM);
    if (phase != 2) {
    // the atoms in: positions, the kick
    for (int i = t; i < na; i += OMM_BIGT) {
        const int at = G.atom[a0 + i], li = perm[i]; const double w = W[i]; double x, y, z, vx, vy, vz;
        if (A.x) {
            const double3 xx = A.x[at], vv = A.v[at];
            double4 fa;
            if (A.fD) fa = A.fD[at];
            else {
                const float4 q_ = A.f[at];
                fa = make_double4(q_.x, q_.y, q_.z, 0);
            }
            double fb[3];
            if (A.fslotD) {
                const double4 h = A.fslotD[A.slotOf[at]];
                fb[0] = h.x;
                fb[1] = h.y;
                fb[2] = h.z;
            } else {
                const float4 h = A.fslot[A.slotOf[at]];
                fb[0] = h.x;
                fb[1] = h.y;
                fb[2] = h.z;
            }
            x = xx.x; y = xx.y; z = xx.z; vx = vv.x; vy = vv.y; vz = vv.z;
            if (w != 0) {
                vx += omm::IC.dt * ((double)fa.x + fb[0]) * w - vcm.x;
                vy += omm::IC.dt * ((double)fa.y + fb[1]) * w - vcm.y;
                vz += omm::IC.dt * ((double)fa.z + fb[2]) * w - vcm.z;
            }
        } else {
        const int k = internal[at]; const P p = posq[k]; const double4 v = velm[k];
        x = p.x; y = p.y; z = p.z; if (corr) { const float4 c = corr[k]; x += c.x; y += c.y; z += c.z; }
        vx = v.x; vy = v.y; vz = v.z;
        if (w != 0) {
            vx += omm::IC.dt * (force[k] * scale) * w - vcm.x;
            vy += omm::IC.dt * (force[k + padded] * scale) * w - vcm.y;
            vz += omm::IC.dt * (force[k + 2 * padded] * scale) * w - vcm.z;
        }
        }
        X[3 * i] = x; X[3 * i + 1] = y; X[3 * i + 2] = z; V[3 * i] = vx; V[3 * i + 1] = vy; V[3 * i + 2] = vz;
        shd[3 * li] = x; shd[3 * li + 1] = y; shd[3 * li + 2] = z;
    }
    __syncthreads();
    // the constraints' directions, from the positions as they are (constrained)
    for (int c = t; c < nc; c += OMM_BIGT) {
        const int a = cA[c], b = cB[c];
        const double dx = shd[3 * a] - shd[3 * b], dy = shd[3 * a + 1] - shd[3 * b + 1],
                     dz = shd[3 * a + 2] - shd[3 * b + 2], ir = rsqrt(dx * dx + dy * dy + dz * dz);
        bx[c] = (float)(dx * ir); by[c] = (float)(dy * ir); bz[c] = (float)(dz * ir);
        dux[c] = dx * ir; duy[c] = dy * ir; duz[c] = dz * ir;   // (in double until the velocities along them are taken)
    }
    __syncthreads();
    for (int i = t; i < na; i += OMM_BIGT) {
        const int li = perm[i];
        shd[3 * li] = V[3 * i];
        shd[3 * li + 1] = V[3 * i + 1];
        shd[3 * li + 2] = V[3 * i + 2];
    }
    __syncthreads();
    for (int c = t; c < nc; c += OMM_BIGT) {
        const int a = cA[c], b = cB[c];
        cRV[c] = dux[c] * (shd[3 * a] - shd[3 * b]) + duy[c] * (shd[3 * a + 1] - shd[3 * b + 1]) +
            duz[c] * (shd[3 * a + 2] - shd[3 * b + 2]);
    }
    __syncthreads();
    zero();
    }
    // the residuals r in: each constraint's correction S (K r) B, then each atom moved by its constraints'. After a
    // solve's first pass, a little of the pass before is added (a second-order iteration: for K M within 0.22 of the
    // identity, as the later passes' factor says it is, 0.012 - measured: 0.012 a third of a pass less for the
    // velocities and a sixth for the positions, 0.02 and 0.03 no better than none, a longer or shorter step worse)
    auto pass = [&](bool first) {
        for (int c = t; c < nc; c += OMM_BIGT) {
            const int g = (c0 + c) >> 5, len = G.kLen[g]; const unsigned* E = G.kE + (size_t)G.kOff[g] + lane;
            float sol = 0;
            for (int q = 0; q < len; q += 4) {
                unsigned e[4];
#pragma unroll
                for (int k = 0; k < 4; k++) e[k] = E[(q + k) * 32];
#pragma unroll
                for (int k = 0; k < 4; k++) sol += (float)((int)e[k] >> 16) * r[e[k] & 0xffffu];
            }
            sol *= G.kScale; if (!first) sol += 0.012f * G.cPrev[c0 + c];
            G.cPrev[c0 + c] = sol; sol *= cS[c];
            f[3 * c] = sol * bx[c]; f[3 * c + 1] = sol * by[c]; f[3 * c + 2] = sol * bz[c];
        }
        __syncthreads();
        for (int i = t; i < na; i += OMM_BIGT) {
            const int g = (a0 + i) >> 5, dg = G.aiDeg[g]; const int* I = G.aInc + (size_t)G.aiOff[g] + lane;
            float dx = 0, dy = 0, dz = 0;
            for (int q = 0; q < dg; q++) {
                const int e = I[q * 32], c = e >> 1; const float sg = (e & 1) ? 1.f : -1.f;
                dx += sg * f[3 * c]; dy += sg * f[3 * c + 1]; dz += sg * f[3 * c + 2];
            }
            const float w = Wf[i]; u[3 * i] += w * dx; u[3 * i + 1] += w * dy; u[3 * i + 2] += w * dz;
        }
        __syncthreads();
    };
    // A tolerance under 1e-6: once the worst constraint is within 1e-5, the corrections so far are added to the double
    // they correct and start again from zero - a float correction's own rounding (6e-8 of it) was where a tolerance
    // of 1e-8 stopped converging
    const bool tight = G.tol < 1e-6f; bool failed = false, rebased = false;
    if (phase != 2) {
    // the velocities' constraints: B . (v_a - v_b) = 0, to the tolerance as a length over a step
    for (int it = 0;; it++) {
        float worst = 0;
        for (int c = t; c < nc; c += OMM_BIGT) {
            const int a = cA[c], b = cB[c];
            const double rv = cRV[c] +
                (double)(bx[c] * (u[3 * a] - u[3 * b]) + by[c] * (u[3 * a + 1] - u[3 * b + 1]) +
                    bz[c] * (u[3 * a + 2] - u[3 * b + 2]));
            r[c] = (float)(cS[c] * rv); worst = fmaxf(worst, (float)(fabs(rv) * omm::IC.dt) * cInvD[c]);
        }
        worst = blockMax(worst);
        if (worst < G.tol) break;
        if (it == G.maxIt) { failed = true; break; }
        if (tight && !rebased && worst < 1e-5f) {
            rebased = true;
            for (int i = t; i < na; i += OMM_BIGT) {
                const int li = perm[i];
                V[3 * i] += u[3 * li];
                V[3 * i + 1] += u[3 * li + 1];
                V[3 * i + 2] += u[3 * li + 2];
            }
            __syncthreads();
            for (int i = t; i < na; i += OMM_BIGT) {
                const int li = perm[i];
                shd[3 * li] = V[3 * i];
                shd[3 * li + 1] = V[3 * i + 1];
                shd[3 * li + 2] = V[3 * i + 2];
            }
            __syncthreads();
            for (int c = t; c < nc; c += OMM_BIGT) {
                const int a = cA[c], b = cB[c];
                cRV[c] = dux[c] * (shd[3 * a] - shd[3 * b]) + duy[c] * (shd[3 * a + 1] - shd[3 * b + 1]) +
                    duz[c] * (shd[3 * a + 2] - shd[3 * b + 2]);
            }
            __syncthreads();
            zero(); it--; continue;
        }
        pass(it == 0);
    }
    rebased = false;
    // the velocities corrected; half a drift, the thermostat, half a drift
    for (int i = t; i < na; i += OMM_BIGT) {
        const int li = perm[i];
        V[3 * i] += u[3 * li];
        V[3 * i + 1] += u[3 * li + 1];
        V[3 * i + 2] += u[3 * li + 2];
    }
    __syncthreads();
    }
    // (Nose-Hoover: the constrained velocities' kinetic energy to the chain; the rest of the step is phase 2's)
    if (phase == 1) {
        double e = 0;
        for (int i = t; i < na; i += OMM_BIGT) {
            const double w = W[i];
            if (w != 0)
                e += 0.5 * (V[3 * i] * V[3 * i] + V[3 * i + 1] * V[3 * i + 1] + V[3 * i + 2] * V[3 * i + 2]) / w;
        }
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (lane == 0) atomicAdd(keBins + ((m * 8 + (t >> 5)) & (OMM_PBINS - 1)), e);
        if (failed && t == 0) *G.flag = 1;
        return;
    }
    const double oa = phase == 2 ? *scalePtr : omm::IC.a,
                 ob2 = phase == 2 ? 0.0 : omm::IC.kT * (1 - omm::IC.a * omm::IC.a);
    for (int i = t; i < na; i += OMM_BIGT) {
        const int at = G.atom[a0 + i], li = perm[i]; const double w = W[i];
        double x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2], vx = V[3 * i], vy = V[3 * i + 1], vz = V[3 * i + 2];
        if (w != 0) {
            x += vx * hdt; y += vy * hdt; z += vz * hdt;
            const double3 gn = ob2 != 0 ? omm::gauss3(omm::IC.seed, at, st) : make_double3(0, 0, 0);
            const double b = sqrt(ob2 * w);
            vx = oa * vx + b * gn.x; vy = oa * vy + b * gn.y; vz = oa * vz + b * gn.z;
            x += vx * hdt; y += vy * hdt; z += vz * hdt;
        }
        X[3 * i] = x; X[3 * i + 1] = y; X[3 * i + 2] = z; V[3 * i] = vx; V[3 * i + 1] = vy; V[3 * i + 2] = vz;
        shd[3 * li] = x; shd[3 * li + 1] = y; shd[3 * li + 2] = z;
    }
    __syncthreads();
    for (int c = t; c < nc; c += OMM_BIGT) {
        const int a = cA[c], b = cB[c];
        dux[c] = shd[3 * a] - shd[3 * b];
        duy[c] = shd[3 * a + 1] - shd[3 * b + 1];
        duz[c] = shd[3 * a + 2] - shd[3 * b + 2];
    }
    __syncthreads();
    zero();
    // the positions' constraints
    for (int it = 0;; it++) {
        float worst = 0;
        for (int c = t; c < nc; c += OMM_BIGT) {
            const int a = cA[c], b = cB[c]; const double d = cD[c];
            const double dx = dux[c] + (double)(u[3 * a] - u[3 * b]),
                         dy = duy[c] + (double)(u[3 * a + 1] - u[3 * b + 1]),
                         dz = duz[c] + (double)(u[3 * a + 2] - u[3 * b + 2]);
            if (it == 0) { r[c] = (float)(cS[c] * (bx[c] * dx + by[c] * dy + bz[c] * dz - d)); worst = 1.f;
            } else {
                const double l2 = dx * dx + dy * dy + dz * dz, p2 = 2 * d * d - l2;
                r[c] = (float)(cS[c] * (d - (p2 > 0 ? sqrt(p2) : 0.0)));
                worst = fmaxf(worst, (float)fabs(sqrt(l2) - d) * cInvD[c]);
            }
        }
        worst = blockMax(worst);
        if (worst < G.tol) break;
        if (it == G.maxIt) { failed = true; break; }
        if (tight && !rebased && worst < 1e-5f) {   // (and the velocities take what the constraints moved so far)
            rebased = true;
            for (int i = t; i < na; i += OMM_BIGT) { const int li = perm[i];
#pragma unroll
                for (int k = 0; k < 3; k++) {
                    X[3 * i + k] += u[3 * li + k];
                    V[3 * i + k] += u[3 * li + k] * omm::IC.inv_dt;
                }
            }
            __syncthreads();
            for (int i = t; i < na; i += OMM_BIGT) {
                const int li = perm[i];
                shd[3 * li] = X[3 * i];
                shd[3 * li + 1] = X[3 * i + 1];
                shd[3 * li + 2] = X[3 * i + 2];
            }
            __syncthreads();
            for (int c = t; c < nc; c += OMM_BIGT) {
                const int a = cA[c], b = cB[c];
                dux[c] = shd[3 * a] - shd[3 * b];
                duy[c] = shd[3 * a + 1] - shd[3 * b + 1];
                duz[c] = shd[3 * a + 2] - shd[3 * b + 2];
            }
            __syncthreads();
            zero(); continue;
        }
        pass(it == 0);
    }
    if (failed && t == 0) *G.flag = 1;
    // out: the velocities corrected by what the constraints moved, the positions, the momentum for the next removal
    double4 pm = make_double4(0, 0, 0, 0); float drift = 0.f;
    for (int i = t; i < na; i += OMM_BIGT) {
        const int at = G.atom[a0 + i], li = perm[i]; const double w = W[i];
        const double x = X[3 * i] + u[3 * li], y = X[3 * i + 1] + u[3 * li + 1], z = X[3 * i + 2] + u[3 * li + 2];
        const double vx = V[3 * i] + u[3 * li] * omm::IC.inv_dt, vy = V[3 * i + 1] + u[3 * li + 1] * omm::IC.inv_dt,
                     vz = V[3 * i + 2] + u[3 * li + 2] * omm::IC.inv_dt;
        if (A.x) {
            A.x[at] = make_double3(x, y, z);
            A.v[at] = make_double3(vx, vy, vz);
            drift = fmaxf(drift, ommNatOut(A, at, x, y, z));
        } else {
            const int k = internal[at];
            P p = posq[k];
            if (corr) {
                const float fx = (float)x, fy = (float)y, fz = (float)z;
                p.x = fx;
                p.y = fy;
                p.z = fz;
                corr[k] = make_float4((float)(x - fx), (float)(y - fy), (float)(z - fz), 0.f);
            } else {
                p.x = x;
                p.y = y;
                p.z = z;
            }
            posq[k] = p;
            velm[k] = make_double4(vx, vy, vz, velm[k].w);
        }
        if (w != 0) { const double ms = 1 / w; pm.x += ms * vx; pm.y += ms * vy; pm.z += ms * vz; pm.w += ms; }
    }
    if (A.x) ommNatReduce(A, drift, pm.x, pm.y, pm.z, m * 8 + (t >> 5));
    if (bins) {
        for (int o = 16; o; o >>= 1) {
            pm.x += __shfl_xor_sync(0xffffffffu, pm.x, o);
            pm.y += __shfl_xor_sync(0xffffffffu, pm.y, o);
            pm.z += __shfl_xor_sync(0xffffffffu, pm.z, o);
            pm.w += __shfl_xor_sync(0xffffffffu, pm.w, o);
        }
        if (lane == 0) {
            double4* q = bins + ((m * 8 + (t >> 5)) & (OMM_PBINS - 1));
            atomicAdd(&q->x, pm.x);
            atomicAdd(&q->y, pm.y);
            atomicAdd(&q->z, pm.z);
            atomicAdd(&q->w, pm.w);
        }
    }
}
// ---- the same step for a component too large for a block's shared memory (a chain past ~370 residues under
// AllBonds), or asked for: each loop of the block kernel a kernel of its own over every SM, a kernel's end the barrier.
// The vectors are in device memory - gathers spread over a hundred SMs, not one - and kept a constraint, not an atom:
// its multiplier lam (the passes' solutions summed) and F = S lam B, an atom's correction w sum(+-F) gathered where it
// is wanted (in double: no float correction to fold back for a tight tolerance). A graph has no branch, so a solve is
// P residual-and-pass pairs, each kernel returning at once when the solve is done (done: set by the pass kernel that
// finds the worst residual within the tolerance; a kernel that only returns is 1.3 us - with 24 pairs a solve they were
// 110 us a step, more than the passes), then ommGridTail for a solve that needs more. P is what the solves need: one
// more than a typical step's, raised when the tail runs in more than a step in ten (execute).
struct OmmGrid {
    int NA, NC, D, P[2] /* a solve's residual-and-pass pairs in a graph (the velocities', the positions') */; float tol;
    const int *atom, *aInc /* [q * NA + atom]: constraint << 1 | end, -1 past its last */, *cA, *cB, *nbOff, *nbLen,
        *nbJ /* a group of 32 constraints: the constraints at its two atoms */, *kOff, *kLen, *kJ;
    const float *nbC /* +-w: x_a - x_b's correction is sum nbC F[nbJ] */, *kV, *cS, *cInvD; const double *cD, *aW;
    double *X, *V /* 3 an atom */, *B /* 3 arrays */, *rv, *du /* 3 arrays */, *lam, *F /* 3 a constraint */;
    float *r, *prev;
    int *worst /* [phase][pass]: the worst residual's bits */, *done /* [phase] */,
        *tail /* [phase]: the solves that ran past their pairs */, *flag;
};
constexpr int OMM_GRIDW = 64;
__device__ __forceinline__ double3 ommGridU(const OmmGrid& G, int i) {
    double x = 0, y = 0, z = 0;
    for (int q = 0; q < G.D; q++) {
        const int e = G.aInc[(size_t)q * G.NA + i];
        if (e < 0) continue;
        const int c = e >> 1;
        const double sg = (e & 1) ? 1.0 : -1.0;
        x += sg * G.F[3 * c];
        y += sg * G.F[3 * c + 1];
        z += sg * G.F[3 * c + 2];
    }
    const double w = G.aW[i]; return make_double3(w * x, w * y, w * z);
}
template <typename P>
__global__ void ommGridIn(OmmGrid G, const int* internal, const P* posq, const float4* corr, const double4* velm,
    const long long* force, int padded, const double4* mom, const long long* ctxStep, int stepOffset, int cmFreq,
    omm::StepArgs A = omm::StepArgs{}) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= G.NA) return;
    if (A.x) {   // (omm-md's loop's arrays)
        const int at = G.atom[i];
        const double w = G.aW[i];
        const double3 xx = A.x[at], vv = A.v[at];
        double4 fa;
        if (A.fD) fa = A.fD[at];
        else {
            const float4 q_ = A.f[at];
            fa = make_double4(q_.x, q_.y, q_.z, 0);
        }
        double fb[3];
        if (A.fslotD) {
            const double4 h = A.fslotD[A.slotOf[at]];
            fb[0] = h.x;
            fb[1] = h.y;
            fb[2] = h.z;
        } else {
            const float4 h = A.fslot[A.slotOf[at]];
            fb[0] = h.x;
            fb[1] = h.y;
            fb[2] = h.z;
        }
        double vx = vv.x, vy = vv.y, vz = vv.z;
        if (w != 0) {
            vx += omm::IC.dt * ((double)fa.x + fb[0]) * w - A.Pprev[0] * A.invM;
            vy += omm::IC.dt * ((double)fa.y + fb[1]) * w - A.Pprev[1] * A.invM;
            vz += omm::IC.dt * ((double)fa.z + fb[2]) * w - A.Pprev[2] * A.invM;
        }
        G.X[3 * i] = xx.x;
        G.X[3 * i + 1] = xx.y;
        G.X[3 * i + 2] = xx.z;
        G.V[3 * i] = vx;
        G.V[3 * i + 1] = vy;
        G.V[3 * i + 2] = vz;
        return;
    }
    double3 vcm = make_double3(0, 0, 0);
    if (cmFreq) {
        const long long ts = *ctxStep + stepOffset;
        if (ts % cmFreq == 0) {
            const double4 mm = mom[(ts / cmFreq) & 1];
            if (mm.w != 0) vcm = make_double3(mm.x / mm.w, mm.y / mm.w, mm.z / mm.w);
        }
    }
    const double scale = 1.0 / 4294967296.0;
    const int k = internal[G.atom[i]];
    const double w = G.aW[i];
    const P p = posq[k];
    const double4 v = velm[k];
    double x = p.x, y = p.y, z = p.z; if (corr) { const float4 c = corr[k]; x += c.x; y += c.y; z += c.z; }
    double vx = v.x, vy = v.y, vz = v.z;
    if (w != 0) {
        vx += omm::IC.dt * (force[k] * scale) * w - vcm.x;
        vy += omm::IC.dt * (force[k + padded] * scale) * w - vcm.y;
        vz += omm::IC.dt * (force[k + 2 * padded] * scale) * w - vcm.z;
    }
    G.X[3 * i] = x; G.X[3 * i + 1] = y; G.X[3 * i + 2] = z; G.V[3 * i] = vx; G.V[3 * i + 1] = vy; G.V[3 * i + 2] = vz;
}
// phase 0: the directions and the velocities along them; 1: x_a - x_b after the drift. Both: the multipliers from zero
__global__ void ommGridStart(OmmGrid G, int phase) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < OMM_GRIDW) G.worst[phase * OMM_GRIDW + c] = 0;
    if (c == 0) G.done[phase] = 0;
    if (c >= G.NC) return;
    const int a = G.cA[c], b = G.cB[c]; const size_t N = G.NC;
    const double dx = G.X[3 * a] - G.X[3 * b], dy = G.X[3 * a + 1] - G.X[3 * b + 1],
                 dz = G.X[3 * a + 2] - G.X[3 * b + 2];
    if (phase == 0) {
        const double ir = rsqrt(dx * dx + dy * dy + dz * dz), ex = dx * ir, ey = dy * ir, ez = dz * ir;
        G.B[c] = ex; G.B[N + c] = ey; G.B[2 * N + c] = ez;
        G.rv[c] = ex * (G.V[3 * a] - G.V[3 * b]) + ey * (G.V[3 * a + 1] - G.V[3 * b + 1]) +
            ez * (G.V[3 * a + 2] - G.V[3 * b + 2]);
    } else { G.du[c] = dx; G.du[N + c] = dy; G.du[2 * N + c] = dz; }
    G.lam[c] = 0; G.F[3 * c] = G.F[3 * c + 1] = G.F[3 * c + 2] = 0;
}
// the constraint's residual into r; its size against the tolerance
__device__ __forceinline__ float ommGridResOf(const OmmGrid& G, int phase, int pass, int c) {
    const int g = c >> 5, len = G.nbLen[g]; const size_t o = (size_t)G.nbOff[g] + (c & 31), N = G.NC;
    double ux = 0, uy = 0, uz = 0;   // what the constraints so far moved x_a - x_b (v_a - v_b) by
    for (int q = 0; q < len; q++) {
        const int j = G.nbJ[o + (size_t)q * 32];
        const double cf = G.nbC[o + (size_t)q * 32];
        ux += cf * G.F[3 * j];
        uy += cf * G.F[3 * j + 1];
        uz += cf * G.F[3 * j + 2];
    }
    const double S = G.cS[c];
    if (phase == 0) {
        const double rv = G.rv[c] + G.B[c] * ux + G.B[N + c] * uy + G.B[2 * N + c] * uz;
        G.r[c] = (float)(S * rv);
        return (float)(fabs(rv) * omm::IC.dt) * G.cInvD[c];
    }
    const double d = G.cD[c], dx = G.du[c] + ux, dy = G.du[N + c] + uy, dz = G.du[2 * N + c] + uz;
    if (pass == 0) { G.r[c] = (float)(S * (G.B[c] * dx + G.B[N + c] * dy + G.B[2 * N + c] * dz - d)); return 1.f; }
    const double l2 = dx * dx + dy * dy + dz * dz, p2 = 2 * d * d - l2;
    G.r[c] = (float)(S * (d - (p2 > 0 ? sqrt(p2) : 0.0)));
    return (float)fabs(sqrt(l2) - d) * G.cInvD[c];
}
// the constraint's solution K r, into its multiplier and F
__device__ __forceinline__ void ommGridPassOf(const OmmGrid& G, int pass, int c) {
    const int g = c >> 5, len = G.kLen[g]; const size_t o = (size_t)G.kOff[g] + (c & 31), N = G.NC;
    float sol = 0;
    for (int q = 0; q < len; q += 4) {
        int j[4]; float v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) { j[k] = G.kJ[o + (size_t)(q + k) * 32]; v[k] = G.kV[o + (size_t)(q + k) * 32]; }
#pragma unroll
        for (int k = 0; k < 4; k++) sol += v[k] * G.r[j[k]];
    }
    if (pass) sol += 0.012f * G.prev[c];   // (the second-order pass: ommBigStep's)
    G.prev[c] = sol;
    const double lam = G.lam[c] + sol, sl = G.cS[c] * lam; G.lam[c] = lam;
    G.F[3 * c] = sl * G.B[c]; G.F[3 * c + 1] = sl * G.B[N + c]; G.F[3 * c + 2] = sl * G.B[2 * N + c];
}
__global__ void ommGridRes(OmmGrid G, int phase, int pass) {
    if (G.done[phase]) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x; float worst = c < G.NC ? ommGridResOf(G, phase, pass, c) : 0.f;
    for (int o = 16; o; o >>= 1) worst = fmaxf(worst, __shfl_xor_sync(0xffffffffu, worst, o));
    if ((threadIdx.x & 31) == 0 && worst > 0) atomicMax(G.worst + phase * OMM_GRIDW + pass, __float_as_int(worst));
}
__global__ void ommGridPass(OmmGrid G, int phase, int pass) {
    if (G.done[phase]) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (__int_as_float(G.worst[phase * OMM_GRIDW + pass]) < G.tol) { if (c == 0) G.done[phase] = 1; return; }
    if (c < G.NC) ommGridPassOf(G, pass, c);
}
// after a solve's P pairs: done, or (a harder step than the pairs were captured for) the rest of the solve in this one
// block, pass after pass behind barriers - an SM's worth of gathers a pass, but no pass count a step can run out of
__global__ void __launch_bounds__(1024) ommGridTail(OmmGrid G, int phase) {
    __shared__ float shm[32];
    const int t = threadIdx.x, P = G.P[phase];
    const bool solved = G.done[phase] || __int_as_float(G.worst[phase * OMM_GRIDW + P]) < G.tol;
    __syncthreads();
    if (solved) { if (t == 0) G.done[phase] = 1; return; }
    if (t == 0) G.tail[phase]++;
    for (int pass = P;; pass++) {
        for (int c = t; c < G.NC; c += 1024) ommGridPassOf(G, pass, c);
        __syncthreads();
        float worst = 0; for (int c = t; c < G.NC; c += 1024) worst = fmaxf(worst, ommGridResOf(G, phase, pass + 1, c));
        for (int o = 16; o; o >>= 1) worst = fmaxf(worst, __shfl_xor_sync(0xffffffffu, worst, o));
        if ((t & 31) == 0) shm[t >> 5] = worst;
        __syncthreads(); worst = 0; for (int k = 0; k < 32; k++) worst = fmaxf(worst, shm[k]); __syncthreads();
        if (worst < G.tol) { if (t == 0) G.done[phase] = 1; break; }
        if (pass == P + 60) { if (t == 0) *G.flag = 1; break; }
    }
}
// Nose-Hoover: the velocities' constraints into V, their kinetic energy to the chain (ommGridMid then takes V as it is)
__global__ void ommGridKE(OmmGrid G, double* keBins) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; double e = 0;
    if (i < G.NA) {
        const double3 u = ommGridU(G, i);
        const double w = G.aW[i], vx = G.V[3 * i] + u.x, vy = G.V[3 * i + 1] + u.y, vz = G.V[3 * i + 2] + u.z;
        G.V[3 * i] = vx; G.V[3 * i + 1] = vy; G.V[3 * i + 2] = vz;
        if (w != 0) e = 0.5 * (vx * vx + vy * vy + vz * vz) / w;
    }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(keBins + ((blockIdx.x * 8 + (threadIdx.x >> 5) + 5) & (OMM_PBINS - 1)), e);
}
__global__ void ommGridMid(OmmGrid G, const unsigned long long* stepPtr, int stepOffset, const double* scalePtr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G.NA) return;
    const unsigned long long st = *stepPtr + stepOffset + 1; const double hdt = 0.5 * omm::IC.dt, w = G.aW[i];
    const double3 u = scalePtr ? make_double3(0, 0, 0) : ommGridU(G, i);   // (Nose-Hoover: ommGridKE added it)
    const double oa = scalePtr ? *scalePtr : omm::IC.a, ob2 = scalePtr ? 0.0 : omm::IC.kT * (1 - omm::IC.a * omm::IC.a);
    double x = G.X[3 * i], y = G.X[3 * i + 1], z = G.X[3 * i + 2], vx = G.V[3 * i] + u.x, vy = G.V[3 * i + 1] + u.y,
           vz = G.V[3 * i + 2] + u.z;
    if (w != 0) {
        x += vx * hdt; y += vy * hdt; z += vz * hdt;
        const double3 gn = ob2 != 0 ? omm::gauss3(omm::IC.seed, G.atom[i], st) : make_double3(0, 0, 0);
        const double b = sqrt(ob2 * w);
        vx = oa * vx + b * gn.x; vy = oa * vy + b * gn.y; vz = oa * vz + b * gn.z;
        x += vx * hdt; y += vy * hdt; z += vz * hdt;
    }
    G.X[3 * i] = x; G.X[3 * i + 1] = y; G.X[3 * i + 2] = z; G.V[3 * i] = vx; G.V[3 * i + 1] = vy; G.V[3 * i + 2] = vz;
}
template <typename P>
__global__ void ommGridOut(OmmGrid G, const int* internal, P* posq, float4* corr, double4* velm, double4* bins,
    omm::StepArgs A = omm::StepArgs{}) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; double4 pm = make_double4(0, 0, 0, 0); float drift = 0.f;
    if (i < G.NA) {
        const int at = G.atom[i]; const double w = G.aW[i]; const double3 u = ommGridU(G, i);
        const double x = G.X[3 * i] + u.x, y = G.X[3 * i + 1] + u.y, z = G.X[3 * i + 2] + u.z;
        const double vx = G.V[3 * i] + u.x * omm::IC.inv_dt, vy = G.V[3 * i + 1] + u.y * omm::IC.inv_dt,
                     vz = G.V[3 * i + 2] + u.z * omm::IC.inv_dt;
        if (A.x) {
            A.x[at] = make_double3(x, y, z);
            A.v[at] = make_double3(vx, vy, vz);
            drift = ommNatOut(A, at, x, y, z);
        } else {
            const int k = internal[at];
            P p = posq[k];
            if (corr) {
                const float fx = (float)x, fy = (float)y, fz = (float)z;
                p.x = fx;
                p.y = fy;
                p.z = fz;
                corr[k] = make_float4((float)(x - fx), (float)(y - fy), (float)(z - fz), 0.f);
            } else {
                p.x = x;
                p.y = y;
                p.z = z;
            }
            posq[k] = p;
            velm[k] = make_double4(vx, vy, vz, velm[k].w);
        }
        if (w != 0) { const double ms = 1 / w; pm.x = ms * vx; pm.y = ms * vy; pm.z = ms * vz; pm.w = ms; }
    }
    if (A.x) ommNatReduce(A, drift, pm.x, pm.y, pm.z, blockIdx.x * 8 + (threadIdx.x >> 5) + 3);
    if (bins) {
        for (int o = 16; o; o >>= 1) {
            pm.x += __shfl_xor_sync(0xffffffffu, pm.x, o);
            pm.y += __shfl_xor_sync(0xffffffffu, pm.y, o);
            pm.z += __shfl_xor_sync(0xffffffffu, pm.z, o);
            pm.w += __shfl_xor_sync(0xffffffffu, pm.w, o);
        }
        if ((threadIdx.x & 31) == 0) {
            double4* q = bins + ((blockIdx.x * 8 + (threadIdx.x >> 5) + 3) & (OMM_PBINS - 1));
            atomicAdd(&q->x, pm.x);
            atomicAdd(&q->y, pm.y);
            atomicAdd(&q->z, pm.z);
            atomicAdd(&q->w, pm.w);
        }
    }
}
// the kinetic energy from the half-step velocities (as OpenMM reports its LangevinMiddleIntegrator's)
__global__ void ommKinetic(int n, const double4* velm, double* ke) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (k < n) { const double4 v = velm[k]; if (v.w != 0) e = 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z) / v.w; }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(ke, e);
}

