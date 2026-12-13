// The kernels of omm-md's loop inside the graphs: state in and out, virtual sites, centroid groups, RMSD, CMAP,
// custom pair parameters, barostat acceptance.
// (part of OmmIntegrator.cuh, included there inside namespace OmmPlugin after its includes: not a standalone header)

// ---- omm-md's loop inside the graphs (the kernel's Native): its state from OpenMM's arrays at a call's start, back at
// its end in: every atom's position (posq + its correction) and velocity into the loop's own arrays, system order; the
// engine's float position; the momentum into the bins the first step's gather sums (the centre-of-mass removal)
template <class P>
__global__ void ommNativeIn(int n, const int* internal, const P* posq, const float4* corr, const double4* velm,
    double3* x, double3* v, float4* out, double* Pbins, int* blown, double4* outD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double px = 0, py = 0, pz = 0;
    if (i < n) {
        const int k = internal[i]; const P p = posq[k]; const double4 u = velm[k];
        double3 r = make_double3((double)p.x, (double)p.y, (double)p.z);
        if (corr) {
            const float4 c = corr[k];
            r.x += c.x;
            r.y += c.y;
            r.z += c.z;
        }
        x[i] = r; v[i] = make_double3(u.x, u.y, u.z);
        float3 e = make_float3((float)r.x, (float)r.y, (float)r.z);
        if (!(fabsf(e.x) < 1e6f && fabsf(e.y) < 1e6f && fabsf(e.z) < 1e6f)) {
            omm::markBlown(blown, i, e.x, e.y, e.z, 0.f, 0.f, 0.f);
            e = make_float3(0.f, 0.f, 0.f);
        }
        *(float3*)&out[i] = e;   // (its w, the charge, as it is)
        if (outD) {
            double4* d = outD + i;
            const bool good = e.x == (float)r.x && e.y == (float)r.y && e.z == (float)r.z;
            d->x = good ? r.x : 0.0;
            d->y = good ? r.y : 0.0;
            d->z = good ? r.z : 0.0;
        }
        if (u.w != 0) { const double m = 1 / u.w; px = m * u.x; py = m * u.y; pz = m * u.z; }
    }
    for (int o = 16; o; o >>= 1) {
        px += __shfl_xor_sync(0xffffffffu, px, o);
        py += __shfl_xor_sync(0xffffffffu, py, o);
        pz += __shfl_xor_sync(0xffffffffu, pz, o);
    }
    if ((threadIdx.x & 31) == 0) {
        double* q = Pbins + 4 * ((i >> 5) & (omm::PBINS - 1));
        atomicAdd(q, px);
        atomicAdd(q + 1, py);
        atomicAdd(q + 2, pz);
    }
}
__global__ void ommNativeOut(int n, const int* internal, const double3* x, const double3* v, float4* posq, float4* corr,
    double4* velm, double4* posD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const int k = internal[i]; const double3 r = x[i], u = v[i];
    if (posD) {
        double4* d = posD + k;
        d->x = r.x;
        d->y = r.y;
        d->z = r.z;
        double4* w = velm + k;
        w->x = u.x;
        w->y = u.y;
        w->z = u.z;
        return;
    }   // (a double context's arrays: positions in double, no correction)
    const float fx = (float)r.x, fy = (float)r.y, fz = (float)r.z;
    *(float3*)&posq[k] = make_float3(fx, fy, fz);
    corr[k] = make_float4((float)(r.x - fx), (float)(r.y - fy), (float)(r.z - fz), 0.f);
    double4* w = velm + k; w->x = u.x; w->y = u.y; w->z = u.z;
}
// virtual sites in omm-md's loop (OpenMM's TwoParticleAverageSite, ThreeParticleAverageSite, OutOfPlaneSite: kind 2, 3,
// 4): a site is no unit of the step kernel's. Before it, a site's force - the loop's and the engine's slot's - goes to
// its atoms (OpenMM's distribution); after it, the site is placed from their new positions, in double, and takes the
// list's bookkeeping the step kernel gives an atom (its drift from the list's references, an overflow atom or a relist)
struct OmmSite { int site, kind, p[3]; double w[3]; };
template <class F4>
__global__ void ommSiteForces(int ns, const OmmSite* __restrict__ sites, const double3* __restrict__ x, F4* f,
    const float4* __restrict__ fslot, const int* __restrict__ slotOf, const double4* __restrict__ fslotD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ns) return;
    const OmmSite T = sites[i]; const F4 a = f[T.site]; double F[3]; typedef decltype(f->x) FT;
    if (fslotD) {
        const double4 h = fslotD[slotOf[T.site]];
        F[0] = (double)a.x + h.x;
        F[1] = (double)a.y + h.y;
        F[2] = (double)a.z + h.z;
    } else {
        const float4 h = fslot[slotOf[T.site]];
        F[0] = (double)a.x + h.x;
        F[1] = (double)a.y + h.y;
        F[2] = (double)a.z + h.z;
    }
    auto add = [&](int atom, double fx, double fy, double fz) {
        FT* q = &f[atom].x;
        atomicAdd(q, (FT)fx);
        atomicAdd(q + 1, (FT)fy);
        atomicAdd(q + 2, (FT)fz);
    };
    if (T.kind == 2) {
        add(T.p[0], T.w[0] * F[0], T.w[0] * F[1], T.w[0] * F[2]);
        add(T.p[1], T.w[1] * F[0], T.w[1] * F[1], T.w[1] * F[2]);
        return;
    }
    if (T.kind == 3) { for (int k = 0; k < 3; k++) add(T.p[k], T.w[k] * F[0], T.w[k] * F[1], T.w[k] * F[2]); return; }
    // (out of plane: p1 + w12 v12 + w13 v13 + wc v12 x v13 - atom 2 takes w12 F + wc v13 x F, atom 3 w13 F + wc F x
    // v12, atom 1 the rest)
    const double3 p1 = x[T.p[0]], p2 = x[T.p[1]], p3 = x[T.p[2]]; const double w12 = T.w[0], w13 = T.w[1], wc = T.w[2];
    const double a12[3] = {p2.x - p1.x, p2.y - p1.y, p2.z - p1.z}, a13[3] = {p3.x - p1.x, p3.y - p1.y, p3.z - p1.z};
    const double f2[3] = {w12 * F[0] + wc * (a13[1] * F[2] - a13[2] * F[1]),
        w12 * F[1] + wc * (a13[2] * F[0] - a13[0] * F[2]), w12 * F[2] + wc * (a13[0] * F[1] - a13[1] * F[0])};
    const double f3[3] = {w13 * F[0] + wc * (F[1] * a12[2] - F[2] * a12[1]),
        w13 * F[1] + wc * (F[2] * a12[0] - F[0] * a12[2]), w13 * F[2] + wc * (F[0] * a12[1] - F[1] * a12[0])};
    add(T.p[1], f2[0], f2[1], f2[2]);
    add(T.p[2], f3[0], f3[1], f3[2]);
    add(T.p[0], F[0] - f2[0] - f3[0], F[1] - f2[1] - f3[1], F[2] - f2[2] - f3[2]);
}
// stepUnits' lanes' slots: lane t is units[t >> 2].atom[t & 3] (StepArgs::laneSlot)
__global__ void ommLaneSlots(int n4, const omm::Unit* units, const int* inv, int* laneSlot) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x; if (t < n4) laneSlot[t] = inv[units[t >> 2].atom[t & 3]];
}
__global__ void ommSitePlace(int ns, const OmmSite* __restrict__ sites, omm::StepArgs A) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; float drift = 0.f;
    if (i < ns) {
        const OmmSite T = sites[i];
        const double3 p1 = A.x[T.p[0]], p2 = A.x[T.p[1]], p3 = A.x[T.p[T.kind > 2 ? 2 : 0]];
        double3 p;
        if (T.kind == 2)
            p = make_double3(
                T.w[0] * p1.x + T.w[1] * p2.x, T.w[0] * p1.y + T.w[1] * p2.y, T.w[0] * p1.z + T.w[1] * p2.z);
        else if (T.kind == 3)
            p = make_double3(T.w[0] * p1.x + T.w[1] * p2.x + T.w[2] * p3.x,
                T.w[0] * p1.y + T.w[1] * p2.y + T.w[2] * p3.y, T.w[0] * p1.z + T.w[1] * p2.z + T.w[2] * p3.z);
        else {
            const double a[3] = {p2.x - p1.x, p2.y - p1.y, p2.z - p1.z}, b[3] = {p3.x - p1.x, p3.y - p1.y, p3.z - p1.z};
            p = make_double3(p1.x + T.w[0] * a[0] + T.w[1] * b[0] + T.w[2] * (a[1] * b[2] - a[2] * b[1]),
                p1.y + T.w[0] * a[1] + T.w[1] * b[1] + T.w[2] * (a[2] * b[0] - a[0] * b[2]),
                p1.z + T.w[0] * a[2] + T.w[1] * b[2] + T.w[2] * (a[0] * b[1] - a[1] * b[0]));
        }
        A.x[T.site] = p; drift = ommNatOut(A, T.site, p.x, p.y, p.z);
    }
    for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
    if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
}
// OpenMM's LocalCoordinatesSite (up to four atoms): O, X, Y weighted sums of the atoms; ex = X / |X|, ez = X x Y / |X x
// Y|, ey = ez x ex; the site O + lx ex + ly ey + lz ez. Its force F to the atoms (the site's virtual work): with A = lx
// F + ly F x ez and B = lz F + ly ex x F, C = (B - ez (ez.B)) / |X x Y|: the gradient by X is (A - ex (ex.A)) / |X| + Y
// x C, by Y is C x X, by O is F - each atom its weights' share
struct OmmLocalSite { int site, np, p[4]; double wo[4], wx[4], wy[4], l[3]; };
struct OmmLocalFrame { double O[3], X[3], Y[3], ex[3], ey[3], ez[3], nX, nZ; };
__device__ __forceinline__ void omm3cross(const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}
__device__ __forceinline__ OmmLocalFrame ommLocalFrame(const OmmLocalSite& T, const double3* x) {
    OmmLocalFrame R{};
    for (int k = 0; k < T.np; k++) {
        const double3 q = x[T.p[k]];
        const double v[3] = {q.x, q.y, q.z};
        for (int d = 0; d < 3; d++) {
            R.O[d] += T.wo[k] * v[d];
            R.X[d] += T.wx[k] * v[d];
            R.Y[d] += T.wy[k] * v[d];
        }
    }
    double Z[3]; omm3cross(R.X, R.Y, Z);
    R.nX = sqrt(R.X[0] * R.X[0] + R.X[1] * R.X[1] + R.X[2] * R.X[2]);
    R.nZ = sqrt(Z[0] * Z[0] + Z[1] * Z[1] + Z[2] * Z[2]);
    const double ix = R.nX > 0 ? 1 / R.nX : 0, iz = R.nZ > 0 ? 1 / R.nZ : 0;
    for (int d = 0; d < 3; d++) { R.ex[d] = R.X[d] * ix; R.ez[d] = Z[d] * iz; }
    omm3cross(R.ez, R.ex, R.ey);
    return R;
}
template <class F4>
__global__ void ommLocalForces(int ns, const OmmLocalSite* __restrict__ sites, const double3* __restrict__ x, F4* f,
    const float4* __restrict__ fslot, const int* __restrict__ slotOf, const double4* __restrict__ fslotD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ns) return;
    const OmmLocalSite T = sites[i]; const F4 a = f[T.site]; double F[3]; typedef decltype(f->x) FT;
    if (fslotD) {
        const double4 h = fslotD[slotOf[T.site]];
        F[0] = (double)a.x + h.x;
        F[1] = (double)a.y + h.y;
        F[2] = (double)a.z + h.z;
    } else {
        const float4 h = fslot[slotOf[T.site]];
        F[0] = (double)a.x + h.x;
        F[1] = (double)a.y + h.y;
        F[2] = (double)a.z + h.z;
    }
    const OmmLocalFrame R = ommLocalFrame(T, x);
    double Fz[3], xF[3], A[3], B[3], C[3], GX[3], GY[3], YC[3];
    omm3cross(F, R.ez, Fz); omm3cross(R.ex, F, xF);
    for (int d = 0; d < 3; d++) { A[d] = T.l[0] * F[d] + T.l[1] * Fz[d]; B[d] = T.l[2] * F[d] + T.l[1] * xF[d]; }
    const double eA = R.ex[0] * A[0] + R.ex[1] * A[1] + R.ex[2] * A[2],
                 eB = R.ez[0] * B[0] + R.ez[1] * B[1] + R.ez[2] * B[2];
    const double ix = R.nX > 0 ? 1 / R.nX : 0, iz = R.nZ > 0 ? 1 / R.nZ : 0;
    for (int d = 0; d < 3; d++) C[d] = (B[d] - R.ez[d] * eB) * iz;
    omm3cross(R.Y, C, YC); omm3cross(C, R.X, GY);
    for (int d = 0; d < 3; d++) GX[d] = (A[d] - R.ex[d] * eA) * ix + YC[d];
    for (int k = 0; k < T.np; k++) {
        FT* q = &f[T.p[k]].x;
        for (int d = 0; d < 3; d++) atomicAdd(q + d, (FT)(T.wo[k] * F[d] + T.wx[k] * GX[d] + T.wy[k] * GY[d]));
    }
}
__global__ void ommLocalPlace(int ns, const OmmLocalSite* __restrict__ sites, omm::StepArgs A) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; float drift = 0.f;
    if (i < ns) {
        const OmmLocalSite T = sites[i]; const OmmLocalFrame R = ommLocalFrame(T, A.x); double p[3];
        for (int d = 0; d < 3; d++) p[d] = R.O[d] + T.l[0] * R.ex[d] + T.l[1] * R.ey[d] + T.l[2] * R.ez[d];
        A.x[T.site] = make_double3(p[0], p[1], p[2]); drift = ommNatOut(A, T.site, p[0], p[1], p[2]);
    }
    for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
    if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
}
// OpenMM's SymmetrySite: the site R p + t of one atom - in the box's fractional coordinates where it says so (the box
// the step kernel's, IC: its diagonal and b_x, c_x, c_y). Its force to the atom by the transpose: R^T F, or with the
// box B^-T R^T B^T F
struct OmmSymSite { int site, p, box, pad; double R[9], t[3]; };
template <class F4>
__global__ void ommSymForces(int ns, const OmmSymSite* __restrict__ sites, F4* f, const float4* __restrict__ fslot,
    const int* __restrict__ slotOf, const double4* __restrict__ fslotD = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ns) return;
    const OmmSymSite T = sites[i]; const F4 a = f[T.site]; double F[3], u[3], v[3], g[3]; typedef decltype(f->x) FT;
    if (fslotD) {
        const double4 h = fslotD[slotOf[T.site]];
        F[0] = (double)a.x + h.x;
        F[1] = (double)a.y + h.y;
        F[2] = (double)a.z + h.z;
    } else {
        const float4 h = fslot[slotOf[T.site]];
        F[0] = (double)a.x + h.x;
        F[1] = (double)a.y + h.y;
        F[2] = (double)a.z + h.z;
    }
    const double ax = omm::IC.L[0], by = omm::IC.L[1], cz = omm::IC.L[2], bx = omm::IC.off[0], cx = omm::IC.off[1],
                 cy = omm::IC.off[2];
    if (T.box) {
        u[0] = ax * F[0];
        u[1] = bx * F[0] + by * F[1];
        u[2] = cx * F[0] + cy * F[1] + cz * F[2];
    } else {
        u[0] = F[0];
        u[1] = F[1];
        u[2] = F[2];
    }
    for (int d = 0; d < 3; d++) v[d] = T.R[d] * u[0] + T.R[3 + d] * u[1] + T.R[6 + d] * u[2];   // R^T u
    if (T.box) {
        g[0] = v[0] / ax;
        g[1] = (v[1] - bx * g[0]) / by;
        g[2] = (v[2] - cx * g[0] - cy * g[1]) / cz;
    } else {
        g[0] = v[0];
        g[1] = v[1];
        g[2] = v[2];
    }
    FT* q = &f[T.p].x; atomicAdd(q, (FT)g[0]); atomicAdd(q + 1, (FT)g[1]); atomicAdd(q + 2, (FT)g[2]);
}
__global__ void ommSymPlace(int ns, const OmmSymSite* __restrict__ sites, omm::StepArgs A) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; float drift = 0.f;
    if (i < ns) {
        const OmmSymSite T = sites[i]; const double3 q = A.x[T.p]; double r[3] = {q.x, q.y, q.z}, o[3];
        const double ax = omm::IC.L[0], by = omm::IC.L[1], cz = omm::IC.L[2], bx = omm::IC.off[0], cx = omm::IC.off[1],
                     cy = omm::IC.off[2];
        if (T.box) {
            const double fz = r[2] / cz, fy = (r[1] - fz * cy) / by, fx = (r[0] - fy * bx - fz * cx) / ax;
            r[0] = fx;
            r[1] = fy;
            r[2] = fz;
        }
        for (int d = 0; d < 3; d++) o[d] = T.R[3 * d] * r[0] + T.R[3 * d + 1] * r[1] + T.R[3 * d + 2] * r[2] + T.t[d];
        if (T.box) {
            const double fx = o[0], fy = o[1], fz = o[2];
            o[0] = fx * ax + fy * bx + fz * cx;
            o[1] = fy * by + fz * cy;
            o[2] = fz * cz;
        }
        A.x[T.site] = make_double3(o[0], o[1], o[2]); drift = ommNatOut(A, T.site, o[0], o[1], o[2]);
    }
    for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
    if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
}
// CustomCentroidBondForce in omm-md's loop: the groups' centres (each atom's normalised weight; the entries group by
// group, a warp's runs of one group summed in the warp - ommBaroCentresSorted's way), the bonds' expression over the
// centres as a CustomCompoundBondForce's over atoms (the same kernel, the centres its positions), and each group's
// force back to its atoms by their weights
template <typename P>
__global__ void ommGroupCentres(int nE, const P* __restrict__ x, const int* __restrict__ eAtom,
    const int* __restrict__ eGroup, const double* __restrict__ eW, double* sum) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    int m = -1; double px = 0, py = 0, pz = 0;
    if (i < nE) {
        m = eGroup[i];
        const P p = x[eAtom[i]];
        const double w = eW[i];
        px = w * p.x;
        py = w * p.y;
        pz = w * p.z;
    }
    for (int o = 1; o < 32; o <<= 1) {
        const double tx = __shfl_up_sync(0xffffffffu, px, o), ty = __shfl_up_sync(0xffffffffu, py, o),
                     tz = __shfl_up_sync(0xffffffffu, pz, o);
        if (lane >= o) { px += tx; py += ty; pz += tz; }
    }
    const int before = __shfl_up_sync(0xffffffffu, m, 1), after = __shfl_down_sync(0xffffffffu, m, 1);
    const unsigned starts = __ballot_sync(0xffffffffu, lane == 0 || before != m);
    const int first = 31 - __clz(starts & (0xffffffffu >> (31 - lane)));
    double bx = __shfl_sync(0xffffffffu, px, first > 0 ? first - 1 : 0),
           by = __shfl_sync(0xffffffffu, py, first > 0 ? first - 1 : 0),
           bz = __shfl_sync(0xffffffffu, pz, first > 0 ? first - 1 : 0);
    if (first == 0) bx = by = bz = 0;
    if (m >= 0 && (lane == 31 || after != m)) {
        atomicAdd(&sum[3 * m], px - bx);
        atomicAdd(&sum[3 * m + 1], py - by);
        atomicAdd(&sum[3 * m + 2], pz - bz);
    }
}
template <class P4>
__global__ void ommGroupPos(int ng, double* sum, P4* gPos, P4* gF) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x; if (g >= ng) return; typedef decltype(gPos->x) T;
    P4 p;
    p.x = (T)sum[3 * g];
    p.y = (T)sum[3 * g + 1];
    p.z = (T)sum[3 * g + 2];
    p.w = 0;
    gPos[g] = p;
    sum[3 * g] = sum[3 * g + 1] = sum[3 * g + 2] = 0;
    p.x = p.y = p.z = 0;
    gF[g] = p;
}
template <class F4>
__global__ void ommGroupSpread(int nE, const int* __restrict__ eAtom, const int* __restrict__ eGroup,
    const double* __restrict__ eW, const F4* __restrict__ gF, F4* f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nE) return; typedef decltype(f->x) T;
    const F4 F = gF[eGroup[i]]; const double w = eW[i]; auto* q = &f[eAtom[i]].x;
    atomicAdd(q, (T)(w * F.x)); atomicAdd(q + 1, (T)(w * F.y)); atomicAdd(q + 2, (T)(w * F.z));
}
// RMSDForce in omm-md's loop (OpenMM's own solves its rotation on the host): the listed atoms' sums - their positions,
// positions x reference (the reference centred), |x|^2 - a warp's summed in the warp; then one thread: the centre,
// Horn's 4x4 matrix from the correlation, its largest eigenvalue and vector by Jacobi rotations (in double), the
// rotation U of the reference onto the atoms, RMSD = sqrt((sum |x - c|^2 + sum |r|^2 - 2 lambda) / N); then each atom's
// force
// -(x - c - U r) / (N RMSD), scaled where it is a CustomCVForce's variable. out: U (9), c (3), 1 / (N RMSD), RMSD
template <class P4>
__global__ void ommRmsdSums(
    int np, const int* __restrict__ atom, const double* __restrict__ ref, const P4* __restrict__ pos, double* sums) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; double v[13];
#pragma unroll
    for (int k = 0; k < 13; k++) v[k] = 0;
    if (i < np) {
        const P4 p = pos[atom[i]];
        const double x[3] = {p.x, p.y, p.z}, r[3] = {ref[3 * i], ref[3 * i + 1], ref[3 * i + 2]};
#pragma unroll
        for (int a = 0; a < 3; a++) { v[a] = x[a]; for (int b = 0; b < 3; b++) v[3 + 3 * a + b] = x[a] * r[b]; }
        v[12] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    }
#pragma unroll
    for (int k = 0; k < 13; k++) {
        for (int o = 16; o; o >>= 1) v[k] += __shfl_xor_sync(0xffffffffu, v[k], o);
        if ((threadIdx.x & 31) == 0 && v[k] != 0) atomicAdd(sums + k, v[k]);
    }
}
__global__ void ommRmsdSolve(int np, double refNorm, double* sums, double* out, double* eOut) {
    double c[3], X[3][3]; const double invN = 1.0 / np;
    // (X_ab = sum x_a r_b; the reference centred: the centre's part is zero)
    for (int a = 0; a < 3; a++) { c[a] = sums[a] * invN; for (int b = 0; b < 3; b++) X[a][b] = sums[3 + 3 * a + b]; }
    const double G = sums[12] - np * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) + refNorm;
    for (int k = 0; k < 13; k++) sums[k] = 0;
    // Horn's matrix for the rotation of r onto x: S_ab = sum r_a x_b = X_ba
    const double Sxx = X[0][0], Sxy = X[1][0], Sxz = X[2][0], Syx = X[0][1], Syy = X[1][1], Syz = X[2][1],
                 Szx = X[0][2], Szy = X[1][2], Szz = X[2][2];
    double A[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
        {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz}, {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
        {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
    double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0; for (int p = 0; p < 4; p++) for (int q = p + 1; q < 4; q++) off += A[p][q] * A[p][q];
        double dia = 0; for (int p = 0; p < 4; p++) dia += A[p][p] * A[p][p];
        if (off <= 1e-30 * dia || off == 0) break;
        for (int p = 0; p < 4; p++) for (int q = p + 1; q < 4; q++) {
            if (A[p][q] == 0) continue;
            const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]),
                         t = (th >= 0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1)), cs = 1 / sqrt(t * t + 1),
                         sn = t * cs;
            for (int k = 0; k < 4; k++) {
                const double akp = A[k][p], akq = A[k][q];
                A[k][p] = cs * akp - sn * akq;
                A[k][q] = sn * akp + cs * akq;
            }
            for (int k = 0; k < 4; k++) {
                const double apk = A[p][k], aqk = A[q][k];
                A[p][k] = cs * apk - sn * aqk;
                A[q][k] = sn * apk + cs * aqk;
            }
            for (int k = 0; k < 4; k++) {
                const double vkp = V[k][p], vkq = V[k][q];
                V[k][p] = cs * vkp - sn * vkq;
                V[k][q] = sn * vkp + cs * vkq;
            }
        }
    }
    int m = 0; for (int k = 1; k < 4; k++) if (A[k][k] > A[m][m]) m = k;
    const double lam = A[m][m], q0 = V[0][m], qx = V[1][m], qy = V[2][m], qz = V[3][m];
    const double U[9] = {q0 * q0 + qx * qx - qy * qy - qz * qz, 2 * (qx * qy - q0 * qz), 2 * (qx * qz + q0 * qy),
                         2 * (qy * qx + q0 * qz), q0 * q0 - qx * qx + qy * qy - qz * qz, 2 * (qy * qz - q0 * qx),
                         2 * (qz * qx - q0 * qy), 2 * (qz * qy + q0 * qx), q0 * q0 - qx * qx - qy * qy + qz * qz};
    const double msd = (G - 2 * lam) * invN, rmsd = msd > 0 ? sqrt(msd) : 0;
    for (int k = 0; k < 9; k++) out[k] = U[k];
    for (int k = 0; k < 3; k++) out[9 + k] = c[k];
    out[12] = msd < 1e-20 ? 0 : invN / rmsd; out[13] = rmsd;   // (OpenMM: no force where the structures are the same)
    if (eOut) *eOut += rmsd;
}
template <class P4>
__global__ void ommRmsdForces(int np, const int* __restrict__ atom, const double* __restrict__ ref,
    const P4* __restrict__ pos, const double* __restrict__ out, P4* f, const double* scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= np) return; typedef decltype(f->x) T;
    const int a = atom[i];
    const P4 p = pos[a];
    const double r[3] = {ref[3 * i], ref[3 * i + 1], ref[3 * i + 2]}, x[3] = {p.x, p.y, p.z};
    const double k = -out[12] * (scale ? *scale : 1.0); auto* q = &f[a].x;
#pragma unroll
    for (int d = 0; d < 3; d++)
        atomicAdd(
            q + d, (T)(k * (x[d] - out[9 + d] - (out[3 * d] * r[0] + out[3 * d + 1] * r[1] + out[3 * d + 2] * r[2]))));
}
// a CustomNonbondedForce's per-particle parameters (and its interaction groups' bits) into the engine's slot order, at
// the kernel's precision - a pass a graph, after its re-sort: the pair kernel then loads an entry's parameters
// beside its position, one load deep (through the slot's atom they were two, each pair waiting on both)
// (each slot's Lennard-Jones class, for the engine's table: groupForcesT's TAB)
__global__ void ommSlotClass(
    int nslots, const int* __restrict__ slotAtom, const int* __restrict__ cls, int* __restrict__ scls) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    const int a = slotAtom[s]; scls[s] = a < 0 ? 0 : cls[a];
}
// (a sparse pair force's few atoms' slots: the direct pass's, once a graph)
__global__ void ommSpSlots(int nslots, const int* __restrict__ slotAtom, const int* __restrict__ spRank,
    int* __restrict__ spSlot, int* __restrict__ rankS, int* __restrict__ aslot) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    const int a = slotAtom[s];
    if (a < 0) {
        rankS[s] = -2;
        return;
    }
    aslot[a] = s;
    const int r = spRank[a];
    rankS[s] = r;
    if (r >= 0) spSlot[r] = s;
}
// (and their excluded partners' slots)
__global__ void ommSpExcl(
    int nex, const int* __restrict__ exAtom, const int* __restrict__ aslot, int* __restrict__ exSlot) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= nex) return;
    const int a = exAtom[q];
    exSlot[q] = a < 0 ? -1 : aslot[a];
}
template <class PT>
__global__ void ommSlotParams(int nslots, const int* __restrict__ slotAtom, int nper, const double* __restrict__ prm,
    PT* __restrict__ sprm, const unsigned long long* __restrict__ grp, unsigned long long* __restrict__ sgrp) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    const int a = slotAtom[s];
    for (int k = 0; k < nper; k++) sprm[(size_t)s * nper + k] = a < 0 ? (PT)0 : (PT)prm[(size_t)a * nper + k];
    if (grp) { sgrp[2 * s] = a < 0 ? 0ull : grp[2 * a]; sgrp[2 * s + 1] = a < 0 ? 0ull : grp[2 * a + 1]; }
}
// CMAPTorsionForce in a double context: cmapForces' arithmetic in double - the loop's own positions by the nearest
// image, the coefficients in double, the forces into the double sums
__device__ __forceinline__ double3 ommDv(const double3* x, int a, int b) {
    const double3 p = x[a], q = x[b];
    return omm::wrapv(p.x - q.x, p.y - q.y, p.z - q.z);
}
__device__ __forceinline__ double3 ommCr(double3 a, double3 b) {
    return make_double3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ double ommDt(double3 a, double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ double ommCmapAngleD(double3 v0, double3 v1, double3 v2, double3& cp0, double3& cp1) {
    cp0 = ommCr(v0, v1); cp1 = ommCr(v1, v2);
    const double n0 = ommDt(cp0, cp0), n1 = ommDt(cp1, cp1), cosang = ommDt(cp0, cp1) / sqrt(n0 * n1); double ang;
    if (cosang > 0.99 || cosang < -0.99) {
        const double3 cr = ommCr(cp0, cp1);
        ang = asin(fmin(1.0, sqrt(ommDt(cr, cr) / (n0 * n1))));
        if (cosang < 0) ang = 3.14159265358979323846 - ang;
    } else ang = acos(cosang);
    ang = ommDt(v0, cp1) >= 0 ? ang : -ang;
    return fmod(ang + 6.28318530717958647692, 6.28318530717958647692);
}
__device__ __forceinline__ void ommCmapApplyD(
    double dE, double3 v0, double3 v1, double3 v2, double3 cp0, double3 cp1, const int* a, double4* f) {
    const double nc1 = ommDt(cp0, cp0), nbc2 = ommDt(v1, v1), nbc = sqrt(nbc2), nc2 = ommDt(cp1, cp1), dp = 1.0 / nbc2;
    const double fx = -dE * nbc / nc1, fy = ommDt(v0, v1) * dp, fz = ommDt(v2, v1) * dp, fw = dE * nbc / nc2;
    const double3 f1 = make_double3(fx * cp0.x, fx * cp0.y, fx * cp0.z),
                  f4 = make_double3(fw * cp1.x, fw * cp1.y, fw * cp1.z);
    const double3 d = make_double3(fy * f1.x - fz * f4.x, fy * f1.y - fz * f4.y, fy * f1.z - fz * f4.z);
    auto add = [&](int at, double x, double y, double z) {
        atomicAdd(&f[at].x, x);
        atomicAdd(&f[at].y, y);
        atomicAdd(&f[at].z, z);
    };
    add(a[0], f1.x, f1.y, f1.z);
    add(a[1], d.x - f1.x, d.y - f1.y, d.z - f1.z);
    add(a[2], -d.x - f4.x, -d.y - f4.y, -d.z - f4.z);
    add(a[3], f4.x, f4.y, f4.z);
}
__global__ void ommCmapD(int nterms, const omm::CmapTerm* terms, const omm::CmapMap* maps, const double* coeff,
    const double3* x, double4* f) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= nterms) return;
    const omm::CmapTerm T = terms[t]; const omm::CmapMap M = maps[T.map];
    const double3 v0a = ommDv(x, T.a[0], T.a[1]), v1a = ommDv(x, T.a[2], T.a[1]), v2a = ommDv(x, T.a[2], T.a[3]);
    const double3 v0b = ommDv(x, T.a[4], T.a[5]), v1b = ommDv(x, T.a[6], T.a[5]), v2b = ommDv(x, T.a[6], T.a[7]);
    double3 c0a, c1a, c0b, c1b;
    const double A = ommCmapAngleD(v0a, v1a, v2a, c0a, c1a), B = ommCmapAngleD(v0b, v1b, v2b, c0b, c1b),
                 delta = 6.28318530717958647692 / M.size;
    const int si = min((int)(A / delta), M.size - 1), ti = min((int)(B / delta), M.size - 1);
    const double* c = coeff + M.offset + 16 * (si + M.size * ti); const double da = A / delta - si, db = B / delta - ti;
    double dEdA = 0, dEdB = 0;
    for (int i = 3; i >= 0; i--) {
        const double c0 = c[4 * i], c1 = c[4 * i + 1], c2 = c[4 * i + 2], c3 = c[4 * i + 3];
        const double row = ((c3 * db + c2) * db + c1) * db + c0, drow = (3.0 * c3 * db + 2.0 * c2) * db + c1;
        dEdB = da * dEdB + drow; if (i > 0) dEdA = da * dEdA + i * row;
    }
    ommCmapApplyD(dEdA / delta, v0a, v1a, v2a, c0a, c1a, T.a, f);
    ommCmapApplyD(dEdB / delta, v0b, v1b, v2b, c0b, c1b, T.a + 4, f);
}
// a rejected move: the engine's positions (the trial's) from the loop's again - for a CustomCVForce's forces, evaluated
// after the choice
__global__ void ommPosBack(
    int n, const double3* __restrict__ x, float4* posq, const int* accept, double4* posD = nullptr) {
    if (*accept) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const double3 p = x[i]; float4* q = posq + i; q->x = (float)p.x; q->y = (float)p.y; q->z = (float)p.z;
    if (posD) { double4* d = posD + i; d->x = p.x; d->y = p.y; d->z = p.z; }
}
// an accepted move: the CustomExternalForces' forces at the trial in place of those before it (f0, f1: a particle's
// three)
template <class F4>
__global__ void ommExtAccept(int np, const int* __restrict__ atom, const double* __restrict__ f0,
    const double* __restrict__ f1, F4* f, const int* accept) {
    if (!*accept) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= np) return;
    auto* q = &f[atom[i]].x; typedef decltype(f->x) T;
    atomicAdd(q, (T)(f1[3 * i] - f0[3 * i]));
    atomicAdd(q + 1, (T)(f1[3 * i + 1] - f0[3 * i + 1]));
    atomicAdd(q + 2, (T)(f1[3 * i + 2] - f0[3 * i + 2]));
}
// the widest of the bonded terms that OpenMM does not take by the nearest image, as a part of the box (the loop's
// bonded kernel takes every term by the nearest image: the same until a term is half a box wide) - float bits,
// atomicMax
__global__ void ommNativeSpan(int npairs, const int2* pairs, const double3* x, unsigned* worst) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x; float w = 0.f;
    if (t < npairs) {
        const int2 q = pairs[t]; const double3 a = x[q.x], b = x[q.y];
        w = (float)fmax(fabs(a.x - b.x) * omm::IC.invL[0],
            fmax(fabs(a.y - b.y) * omm::IC.invL[1], fabs(a.z - b.z) * omm::IC.invL[2]));
        if (!(w == w)) w = 0.f;   // (a position not a number is the engine's to report)
    }
    for (int o = 16; o; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
    if ((threadIdx.x & 31) == 0 && w > 0.f) atomicMax(worst, __float_as_uint(w));
}
__global__ void ommAdvanceCtx(long long* ctxStep, int by) { *ctxStep += by; }

// whether an expression reads a particle's coordinate (x1, y2, z3 - not a name that merely contains one): its energy
// changes with a barostat's move of the molecule
static bool usesXYZ(const std::string& e) {
    for (size_t i = 0; i + 1 < e.size(); i++)
        if ((e[i] == 'x' || e[i] == 'y' || e[i] == 'z') && isdigit((unsigned char)e[i + 1]) &&
            (i == 0 || !(isalnum((unsigned char)e[i - 1]) || e[i - 1] == '_'))) {
            size_t j = i + 1; while (j < e.size() && isdigit((unsigned char)e[j])) j++;
            if (j == e.size() || !(isalnum((unsigned char)e[j]) || e[j] == '_')) return true;
        }
    return false;
}
