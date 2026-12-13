// The runtime-compiled pair kernel for a CustomNonbondedForce in omm-md's loop: appended to the expression's own
// code (IntegrateOmmLangevinMiddleKernel's Native setup).
// (part of OmmIntegrator.cuh, included there inside namespace OmmPlugin after its includes: not a standalone header)

static const char* const OMM_CUSTOM_PAIR_SRC = R"OMM(
#if OMM_SWITCH
    { const real t = max((r-OMM_RS)*OMM_ISW, (real) 0); const real sw = 1+t*t*t*(-10+t*(15-t*6)); const real dsw = t*t*(-30+t*(60-t*30))*OMM_ISW; dEdR = sw*dEdR + ommE*dsw; ommE *= sw; }   // (no branch: under the switch t is 0)
#endif
    en_ = ommE;
    return -dEdR/r;
}
extern "C" __global__ void ommPair(int ngroups, int nslots, const int* __restrict__ list, const unsigned char* __restrict__ lexcl, const int* __restrict__ llen, const int* __restrict__ lcapP,
        const real4* __restrict__ spos, const int* __restrict__ slotAtom, const OMM_BOX* __restrict__ box, const OMM_PT* __restrict__ sprm, const double* __restrict__ globals, void** tabs,
        const unsigned long long* __restrict__ sgrp, OMM_FT* force, double* energy, const int* __restrict__ govf, const int* __restrict__ exStart, const int* __restrict__ exList) {
    __shared__ real4 ip[4][8]; __shared__ OMM_PT iq[4][8*OMM_NPER];
#if OMM_GROUPS
    __shared__ unsigned long long ig[4][16];
#endif
#if OMM_GOVONLY
    if (govf[ngroups] == 0) return;   // (the engine's own kernel takes this force: here only a group whose list overflowed its room - none now)
#endif
    const int g = (blockIdx.x*blockDim.x+threadIdx.x) >> 5, l = threadIdx.x & 31, wl = threadIdx.x >> 5;
    const bool live = g < ngroups;
    if (live && l < 8) {
        const int s = g*8+l; ip[wl][l] = spos[s];
        for (int q = 0; q < OMM_NPER; q++) iq[wl][l*OMM_NPER+q] = sprm[(size_t) s*OMM_NPER+q];
#if OMM_GROUPS
        ig[wl][2*l] = sgrp[2*s]; ig[wl][2*l+1] = sgrp[2*s+1];
#endif
    }
    __syncthreads();
    if (!live) return;
#if OMM_GOVONLY
    if (!govf[g]) return;
#endif
    real gl[OMM_NG]; for (int q = 0; q < OMM_NG; q++) gl[q] = (real) globals[q];
    const int lcap = *lcapP; const real ax = box[0], by = box[1], cz = box[2], bx = box[6], cx = box[7], cy = box[8];
    real fi[8][3]; real e = 0;
#pragma unroll
    for (int a = 0; a < 8; a++) fi[a][0] = fi[a][1] = fi[a][2] = 0;
#if OMM_GROUPS
    unsigned long long all1 = 0ull, all2 = 0ull;   // (the groups' sets any of this group's atoms is in)
#pragma unroll
    for (int a = 0; a < 8; a++) { all1 |= ig[wl][2*a]; all2 |= ig[wl][2*a+1]; }
    if (!govf[g] && all1 == 0ull && all2 == 0ull) return;   // (none of its atoms in any group: nothing here, and its later partners' forces are theirs to list)
#endif
    if (!govf[g]) {
        const int len = llen[g]; const size_t base = (size_t) g*lcap;
        int k = l, ent = 0; unsigned int ex = 0;
        if (k < len) { ent = list[base+k]; ex = lexcl[base+k]; }
        real4 pjn; OMM_PT qn[OMM_NPER];
#if !OMM_SPARSE
        pjn = spos[ent >> 7];
#pragma unroll
        for (int q = 0; q < OMM_NPER; q++) qn[q] = sprm[(size_t) (ent >> 7)*OMM_NPER+q];
#endif
#if OMM_GROUPS
        unsigned long long gn1 = sgrp[2*(ent >> 7)], gn2 = sgrp[2*(ent >> 7)+1];
#endif
        for (; k < len; k += 32) {
            const int sj = ent >> 7, code = ent & 127; const unsigned int exc = ex; real4 pj = pjn; OMM_PT qj[OMM_NPER];
#pragma unroll
            for (int q = 0; q < OMM_NPER; q++) qj[q] = qn[q];
#if OMM_GROUPS
            const unsigned long long j1 = gn1, j2 = gn2;
#endif
            if (k + 32 < len) {
                ent = list[base+k+32]; ex = lexcl[base+k+32];
#if !OMM_SPARSE
                pjn = spos[ent >> 7];
#pragma unroll
                for (int q = 0; q < OMM_NPER; q++) qn[q] = sprm[(size_t) (ent >> 7)*OMM_NPER+q];
#endif
#if OMM_GROUPS
                gn1 = sgrp[2*(ent >> 7)]; gn2 = sgrp[2*(ent >> 7)+1];
#endif
            }
#if OMM_GROUPS
            if (((all1 & j2) | (all2 & j1)) == 0ull) continue;   // (no group holds a pair of this entry with the group's atoms)
#endif
#if OMM_SPARSE
            pj = spos[sj];   // (few entries come this far: theirs loaded here, not a pass ahead for every entry)
#pragma unroll
            for (int q = 0; q < OMM_NPER; q++) qj[q] = sprm[(size_t) sj*OMM_NPER+q];
#endif
            const real s1 = (real) (code/15-3), s2 = (real) (code/3%5-2), s3 = (real) (code%3-1);
            pj.x += s1*ax+s2*bx+s3*cx; pj.y += s2*by+s3*cy; pj.z += s3*cz;
            real gx = 0, gy = 0, gz = 0;
#pragma unroll
            for (int a = 0; a < 8; a++) {
                const real4 pi = ip[wl][a]; const real dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z; const real r2 = dx*dx+dy*dy+dz*dz;
                bool on = ((exc >> a) & 1u) && r2 < OMM_RC2; real m_ = 1;
#if OMM_GROUPS
                { const int c_ = __popcll((ig[wl][2*a] & j2) | (ig[wl][2*a+1] & j1)); on = on && c_ > 0; m_ = (real) c_; }
#endif
                real en_; real fr = ommPairF(on ? r2 : OMM_RC2, &iq[wl][a*OMM_NPER], qj, gl, tabs, en_);
                fr = on ? m_*fr : (real) 0; e += on ? m_*en_ : (real) 0;
                fi[a][0] += fr*dx; fi[a][1] += fr*dy; fi[a][2] += fr*dz; gx -= fr*dx; gy -= fr*dy; gz -= fr*dz;
            }
            if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*sj], (OMM_FT) gx); atomicAdd(&force[4*sj+1], (OMM_FT) gy); atomicAdd(&force[4*sj+2], (OMM_FT) gz); }
        }
    } else {   // (its list past its room: every later slot, by the nearest image, the exclusions from the atoms' own)
        int ia[8]; for (int a = 0; a < 8; a++) ia[a] = slotAtom[g*8+a];
        for (int sj = l; sj < nslots; sj += 32) {
            const int aj = slotAtom[sj]; if (aj < 0 || (sj >> 3) < g) continue;
            const real4 pj = spos[sj]; OMM_PT qj[OMM_NPER]; for (int q = 0; q < OMM_NPER; q++) qj[q] = sprm[(size_t) sj*OMM_NPER+q];
            real gx = 0, gy = 0, gz = 0;
            for (int a = 0; a < 8; a++) {
                const int si = g*8+a, ai = ia[a]; if (ai < 0 || ((sj >> 3) == g && sj >= si)) continue;
                bool excl = false; for (int q = exStart[ai]; q < exStart[ai+1]; q++) excl |= exList[q] == aj;
                if (excl) continue;
                const real4 pi = ip[wl][a]; real dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z;
                real s = rint(dz/cz); dz -= s*cz; dy -= s*cy; dx -= s*cx; s = rint(dy/by); dy -= s*by; dx -= s*bx; dx -= ax*rint(dx/ax);
                const real r2 = dx*dx+dy*dy+dz*dz; real m_ = 1;
#if OMM_GROUPS
                m_ = (real) __popcll((ig[wl][2*a] & sgrp[2*sj+1]) | (ig[wl][2*a+1] & sgrp[2*sj]));
#endif
                if (r2 < OMM_RC2 && m_ > 0) { real en_; const real fr = m_*ommPairF(r2, &iq[wl][a*OMM_NPER], qj, gl, tabs, en_);
                    e += m_*en_; fi[a][0] += fr*dx; fi[a][1] += fr*dy; fi[a][2] += fr*dz; gx -= fr*dx; gy -= fr*dy; gz -= fr*dz; }
            }
            if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*sj], (OMM_FT) gx); atomicAdd(&force[4*sj+1], (OMM_FT) gy); atomicAdd(&force[4*sj+2], (OMM_FT) gz); }
        }
    }
#pragma unroll
    for (int a = 0; a < 8; a++) for (int c = 0; c < 3; c++) { real v = fi[a][c]; for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); fi[a][c] = v; }
    if (l < 8) { real vx = 0, vy = 0, vz = 0;
#pragma unroll
        for (int a = 0; a < 8; a++) if (a == l) { vx = fi[a][0]; vy = fi[a][1]; vz = fi[a][2]; }
        atomicAdd(&force[4*(g*8+l)], (OMM_FT) vx); atomicAdd(&force[4*(g*8+l)+1], (OMM_FT) vy); atomicAdd(&force[4*(g*8+l)+2], (OMM_FT) vz); }
    if (energy) { double ed = e; for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o); if (l == 0) atomicAdd(energy, ed); }
}
// (a sparse group's few atoms against every slot - their slots found once a graph, ommSpSlots: a thread a slot j against
// all of them, by the nearest image - a pair of two of them taken by the later one's thread alone - their forces summed a
// warp at a time)
extern "C" __global__ void ommPairDirect(int nslots, const real4* __restrict__ spos, const OMM_BOX* __restrict__ box, const OMM_PT* __restrict__ sprm,
        const double* __restrict__ globals, void** tabs, const unsigned long long* __restrict__ sgrp, OMM_FT* force, double* energy,
        const int* __restrict__ rankS, const int* __restrict__ spSlot, const int* __restrict__ spExStart, const int* __restrict__ spExSlot) {
    __shared__ real4 sp[OMM_NSP]; __shared__ OMM_PT sq[OMM_NSP*OMM_NPER]; __shared__ unsigned long long sg[2*OMM_NSP]; __shared__ real sf[OMM_NSP][3];
    __shared__ int sxs[OMM_NSP+1], sxl[OMM_NEX]; __shared__ real sbox[6];   // (sxs, sxl: their excluded partners, as slots; sbox: their box's centre and half extents)
    for (int k = threadIdx.x; k < OMM_NSP; k += blockDim.x) { const int s = spSlot[k]; sp[k] = spos[s]; sg[2*k] = sgrp[2*s]; sg[2*k+1] = sgrp[2*s+1];
        for (int q = 0; q < OMM_NPER; q++) sq[k*OMM_NPER+q] = sprm[(size_t) s*OMM_NPER+q]; sf[k][0] = sf[k][1] = sf[k][2] = 0; }
    for (int k = threadIdx.x; k <= OMM_NSP; k += blockDim.x) sxs[k] = spExStart[k];
    for (int k = threadIdx.x; k < OMM_NEX; k += blockDim.x) sxl[k] = spExSlot[k];
    const real ax = box[0], by = box[1], cz = box[2], ix = box[3], iy = box[4], iz = box[5], bx = box[6], cx = box[7], cy = box[8];   // (box[3..5]: the inverse lengths)
    const bool rect = bx == 0 && cx == 0 && cy == 0;
    __syncthreads();
    if (threadIdx.x < 32) {   // (their box, each relative to the first by the nearest image: a warp's reduction)
        real lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
        for (int k = threadIdx.x; k < OMM_NSP; k += 32) { real dx = sp[k].x-sp[0].x, dy = sp[k].y-sp[0].y, dz = sp[k].z-sp[0].z;
            real t = rint(dz*iz); dz -= t*cz; dy -= t*cy; dx -= t*cx; t = rint(dy*iy); dy -= t*by; dx -= t*bx; dx -= ax*rint(dx*ix);
            lo[0] = min(lo[0], dx); lo[1] = min(lo[1], dy); lo[2] = min(lo[2], dz); hi[0] = max(hi[0], dx); hi[1] = max(hi[1], dy); hi[2] = max(hi[2], dz); }
        for (int c = 0; c < 3; c++) for (int o = 16; o; o >>= 1) { lo[c] = min(lo[c], __shfl_xor_sync(0xffffffffu, lo[c], o)); hi[c] = max(hi[c], __shfl_xor_sync(0xffffffffu, hi[c], o)); }
        if (threadIdx.x == 0) { sbox[0] = sp[0].x+(lo[0]+hi[0])/2; sbox[1] = sp[0].y+(lo[1]+hi[1])/2; sbox[2] = sp[0].z+(lo[2]+hi[2])/2; sbox[3] = (hi[0]-lo[0])/2; sbox[4] = (hi[1]-lo[1])/2; sbox[5] = (hi[2]-lo[2])/2; }
    }
    __syncthreads();
    const int j = blockIdx.x*blockDim.x+threadIdx.x, l = threadIdx.x & 31;
    const int rj = j < nslots ? rankS[j] : -2; const bool live = rj > -2;   // (-2: no atom in the slot)
    const unsigned lv = __ballot_sync(0xffffffffu, live); bool skip = !lv;   // (skip: the whole warp's - no return, the block's barrier below)
    real4 pj = live ? spos[j] : make_real4(0, 0, 0, 0);
    if (rect && !skip) {   // (the warp's own box at these positions: past the cutoff from theirs, nothing more read - most warps, since the slots are in space's order)
        const int lead = __ffs(lv)-1; real4 p0; p0.x = __shfl_sync(0xffffffffu, pj.x, lead); p0.y = __shfl_sync(0xffffffffu, pj.y, lead); p0.z = __shfl_sync(0xffffffffu, pj.z, lead);
        real d[3] = {pj.x-p0.x, pj.y-p0.y, pj.z-p0.z}; d[0] -= ax*rint(d[0]*ix); d[1] -= by*rint(d[1]*iy); d[2] -= cz*rint(d[2]*iz);
        real lo[3], hi[3]; for (int c = 0; c < 3; c++) { lo[c] = live ? d[c] : (real) 1e30; hi[c] = live ? d[c] : (real) -1e30;
            for (int o = 16; o; o >>= 1) { lo[c] = min(lo[c], __shfl_xor_sync(0xffffffffu, lo[c], o)); hi[c] = max(hi[c], __shfl_xor_sync(0xffffffffu, hi[c], o)); } }
        const real L[3] = {ax, by, cz}, IL[3] = {ix, iy, iz}, c0[3] = {p0.x, p0.y, p0.z}; real gap2 = 0;
        for (int c = 0; c < 3; c++) { real D = c0[c]+(lo[c]+hi[c])/2-sbox[c]; D -= L[c]*rint(D*IL[c]); const real g = max(fabs(D)-(hi[c]-lo[c])/2-sbox[3+c], (real) 0); gap2 += g*g; }
        skip = gap2 >= OMM_RC2;
    }
    if (!skip) {
    real gl[OMM_NG]; for (int q = 0; q < OMM_NG; q++) gl[q] = (real) globals[q];
    OMM_PT qj[OMM_NPER]; unsigned long long j1 = 0ull, j2 = 0ull;
    for (int q = 0; q < OMM_NPER; q++) qj[q] = live ? sprm[(size_t) j*OMM_NPER+q] : (OMM_PT) 0;
    if (live) { j1 = sgrp[2*j]; j2 = sgrp[2*j+1]; }
    real gx = 0, gy = 0, gz = 0, e = 0;
    for (int k = 0; k < OMM_NSP; k++) {   // (not split over a grid's y: each split repeats the warp's box, and beside the engine's pairs the threads were not short)
        const real4 pi = sp[k]; real dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z;
        real t = rint(dz*iz); dz -= t*cz; dy -= t*cy; dx -= t*cx; t = rint(dy*iy); dy -= t*by; dx -= t*bx; dx -= ax*rint(dx*ix);
        const real r2 = dx*dx+dy*dy+dz*dz;
        const int c_ = __popcll((sg[2*k] & j2) | (sg[2*k+1] & j1));
        bool on = live && c_ > 0 && r2 < OMM_RC2 && (rj < 0 || k < rj);
        if (on) for (int q = sxs[k]; q < sxs[k+1]; q++) on = on && sxl[q] != j;
        if (!__any_sync(0xffffffffu, on)) continue;
        real en_; real fr = ommPairF(on ? r2 : OMM_RC2, &sq[k*OMM_NPER], qj, gl, tabs, en_);
        fr = on ? (real) c_*fr : (real) 0; e += on ? (real) c_*en_ : (real) 0;
        gx -= fr*dx; gy -= fr*dy; gz -= fr*dz;
        { real vx = fr*dx, vy = fr*dy, vz = fr*dz;
            for (int o = 16; o; o >>= 1) { vx += __shfl_xor_sync(0xffffffffu, vx, o); vy += __shfl_xor_sync(0xffffffffu, vy, o); vz += __shfl_xor_sync(0xffffffffu, vz, o); }
            if (l == 0) { atomicAdd(&sf[k][0], vx); atomicAdd(&sf[k][1], vy); atomicAdd(&sf[k][2], vz); } }
    }
    if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*j], (OMM_FT) gx); atomicAdd(&force[4*j+1], (OMM_FT) gy); atomicAdd(&force[4*j+2], (OMM_FT) gz); }
    if (energy) { double ed = e; for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o); if (l == 0 && ed != 0) atomicAdd(energy, ed); }
    }
    __syncthreads();
    for (int k = threadIdx.x; k < OMM_NSP; k += blockDim.x) if (sf[k][0] != 0 || sf[k][1] != 0 || sf[k][2] != 0) { const int s = spSlot[k];
        atomicAdd(&force[4*s], (OMM_FT) sf[k][0]); atomicAdd(&force[4*s+1], (OMM_FT) sf[k][1]); atomicAdd(&force[4*s+2], (OMM_FT) sf[k][2]); }
}
#if OMM_FUSE
// The engine's pair kernel (groupForcesT, float, no table or LJPME) with this force's expression in the same pass: the
// engine's terms (OpenMM's Coulomb split by the engine's polynomial, the Lorentz-Berthelot LJ switched) and the
// expression's, each under its own cutoff, a pair's two forces summed before the atomics. A group whose list overflowed
// its room: every later slot by the nearest image, both terms (the engine's own kernel takes those from the columns).
__device__ __forceinline__ float ommRsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ommDPg(float u) { float s = OMM_DPGS[6];
#pragma unroll
    for (int j = 5; j >= 0; j--) s = s*u+OMM_DPGS[j]; return s; }
__device__ __forceinline__ float ommPg(float u) { float s = OMM_PG[7];
#pragma unroll
    for (int j = 6; j >= 0; j--) s = s*u+OMM_PG[j]; return s; }
__device__ __forceinline__ void ommLjSw(float r2, float ir, float& elj, float& frlj) {
#if OMM_ESW
    const float r = r2*ir; if (r <= OMM_ERSW) return;
    const float x = (r-OMM_ERSW)*OMM_EISW, S = 1+x*x*x*(-10+x*(15-6*x)), dS = x*x*(-30+x*(60-30*x))*OMM_EISW;
    frlj = frlj*S-elj*dS*ir; elj *= S;
#endif
}
template <bool EN>
__device__ __forceinline__ void ommFusedBody(int ngroups, int nslots, const int* __restrict__ list, const unsigned char* __restrict__ lexcl, const int* __restrict__ llen, const int* __restrict__ lcapP,
        const float4* __restrict__ spos, const float2* __restrict__ slj, const int* __restrict__ slotAtom, const float* __restrict__ box, const float* __restrict__ sprm, const double* __restrict__ globals, void** tabs,
        const unsigned long long* __restrict__ sgrp, float* force, double* energy, const int* __restrict__ govf, const int* __restrict__ exStart, const int* __restrict__ exList) {
    __shared__ float4 ip[4][8]; __shared__ float2 il[4][8]; __shared__ float iq[4][8*OMM_NPER];
#if OMM_GROUPS
    __shared__ unsigned long long ig[4][16];
#endif
    const int g = (blockIdx.x*blockDim.x+threadIdx.x) >> 5, l = threadIdx.x & 31, wl = threadIdx.x >> 5;
    const bool live = g < ngroups;
    const int lcap = *lcapP; const size_t base = (size_t) g*lcap;
    int k = l, ent = 0, len = 0, gov = 0; unsigned int ex = 0;
    if (live) { len = llen[g]; gov = govf[g]; if (k < len && !gov) { ent = __ldg(list+base+k); ex = __ldg(lexcl+base+k); } }
    float4 pjn = __ldg(spos+(ent >> 7)); float2 ljn = __ldg(slj+(ent >> 7)); float qn[OMM_NPER];
#pragma unroll
    for (int q = 0; q < OMM_NPER; q++) qn[q] = __ldg(sprm+(size_t) (ent >> 7)*OMM_NPER+q);
#if OMM_GROUPS
    unsigned long long gn1 = __ldg(sgrp+2*(ent >> 7)), gn2 = __ldg(sgrp+2*(ent >> 7)+1);
#endif
    if (live && l < 8) {
        const int s = g*8+l; float4 p = spos[s]; p.w *= OMM_KC; ip[wl][l] = p; il[wl][l] = slj[s];
        for (int q = 0; q < OMM_NPER; q++) iq[wl][l*OMM_NPER+q] = sprm[(size_t) s*OMM_NPER+q];
#if OMM_GROUPS
        ig[wl][2*l] = sgrp[2*s]; ig[wl][2*l+1] = sgrp[2*s+1];
#endif
    }
    __syncthreads();
    if (!live) return;
    float gl[OMM_NG]; for (int q = 0; q < OMM_NG; q++) gl[q] = (float) globals[q];
    const float ax = box[0], by = box[1], cz = box[2], bx = box[6], cx = box[7], cy = box[8];
    float fi[8][3]; float e = 0;
#pragma unroll
    for (int a = 0; a < 8; a++) fi[a][0] = fi[a][1] = fi[a][2] = 0;
#if OMM_GROUPS
    unsigned long long all1 = 0ull, all2 = 0ull;
#pragma unroll
    for (int a = 0; a < 8; a++) { all1 |= ig[wl][2*a]; all2 |= ig[wl][2*a+1]; }
#endif
    if (!gov) {
        for (; k < len; k += 32) {
            const int sj = ent >> 7, code = ent & 127; const unsigned int exc = ex; float4 pj = pjn; const float2 lj = ljn; float qj[OMM_NPER];
#pragma unroll
            for (int q = 0; q < OMM_NPER; q++) qj[q] = qn[q];
#if OMM_GROUPS
            const unsigned long long j1 = gn1, j2 = gn2;
#endif
            if (k + 32 < len) {
                ent = __ldg(list+base+k+32); ex = __ldg(lexcl+base+k+32); pjn = __ldg(spos+(ent >> 7)); ljn = __ldg(slj+(ent >> 7));
#pragma unroll
                for (int q = 0; q < OMM_NPER; q++) qn[q] = __ldg(sprm+(size_t) (ent >> 7)*OMM_NPER+q);
#if OMM_GROUPS
                gn1 = __ldg(sgrp+2*(ent >> 7)); gn2 = __ldg(sgrp+2*(ent >> 7)+1);
#endif
            }
            const float s1 = (float) (code/15-3), s2 = (float) (code/3%5-2), s3 = (float) (code%3-1);
            pj.x += s1*ax+s2*bx+s3*cx; pj.y += s2*by+s3*cy; pj.z += s3*cz;
#if OMM_GROUPS
            const bool cAny = ((all1 & j2) | (all2 & j1)) != 0ull;   // (a group holds a pair of this entry: the expression at all)
#endif
            float gx = 0, gy = 0, gz = 0;
#pragma unroll
            for (int a = 0; a < 8; a++) {
                const float4 pi = ip[wl][a]; const float dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z; const float r2 = dx*dx+dy*dy+dz*dz;
                const bool m = (exc >> a) & 1u;
                const bool onE = m && r2 < OMM_ELJ2; const float rs = onE ? r2 : OMM_ELJ2;   // (the engine's two cutoffs: LJ's, Coulomb's within it)
                const float ir = ommRsq(rs), ir2 = ir*ir, u = rs*OMM_EIRC2, qq = onE && r2 < OMM_ERC2 ? pi.w*pj.w : 0.f;
                float fr = qq*(ir*ir2+ommDPg(u));
                if (EN) e += qq*(ir-ommPg(u)*OMM_EIRC);
                const float2 li = il[wl][a];
                if (li.y != 0.f) {   // (uniform: the group's atom has LJ)
                    const float ep24 = onE ? li.y*lj.y : 0.f, sg = li.x+lj.x, sr2 = sg*sg*ir2, sr6 = sr2*sr2*sr2;
                    float elj = (1.f/6.f)*ep24*(sr6*sr6-sr6), frlj = ep24*sr6*(2.f*sr6-1.f)*ir2;
                    ommLjSw(rs, ir, elj, frlj); fr += frlj; if (EN) e += elj;
                }
                bool on = m && r2 < OMM_RC2; float m_ = 1;
#if OMM_GROUPS
                if (cAny) { const int c_ = __popcll((ig[wl][2*a] & j2) | (ig[wl][2*a+1] & j1)); on = on && c_ > 0; m_ = (float) c_; } else on = false;
#endif
                { float en_; const float fc = ommPairF(on ? r2 : OMM_RC2, &iq[wl][a*OMM_NPER], qj, gl, tabs, en_);
                  fr += on ? m_*fc : 0.f; if (EN) e += on ? m_*en_ : 0.f; }
                fi[a][0] += fr*dx; fi[a][1] += fr*dy; fi[a][2] += fr*dz; gx -= fr*dx; gy -= fr*dy; gz -= fr*dz;
            }
            if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*sj], gx); atomicAdd(&force[4*sj+1], gy); atomicAdd(&force[4*sj+2], gz); }
        }
    } else {   // (its list past its room: every later slot by the nearest image, the exclusions from the atoms' own - both terms)
        int ia[8]; for (int a = 0; a < 8; a++) ia[a] = slotAtom[g*8+a];
        for (int sj = l; sj < nslots; sj += 32) {
            const int aj = slotAtom[sj]; if (aj < 0 || (sj >> 3) < g) continue;
            const float4 pj = spos[sj]; const float2 lj = slj[sj]; float qj[OMM_NPER]; for (int q = 0; q < OMM_NPER; q++) qj[q] = sprm[(size_t) sj*OMM_NPER+q];
            float gx = 0, gy = 0, gz = 0;
            for (int a = 0; a < 8; a++) {
                const int si = g*8+a, ai = ia[a]; if (ai < 0 || ((sj >> 3) == g && sj >= si)) continue;
                bool excl = false; for (int q = exStart[ai]; q < exStart[ai+1]; q++) excl |= exList[q] == aj;
                if (excl) continue;
                const float4 pi = ip[wl][a]; float dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z;
                float s = rintf(dz/cz); dz -= s*cz; dy -= s*cy; dx -= s*cx; s = rintf(dy/by); dy -= s*by; dx -= s*bx; dx -= ax*rintf(dx/ax);
                const float r2 = dx*dx+dy*dy+dz*dz; float fr = 0;
                if (r2 < OMM_ELJ2) {
                    const float ir = ommRsq(r2), ir2 = ir*ir, u = r2*OMM_EIRC2, qq = r2 < OMM_ERC2 ? pi.w*pj.w : 0.f;
                    fr = qq*(ir*ir2+ommDPg(u)); if (EN) e += qq*(ir-ommPg(u)*OMM_EIRC);
                    const float ep24 = il[wl][a].y*lj.y;
                    if (ep24 != 0.f) { const float sg = il[wl][a].x+lj.x, sr2 = sg*sg*ir2, sr6 = sr2*sr2*sr2;
                        float elj = (1.f/6.f)*ep24*(sr6*sr6-sr6), frlj = ep24*sr6*(2.f*sr6-1.f)*ir2; ommLjSw(r2, ir, elj, frlj); fr += frlj; if (EN) e += elj; }
                }
                float m_ = 1;
#if OMM_GROUPS
                m_ = (float) __popcll((ig[wl][2*a] & sgrp[2*sj+1]) | (ig[wl][2*a+1] & sgrp[2*sj]));
#endif
                if (r2 < OMM_RC2 && m_ > 0) { float en_; fr += m_*ommPairF(r2, &iq[wl][a*OMM_NPER], qj, gl, tabs, en_); if (EN) e += m_*en_; }
                fi[a][0] += fr*dx; fi[a][1] += fr*dy; fi[a][2] += fr*dz; gx -= fr*dx; gy -= fr*dy; gz -= fr*dz;
            }
            if (gx != 0 || gy != 0 || gz != 0) { atomicAdd(&force[4*sj], gx); atomicAdd(&force[4*sj+1], gy); atomicAdd(&force[4*sj+2], gz); }
        }
    }
#pragma unroll
    for (int a = 0; a < 8; a++)
#pragma unroll
        for (int c = 0; c < 3; c++) { float v = fi[a][c]; for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); fi[a][c] = v; }
    if (l < 8) { float vx = 0, vy = 0, vz = 0;
#pragma unroll
        for (int a = 0; a < 8; a++) if (a == l) { vx = fi[a][0]; vy = fi[a][1]; vz = fi[a][2]; }
        atomicAdd(&force[4*(g*8+l)], vx); atomicAdd(&force[4*(g*8+l)+1], vy); atomicAdd(&force[4*(g*8+l)+2], vz); }
    if (EN) { double ed = e; for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o); if (l == 0) atomicAdd(energy, ed); }
}
#define OMM_FUSED_ARGS int ngroups, int nslots, const int* __restrict__ list, const unsigned char* __restrict__ lexcl, const int* __restrict__ llen, const int* __restrict__ lcapP, \
        const float4* __restrict__ spos, const float2* __restrict__ slj, const int* __restrict__ slotAtom, const float* __restrict__ box, const float* __restrict__ sprm, const double* __restrict__ globals, void** tabs, \
        const unsigned long long* __restrict__ sgrp, float* force, double* energy, const int* __restrict__ govf, const int* __restrict__ exStart, const int* __restrict__ exList
#define OMM_FUSED_PASS ngroups, nslots, list, lexcl, llen, lcapP, spos, slj, slotAtom, box, sprm, globals, tabs, sgrp, force, energy, govf, exStart, exList
extern "C" __global__ void __launch_bounds__(128) ommPairFused(OMM_FUSED_ARGS) { ommFusedBody<false>(OMM_FUSED_PASS); }
extern "C" __global__ void __launch_bounds__(128) ommPairFusedE(OMM_FUSED_ARGS) { ommFusedBody<true>(OMM_FUSED_PASS); }
#endif
)OMM";
