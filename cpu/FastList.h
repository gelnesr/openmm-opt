// openmm-opt CPU: the neighbor list build (cpu/OmmCpu.cpp's header comment describes it), shared by the forces kernel
// (OpenMM's list) and the prolate nonbonded kernel (its own list, with the reach by role). Internal: everything here
// has internal linkage, one copy per source file.
#pragma once
#include "openmm/Vec3.h"
#include "openmm/internal/ThreadPool.h"
#include "openmm/cpu/CpuNeighborList.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <set>
#include <vector>

extern "C" unsigned long long hilbert_c2i(unsigned nDims, unsigned nBits, unsigned long long const coord[]);

namespace {
using namespace OpenMM;
using std::vector;

// --- reaching members OpenMM keeps private. An explicit template instantiation may name a private member (C++
// [temp.explicit]); the friend it defines hands the member pointer out. The layout is the installed header's, which
// is the one the CPU platform was built with.
template<typename Tag, typename Tag::type M> struct Rob { friend typename Tag::type get(Tag) { return M; } };
#define OMM_ROB(TAG, CLASS, TYPE, MEMBER) \
    struct TAG { typedef TYPE CLASS::*type; friend type get(TAG); }; \
    template struct Rob<TAG, &CLASS::MEMBER>;
OMM_ROB(NlSorted, CpuNeighborList, vector<int>, sortedAtoms)
OMM_ROB(NlNeighbors, CpuNeighborList, vector<vector<int> >, blockNeighbors)
OMM_ROB(NlExclusions, CpuNeighborList, vector<vector<CpuNeighborList::BlockExclusionMask> >, blockExclusions)
OMM_ROB(NlDense, CpuNeighborList, bool, dense)
OMM_ROB(NlNumAtoms, CpuNeighborList, int, numAtoms)

// --- the build
struct FastList {
    typedef CpuNeighborList::BlockExclusionMask Mask;
    // exclusions, flat: excl[exclStart[a]..exclStart[a+1]) are the atoms a must skip
    vector<int> exclStart, excl;
    // per build
    vector<unsigned long long> keys;
    vector<float> P;                    // positions, in the box when periodic
    vector<float> X, Y, Z;              // positions in sorted order, padded to whole blocks (padding far away)
    vector<float> bc, bh;               // per block: center and half extents (3 each)
    vector<float> hmax, tmp;            // per block: largest half extent
    vector<char> isBig;                 // blocks wider than hcap: not in the grid, tested against all by minimum image
    vector<int> big, cellStart, cellOf;
    vector<float> ec, eh;               // grid entries in cell order: center, half extents (3 each)
    vector<int> eb;                     //   and block, increasing within a cell
    vector<vector<int> > where;         // per thread: where[atom] = its place in the block's list, or -1
    std::atomic<int> next{0};
    // the build's parameters, for the blocks
    int n, bs, nc[3];
    float R, R2, hcap, L[3], invL[3], origin[3], cs[3], inv[3];
    bool periodic;
    const int* sorted;
    // reach by role: a pair reaches R only if both its atoms are flagged (lj), else Rc (shorter). F: the flags in
    // sorted order (1/0), padded with 0; without flags every atom is flagged (one reach, R)
    vector<float> F;
    float RC2;

    void setExclusions(const vector<std::set<int> >& ex) {
        int na = ex.size();
        exclStart.assign(na+1, 0);
        for (int i = 0; i < na; i++) exclStart[i+1] = exclStart[i] + (int) ex[i].size();
        excl.resize(exclStart[na]);
        for (int i = 0; i < na; i++) std::copy(ex[i].begin(), ex[i].end(), excl.begin() + exclStart[i]);
    }

    // block c's atoms against block b's (count of them), c's shifted by sh (or each pair to its nearest image):
    // c's atoms within reach of any of b's join b's list (the reach: R for two flagged atoms, else Rc)
    template<int BS>
    inline void test(int b, int count, const float* bx, const float* by, const float* bz, int c, float shx, float shy,
                     float shz, bool nearest, vector<int>& list, vector<Mask>& masks, vector<int>& pos) {
        const float* cx = &X[c*BS]; const float* cy = &Y[c*BS]; const float* cz = &Z[c*BS];
        const float* fc = &F[c*BS]; const float* fb = &F[b*BS];
        const float extra = R2 - RC2;
        float m[BS];
        for (int j = 0; j < BS; j++) m[j] = 0;
        if (!nearest)
            for (int k = 0; k < count; k++)
                for (int j = 0; j < BS; j++) {
                    float dx = cx[j]+shx-bx[k], dy = cy[j]+shy-by[k], dz = cz[j]+shz-bz[k];
                    m[j] = std::min(m[j], dx*dx + dy*dy + dz*dz - (RC2 + fb[k]*fc[j]*extra));
                }
        else
            for (int k = 0; k < count; k++)
                for (int j = 0; j < BS; j++) {
                    float dx = cx[j]-bx[k], dy = cy[j]-by[k], dz = cz[j]-bz[k];
                    if (periodic) {
                        dx -= L[0]*std::round(dx*invL[0]); dy -= L[1]*std::round(dy*invL[1]); dz -= L[2]*std::round(dz*invL[2]);
                    }
                    m[j] = std::min(m[j], dx*dx + dy*dy + dz*dz - (RC2 + fb[k]*fc[j]*extra));
                }
        for (int j = 0; j < BS; j++) {
            int si = c*BS + j;
            if (!(m[j] < 0) || si >= n) continue;           // (padding atoms sit far away; never listed)
            int atom = sorted[si];
            pos[atom] = (int) list.size();
            list.push_back(atom);
            if (c < b) masks.push_back(0);
            else { int all = (1<<BS)-1; masks.push_back((Mask) (all & (all << j))); }
        }
    }

    // block c against block b where c is not reached through the grid (one of them is wide): the nearest image of
    // c's center. Where both blocks fit within half the box along every axis, that image is the only one in which
    // any pair can come within R (R + both half extents < L/2), so the boxes are tested in it and the atoms with its
    // shift; otherwise each atom pair is taken to its own nearest image.
    template<int BS>
    inline void pairByImage(int b, int count, const float* bx, const float* by, const float* bz, const float* cb,
                            const float* hb, int c, vector<int>& list, vector<Mask>& masks, vector<int>& pos) {
        const float* cc = &bc[3*c]; const float* hc = &bh[3*c];
        float sh[3] = {0, 0, 0}, g2 = 0;
        for (int d = 0; d < 3; d++) {
            float dd = cc[d] - cb[d];
            if (periodic) {
                if (R + hb[d] + hc[d] >= 0.5f*L[d]) { test<BS>(b, count, bx, by, bz, c, 0, 0, 0, true, list, masks, pos); return; }
                sh[d] = -L[d]*std::round(dd*invL[d]);
                dd += sh[d];
            }
            float g = std::max(0.0f, std::abs(dd) - hb[d] - hc[d]);
            g2 += g*g;
        }
        if (g2 >= R2) return;
        test<BS>(b, count, bx, by, bz, c, sh[0], sh[1], sh[2], false, list, masks, pos);
    }

    template<int BS>
    void block(int b, vector<int>& list, vector<Mask>& masks, vector<int>& pos) {
        const int first = b*BS, count = std::min(BS, n-first);
        list.clear();
        masks.clear();
        const float* bx = &X[first]; const float* by = &Y[first]; const float* bz = &Z[first];
        const float* cb = &bc[3*b]; const float* hb = &bh[3*b];
        if (isBig[b]) {                                     // a wide block: every block up to it
            for (int c = 0; c <= b; c++) pairByImage<BS>(b, count, bx, by, bz, cb, hb, c, list, masks, pos);
            return;
        }
        for (int c : big) {                                 // and the wide blocks before this one
            if (c > b) break;
            pairByImage<BS>(b, count, bx, by, bz, cb, hb, c, list, masks, pos);
        }
        // grid cells whose blocks may come within R of this one; a cell past the box is reached through a shift
        int z0 = (int) std::floor((cb[2]-R-hb[2]-hcap-origin[2])*inv[2]), z1 = (int) std::floor((cb[2]+R+hb[2]+hcap-origin[2])*inv[2]);
        int y0 = (int) std::floor((cb[1]-R-hb[1]-hcap-origin[1])*inv[1]), y1 = (int) std::floor((cb[1]+R+hb[1]+hcap-origin[1])*inv[1]);
        if (!periodic) { z0 = std::max(z0, 0); z1 = std::min(z1, nc[2]-1); y0 = std::max(y0, 0); y1 = std::min(y1, nc[1]-1); }
        for (int iz = z0; iz <= z1; iz++) {
            int wz = iz; float shz = 0;
            if (periodic) { int w = (int) std::floor((float) iz/nc[2]); wz = iz - w*nc[2]; shz = w*L[2]; }
            float zlo = origin[2] + iz*cs[2];
            float gz = std::max(0.0f, std::max(zlo-cb[2], cb[2]-zlo-cs[2]) - hb[2] - hcap);
            if (gz*gz >= R2) continue;
            for (int iy = y0; iy <= y1; iy++) {
                int wy = iy; float shy = 0;
                if (periodic) { int w = (int) std::floor((float) iy/nc[1]); wy = iy - w*nc[1]; shy = w*L[1]; }
                float ylo = origin[1] + iy*cs[1];
                float gy = std::max(0.0f, std::max(ylo-cb[1], cb[1]-ylo-cs[1]) - hb[1] - hcap);
                float rem2 = R2 - gz*gz - gy*gy;
                if (rem2 <= 0) continue;
                float ext = std::sqrt(rem2) + hb[0] + hcap;
                int x0 = (int) std::floor((cb[0]-ext-origin[0])*inv[0]), x1 = (int) std::floor((cb[0]+ext-origin[0])*inv[0]);
                if (!periodic) { x0 = std::max(x0, 0); x1 = std::min(x1, nc[0]-1); }
                const int row = (wz*nc[1] + wy)*nc[0];
                // the cells x0..x1 of this row: one run of entries, or two where the row wraps
                for (int start = x0; start <= x1; ) {
                    int wx = start; float shx = 0;
                    if (periodic) { int w = (int) std::floor((float) start/nc[0]); wx = start - w*nc[0]; shx = w*L[0]; }
                    int stop = periodic ? std::min(x1, start + (nc[0]-1-wx)) : x1;
                    int e0 = cellStart[row+wx], e1 = cellStart[row+wx+(stop-start)+1];
                    for (int e = e0; e < e1; e++) {
                        int c = eb[e];
                        if (c > b) continue;
                        const float* ce = &ec[3*e]; const float* he = &eh[3*e];
                        float gx = std::max(0.0f, std::abs(ce[0]+shx-cb[0]) - he[0] - hb[0]);
                        float gy2 = std::max(0.0f, std::abs(ce[1]+shy-cb[1]) - he[1] - hb[1]);
                        float gz2 = std::max(0.0f, std::abs(ce[2]+shz-cb[2]) - he[2] - hb[2]);
                        if (gx*gx + gy2*gy2 + gz2*gz2 >= R2) continue;
                        test<BS>(b, count, bx, by, bz, c, shx, shy, shz, false, list, masks, pos);
                    }
                    start = stop + 1;
                }
            }
        }
    }

    template<int BS>
    void finishBlock(int b, vector<int>& list, vector<Mask>& masks, vector<int>& pos) {
        const int first = b*BS, count = std::min(BS, n-first);
        for (int k = 0; k < count; k++) {
            int a = sorted[first+k];
            Mask bit = (Mask) (1<<k);
            for (int q = exclStart[a]; q < exclStart[a+1]; q++) {
                int p = pos[excl[q]];
                if (p >= 0) masks[p] |= bit;
            }
        }
        for (int atom : list) pos[atom] = -1;
    }

    // the list for blocks of nl's size (4 or 8; false: another, left to the caller) within cutoff - or, given lj
    // (a flag per atom), within cutoff of two flagged atoms and cutoffOther (shorter) of any other pair
    bool build(CpuNeighborList& nl, int numAtoms, const float* posq, const Vec3* box, bool isPeriodic, float cutoff,
               ThreadPool& threads, const char* lj = nullptr, float cutoffOther = 0) {
        n = numAtoms; bs = nl.getBlockSize(); R = cutoff; R2 = R*R; periodic = isPeriodic;
        RC2 = lj ? cutoffOther*cutoffOther : R2;
        if (bs != 4 && bs != 8) return false;
        const int numBlocks = (n + bs - 1)/bs;
        const int nThreads = threads.getNumThreads();

        // positions: in the box when periodic (the grid's cells cover [0, L) only). The platform wraps posq when its
        // isPeriodic is set; wrapped here too, so a caller that leaves it unset still gets every pair
        P.resize(3*(size_t) n);
        for (int d = 0; d < 3; d++) L[d] = periodic ? (float) box[d][d] : 0;
        for (int i = 0; i < n; i++)
            for (int d = 0; d < 3; d++) {
                float v = posq[4*i+d];
                if (periodic) {
                    v -= L[d]*std::floor(v/L[d]);
                    if (!(v >= 0 && v < L[d])) v = 0;     // (a value just under L can round up to it)
                }
                P[3*i+d] = v;
            }
        float lo[3] = {P[0], P[1], P[2]}, hi[3] = {P[0], P[1], P[2]};
        for (int i = 1; i < n; i++)
            for (int d = 0; d < 3; d++) { float v = P[3*i+d]; lo[d] = std::min(lo[d], v); hi[d] = std::max(hi[d], v); }

        // atom order: OpenMM's (CpuNeighborList: hilbert_c2i(3, 8, ...) over a cube of the largest span / 255, ties
        // by index)
        keys.resize(n);
        float binWidth = std::max(std::max(hi[0]-lo[0], hi[1]-lo[1]), hi[2]-lo[2])/255.0f;
        float invBin = 1.0f/binWidth;
        threads.execute([&] (ThreadPool&, int t) {
            unsigned long long c[3];
            for (int i = t; i < n; i += nThreads) {
                for (int d = 0; d < 3; d++) c[d] = (unsigned long long) ((P[3*i+d]-lo[d])*invBin);
                int bin = (int) hilbert_c2i(3, 8, c);
                keys[i] = ((unsigned long long) (unsigned) bin << 32) | (unsigned) i;
            }
        });
        threads.waitForThreads();
        std::sort(keys.begin(), keys.end());
        vector<int> order(n);
        X.assign(numBlocks*bs, 1e10f); Y.assign(numBlocks*bs, 1e10f); Z.assign(numBlocks*bs, 1e10f);
        F.assign(numBlocks*bs, 0.0f);
        for (int i = 0; i < n; i++) {
            int a = (int) (keys[i] & 0xffffffffu);
            order[i] = a;
            X[i] = P[3*a]; Y[i] = P[3*a+1]; Z[i] = P[3*a+2];
            F[i] = lj ? (lj[a] ? 1.0f : 0.0f) : 1.0f;
        }

        // blocks: center, half extents; the widest 1% (Hilbert jumps) are tested apart
        bc.resize(3*numBlocks); bh.resize(3*numBlocks); hmax.resize(numBlocks);
        for (int b = 0; b < numBlocks; b++) {
            int first = b*bs, count = std::min(bs, n-first);
            float l[3] = {X[first], Y[first], Z[first]}, h[3] = {l[0], l[1], l[2]};
            for (int k = 1; k < count; k++) {
                float p[3] = {X[first+k], Y[first+k], Z[first+k]};
                for (int d = 0; d < 3; d++) { l[d] = std::min(l[d], p[d]); h[d] = std::max(h[d], p[d]); }
            }
            for (int d = 0; d < 3; d++) { bc[3*b+d] = 0.5f*(l[d]+h[d]); bh[3*b+d] = 0.5f*(h[d]-l[d]); }
            hmax[b] = std::max(std::max(bh[3*b], bh[3*b+1]), bh[3*b+2]);
        }
        tmp = hmax;
        size_t q = std::min(tmp.size()-1, (size_t) (0.99*tmp.size()));
        std::nth_element(tmp.begin(), tmp.begin()+q, tmp.end());
        hcap = std::max(tmp[q], 0.05f);
        isBig.assign(numBlocks, 0);
        big.clear();
        for (int b = 0; b < numBlocks; b++) if (hmax[b] > hcap) { isBig[b] = 1; big.push_back(b); }

        // grid over block centers: cells about R/2 across, coarser if that would make far more cells than blocks
        for (int d = 0; d < 3; d++) {
            if (periodic) { L[d] = (float) box[d][d]; origin[d] = 0; }
            else { L[d] = std::max(hi[d]-lo[d], 1e-3f); origin[d] = lo[d]; }
            invL[d] = 1.0f/L[d];
        }
        bool narrow = false;
        float target = 0.5f*R;
        while (true) {
            long long total = 1;
            for (int d = 0; d < 3; d++) { nc[d] = std::max(1, (int) std::floor(L[d]/target)); total *= nc[d]; }
            if (total <= 8LL*numBlocks + 1000) break;
            target *= 1.25f;
        }
        for (int d = 0; d < 3; d++) {
            cs[d] = L[d]/nc[d]; inv[d] = 1.0f/cs[d];
            // a block reaches R + its half extent + hcap from its center: the cells it visits along an axis must not
            // wrap onto themselves (each block in reach, at one image); a box narrower than that takes every block by
            // its nearest image (slow, but only a small box is that narrow)
            if (periodic && 2*(R + 2*hcap) + 2*cs[d] > L[d]) narrow = true;
        }
        if (narrow) {               // too narrow for the grid: every block against every block before it, by image
            std::fill(isBig.begin(), isBig.end(), 1);
            big.clear();
            for (int b = 0; b < numBlocks; b++) big.push_back(b);
        }
        const int numCells = nc[0]*nc[1]*nc[2];
        cellStart.assign(numCells+1, 0);
        cellOf.assign(numBlocks, -1);
        for (int b = 0; b < numBlocks; b++) {
            if (isBig[b]) continue;
            int ci[3];
            for (int d = 0; d < 3; d++) ci[d] = std::max(0, std::min(nc[d]-1, (int) std::floor((bc[3*b+d]-origin[d])*inv[d])));
            int c = (ci[2]*nc[1] + ci[1])*nc[0] + ci[0];
            cellOf[b] = c;
            cellStart[c+1]++;
        }
        for (int c = 0; c < numCells; c++) cellStart[c+1] += cellStart[c];
        int numEntries = cellStart[numCells];
        ec.resize(3*numEntries); eh.resize(3*numEntries); eb.resize(numEntries);
        {
            vector<int> fill(cellStart.begin(), cellStart.end()-1);
            for (int b = 0; b < numBlocks; b++) {         // in block order, so each cell's entries increase
                if (cellOf[b] < 0) continue;
                int e = fill[cellOf[b]]++;
                for (int d = 0; d < 3; d++) { ec[3*e+d] = bc[3*b+d]; eh[3*e+d] = bh[3*b+d]; }
                eb[e] = b;
            }
        }

        // the list
        vector<int>& sortedOut = nl.*get(NlSorted());
        vector<vector<int> >& nbrs = nl.*get(NlNeighbors());
        vector<vector<Mask> >& excls = nl.*get(NlExclusions());
        sortedOut.swap(order);
        sorted = sortedOut.data();
        nl.*get(NlDense()) = false;
        nl.*get(NlNumAtoms()) = n;
        nbrs.resize(numBlocks);
        excls.resize(numBlocks);
        if ((int) where.size() < nThreads) where.resize(nThreads);
        next = 0;
        // Each thread takes runs of blocks and builds a block's list in its own buffers, then copies it in once: the
        // lists' vectors sit side by side in the list object, and growing them from several threads at once shares
        // cache lines between the threads (most of this loop's time when they did).
        const int chunk = 8;
        threads.execute([&] (ThreadPool&, int t) {
            vector<int>& pos = where[t];
            if ((int) pos.size() != n) pos.assign(n, -1);
            vector<int> lst; vector<Mask> msk;
            lst.reserve(1024); msk.reserve(1024);
            while (true) {
                int b0 = next.fetch_add(chunk);
                if (b0 >= numBlocks) break;
                for (int b = b0; b < std::min(b0+chunk, numBlocks); b++) {
                    if (bs == 4) { block<4>(b, lst, msk, pos); finishBlock<4>(b, lst, msk, pos); }
                    else { block<8>(b, lst, msk, pos); finishBlock<8>(b, lst, msk, pos); }
                    nbrs[b].assign(lst.begin(), lst.end());
                    excls[b].assign(msk.begin(), msk.end());
                }
            }
        });
        threads.waitForThreads();

        // padding atoms fill the last block (as OpenMM's build)
        int numPadding = numBlocks*bs - n;
        if (numPadding > 0) {
            const Mask mask = (Mask) ((~0) << (bs - numPadding));
            for (int i = 0; i < numPadding; i++) sortedOut.push_back(0);
            for (auto& m : excls[numBlocks-1]) m |= mask;
        }
        return true;
    }
};

}
