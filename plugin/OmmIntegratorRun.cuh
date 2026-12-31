// IntegrateOmmLangevinMiddleKernel: initialize, oneStep, execute (with CUDA graphs) and kineticEnergy.
// Part of OmmIntegrator.cuh, included inside namespace OmmPlugin; not a standalone header.

void IntegrateOmmLangevinMiddleKernel::initialize(const System& system, const OmmLangevinMiddleIntegrator& integ) {
    // The integrator kernel initialises the context's arrays, as OpenMM's own integrator kernels do.
    cu.getPlatformData().initializeContexts(system);
    ContextSelector selector(cu);
    if (cu.getUseDoublePrecision() == false && cu.getUseMixedPrecision() == false)
        throw OmmNotNative(
            "single precision (omm's step keeps positions and velocities in double: mixed or double precision)");
    n = system.getNumParticles(); K = integ.getGraphSteps(); intGroups = integ.getIntegrationForceGroups();
    for (int i = 0; i < n && !vsites; i++) vsites = system.isVirtualSite(i);
    nh = integ.nhChain > 0;
    if (K < 1) throw OpenMMException("openmm-opt: graphSteps must be at least 1");
    std::vector<double> mass(n), wv(n);
    for (int i = 0; i < n; i++) { mass[i] = system.getParticleMass(i); wv[i] = mass[i] == 0 ? 0 : 1 / mass[i]; }
    // Constraint clusters are the connected components of the constraint graph: waters (SETTLE) and X-H stars (SHAKE).
    std::vector<int> parent(n); for (int i = 0; i < n; i++) parent[i] = i;
    std::function<int(int)> root = [&](int a) { while (parent[a] != a) a = parent[a] = parent[parent[a]]; return a; };
    std::vector<int> ci, cj; std::vector<double> cd;
    for (int k = 0; k < system.getNumConstraints(); k++) {
        int p, q; double d; system.getConstraintParameters(k, p, q, d);
        if (mass[p] == 0 && mass[q] == 0) continue;   // two fixed atoms: skipped, as in OpenMM
        ci.push_back(p); cj.push_back(q); cd.push_back(d); parent[root(p)] = root(q);
    }
    const int nc = ci.size();
    // A component that is neither a water nor a star (AllBonds chains, HAngles triangles) is 'big': it is solved by
    // ommBigStep or the ommGrid* kernels.
    std::vector<char> bigRoot(n, 0);
    { std::vector<int> cna(n, 0), cnc(n, 0), deg(n, 0), maxDeg(n, 0);
      for (int k = 0; k < nc; k++) { deg[ci[k]]++; deg[cj[k]]++; cnc[root(ci[k])]++; }
      for (int i = 0; i < n; i++)
          if (deg[i]) {
              const int r = root(i);
              cna[r]++;
              maxDeg[r] = std::max(maxDeg[r], deg[i]);
          }
      std::vector<std::vector<int>> consOf(n);
      for (int k = 0; k < nc; k++) {
          const int r = root(ci[k]);
          if (cna[r] == 3 && cnc[r] == 3) consOf[r].push_back(k);
      }
      for (int r = 0; r < n; r++) {
          if (!cnc[r]) continue;
          bool ok = cna[r] <= 4 && cnc[r] <= 3 && cnc[r] == cna[r] - 1 && maxDeg[r] == cnc[r];   // a star
          if (cna[r] == 3 && cnc[r] == 3) {   // a water: an oxygen, two equal-mass hydrogens, two equal O-H lengths
              int o = -1, h[2], nh2 = 0; std::vector<int> at;
              for (int k : consOf[r])
                  for (int a : {ci[k], cj[k]})
                      if (std::find(at.begin(), at.end(), a) == at.end()) at.push_back(a);
              for (int a : at) { if (mass[a] > 10) o = a; else if (nh2 < 2) h[nh2++] = a; }
              double dOH = -1; ok = o >= 0 && nh2 == 2 && std::fabs(mass[h[0]] - mass[h[1]]) < 1e-9;
              for (int k : consOf[r])
                  if (ok && (ci[k] == o || cj[k] == o)) {
                      if (dOH < 0) dOH = cd[k];
                      else if (std::fabs(cd[k] - dOH) > 1e-9) ok = false;
                  }
          }
          bigRoot[r] = !ok;
      } }
    std::vector<int> clusterOf(n, -1); std::vector<omm::Cluster> hc;
    for (int k = 0; k < nc; k++) {
        const int r = root(ci[k]);
        if (bigRoot[r]) continue;
        if (clusterOf[r] < 0) { clusterOf[r] = hc.size(); omm::Cluster C{}; hc.push_back(C); }
        omm::Cluster& C = hc[clusterOf[r]];
        auto local = [&](int a) { for (int t = 0; t < C.na; t++) if (C.atom[t] == a) return t;
            if (C.na == 4)
                throw OmmNotNative(
                    "a constraint cluster of more than 4 atoms (omm's step takes the waters and X-H stars HBonds makes)");
            C.atom[C.na] = a;
            return C.na++; };
        if (C.nc == 3)
            throw OmmNotNative(
                "a constraint cluster of more than 3 constraints (omm's step takes the waters and X-H stars HBonds makes)");
        const int p = local(ci[k]), q = local(cj[k]);
        C.ca[C.nc] = p; C.cb[C.nc] = q; C.d2[C.nc] = cd[k] * cd[k]; C.nc++;
    }
    for (omm::Cluster& C : hc) {
        C.water = 0;
        if (C.na == 3 && C.nc == 3) {   // a water: an oxygen with two hydrogens of equal mass, two equal O-H lengths
            int o = -1; for (int t = 0; t < 3; t++) if (mass[C.atom[t]] > 10) o = t;
            double dOH = -1, dHH = -1; bool ok = o >= 0;
            for (int k = 0; k < 3 && ok; k++) {
                const double d = std::sqrt(C.d2[k]);
                if (C.ca[k] == o || C.cb[k] == o) {
                    if (dOH < 0) dOH = d;
                    else if (std::fabs(d - dOH) > 1e-9) ok = false;
                } else dHH = d;
            }
            const int h1 = (o + 1) % 3, h2 = (o + 2) % 3;
            if (ok && dHH > 0 && std::fabs(mass[C.atom[h1]] - mass[C.atom[h2]]) < 1e-9) {
                const int at[3] = {C.atom[o], C.atom[h1], C.atom[h2]};
                for (int k = 0; k < 3; k++) {
                    auto rm = [&](int t) { return t == o ? 0 : (t == h1 ? 1 : 2); };
                    C.ca[k] = rm(C.ca[k]);
                    C.cb[k] = rm(C.cb[k]);
                }
                C.atom[0] = at[0]; C.atom[1] = at[1]; C.atom[2] = at[2]; C.water = 1; C.dOH = dOH; C.dHH = dHH;
                continue;
            }
        }
        int centre = -1;   // a star: one atom in every constraint
        for (int t = 0; t < C.na && centre < 0; t++) {
            bool all = true;
            for (int k = 0; k < C.nc; k++) all &= (C.ca[k] == t || C.cb[k] == t);
            if (all) centre = t;
        }
        if (centre < 0 || C.na != C.nc + 1)
            throw OmmNotNative(
                "a constraint cluster that is neither a water nor an X-H star (omm's step takes the shapes HBonds makes)");
        omm::Cluster S = C; int at[4]; double d2[3]; at[0] = C.atom[centre];
        for (int k = 0; k < C.nc; k++) {
            const int other = C.ca[k] == centre ? C.cb[k] : C.ca[k];
            at[k + 1] = C.atom[other];
            d2[k] = C.d2[k];
        }
        for (int t = 0; t < C.na; t++) S.atom[t] = at[t];
        for (int k = 0; k < C.nc; k++) { S.ca[k] = 0; S.cb[k] = k + 1; S.d2[k] = d2[k]; }
        C = S;
    }
    std::vector<char> inCl(n, 0); for (auto& C : hc) for (int a = 0; a < C.na; a++) inCl[C.atom[a]] = 1;
    // Arrays for the big components.
    { std::vector<int> compOf(n, -1), order; int ncomp = 0;
      // Components solved one block each by ommBigStep come first (those that fit one block's shared memory, or all
      // with constraint_kernel='block'), then the rest for the ommGrid* kernels. Blocks let each component finish
      // independently, whereas the grid runs every component for as many passes as the worst one needs.
      int nb = 0;
      {
          std::vector<int> cntA(n, 0), cntC(n, 0);
          int dev = 0, optin = 0;
          CK(cudaGetDevice(&dev));
          CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
          for (int i = 0; i < n; i++) cntA[root(i)]++;
          for (int k = 0; k < nc; k++) cntC[root(ci[k])]++;
          auto fits = [&](int r) {
              const size_t A = cntA[r], C = cntC[r];
              return A <= 65535 && C <= 65535 && std::max((3 * A + 4 * C + 3) * 4, 24 * A) + 1032 <= (size_t)optin;
          };
          for (int pass = 0; pass < 2; pass++) {
              for (int k = 0; k < nc; k++) {
                  const int r = root(ci[k]);
                  if (!bigRoot[r] || compOf[r] >= 0) continue;
                  const bool block = integ.constraintKernel == 1 || (integ.constraintKernel == 0 && fits(r));
                  if (block && !fits(r))
                      throw OpenMMException("openmm-opt: constraint_kernel='block' with a constraint component of " +
                          std::to_string(cntA[r]) + " atoms and " + std::to_string(cntC[r]) +
                          " constraints - past one block's shared memory on this card (" + std::to_string(optin >> 10) +
                          " KB): 'auto' or 'grid'");
                  if (block == (pass == 0)) compOf[r] = ncomp++;
              }
              if (pass == 0) nb = ncomp;
          }
      }
      if (ncomp) {
          std::vector<std::vector<int>> atomsOf(ncomp), consOf(ncomp);
          for (int i = 0; i < n; i++) {
              const int r = root(i);
              if (bigRoot[r] && compOf[r] >= 0) {
                  bool has = false;
                  for (int k = 0; k < 1; k++) has = true;
                  if (has) atomsOf[compOf[r]].push_back(i);
              }
          }
          for (int k = 0; k < nc; k++) { const int r = root(ci[k]); if (bigRoot[r]) consOf[compOf[r]].push_back(k); }
          std::vector<int> aOff(1, 0), cOff(1, 0), atom, ca, cb, acStart, acIdx;
          std::vector<double> len, S;
          std::vector<std::vector<std::pair<int, double>>> nbOf;
          std::vector<int> place(n, -1);
          for (int m = 0; m < ncomp; m++) {
              for (int a : atomsOf[m]) { place[a] = atom.size(); atom.push_back(a); inCl[a] = 1; }
              aOff.push_back(atom.size());
              const int cbase = ca.size();
              std::vector<std::vector<int>> inc(atomsOf[m].size());   // an atom's constraints (index << 1 | end)
              const int abase = aOff[m];
              for (int k : consOf[m]) {
                  const int c = ca.size(); ca.push_back(place[ci[k]]); cb.push_back(place[cj[k]]); len.push_back(cd[k]);
                  if (wv[ci[k]] + wv[cj[k]] == 0)
                      throw OpenMMException("openmm-opt: a constraint between two massless particles");
                  S.push_back(1 / std::sqrt(wv[ci[k]] + wv[cj[k]]));
                  inc[place[ci[k]] - abase].push_back(c << 1); inc[place[cj[k]] - abase].push_back(c << 1 | 1);
              }
              cOff.push_back(ca.size());
              for (size_t i = 0; i < inc.size(); i++) {
                  acStart.push_back(acIdx.size());
                  for (int e : inc[i]) acIdx.push_back(e);
              }
              nbOf.resize(ca.size());
              for (int c = cbase; c < (int)ca.size(); c++) {
                  for (int end = 0; end < 2; end++) {
                      const int at = end ? cb[c] : ca[c];
                      for (int e : inc[at - abase]) { const int j = e >> 1; if (j == c) continue;
                          nbOf[c].push_back({j, ((e & 1) == end ? -1.0 : 1.0) * wv[atom[at]] * S[c] * S[j]}); }
                  }
              }
          }
          acStart.push_back(acIdx.size());
          // The rest is built at the first step, because K uses the structure's angles where they differ from the force
          // field's.
          const System* sysp = &system; const double tolC = integ.getConstraintTolerance();
          bigBuild = [=](const std::vector<Vec3>& pos) mutable {
          const size_t NA = atom.size(), NC = ca.size();
          // K is the inverse of the coupling matrix M_cj = delta + w_shared S_c S_j cos(angle). For two constraints
          // sharing an atom, the angle is fixed by a third constraint between their other atoms if there is one, else
          // taken from the HarmonicAngleForce term (the same choices as OpenMM's CCMA). If the structure's angle at the
          // first step differs from that by more than 0.12 in cosine, the structure's angle is used instead: ring angles
          // are not the force field's equilibrium ones, and a wrong K there slows convergence. Smaller differences are
          // thermal motion, for which the force field's angle is the better mean.
          std::map<std::pair<int, int>, double> consLen; std::map<std::tuple<int, int, int>, double> angle0;
          for (int k = 0; k < nc; k++) consLen[{std::min(ci[k], cj[k]), std::max(ci[k], cj[k])}] = cd[k];
          for (int f = 0; f < sysp->getNumForces(); f++)
              if (auto* ha = dynamic_cast<const HarmonicAngleForce*>(&sysp->getForce(f)))
                  for (int q = 0; q < ha->getNumAngles(); q++) {
                      int p1, p2, p3;
                      double th, kk;
                      ha->getAngleParameters(q, p1, p2, p3, th, kk);
                      angle0[{std::min(p1, p3), p2, std::max(p1, p3)}] = th;
                  }
          std::vector<std::vector<std::pair<int, double>>> Kof(NC);
          const double kCut = 0.02;
          for (int m = 0; m < ncomp; m++) {
              const int cbase = cOff[m], N = cOff[m + 1] - cbase;
              std::vector<std::vector<std::pair<int, double>>> M(N);
              for (int c = 0; c < N; c++) for (auto& e : nbOf[cbase + c]) {
                  const int j = e.first, g = cbase + c;
                  const int shared = (ca[g] == ca[j] || ca[g] == cb[j]) ? ca[g] : cb[g],
                            oc = ca[g] == shared ? cb[g] : ca[g], oj = ca[j] == shared ? cb[j] : ca[j];
                  const int as = atom[shared], a1 = atom[oc], a2 = atom[oj]; double cs = 0; bool known = false;
                  auto t3 = consLen.find({std::min(a1, a2), std::max(a1, a2)});
                  if (t3 != consLen.end()) {
                      cs = (len[g] * len[g] + len[j] * len[j] - t3->second * t3->second) / (2 * len[g] * len[j]);
                      known = true;
                  } else {
                      auto an = angle0.find({std::min(a1, a2), as, std::max(a1, a2)});
                      if (an != angle0.end()) {
                          cs = std::cos(an->second);
                          known = true;
                      }
                  }
                  { double v1[3], v2[3], n1 = 0, n2 = 0, dt = 0;   // the structure's own angle
                      for (int k = 0; k < 3; k++) {
                          v1[k] = pos[a1][k] - pos[as][k];
                          v2[k] = pos[a2][k] - pos[as][k];
                          n1 += v1[k] * v1[k];
                          n2 += v2[k] * v2[k];
                          dt += v1[k] * v2[k];
                      }
                    const double sc = n1 * n2 > 0 ? dt / std::sqrt(n1 * n2) : cs;
                    if (std::isfinite(sc) && (!known || std::fabs(sc - cs) > 0.12)) { cs = sc; known = true; } }
                  if (known) M[c].push_back({j - cbase, wv[as] * S[g] * S[j] * cs});
              }
              // Reverse Cuthill-McKee ordering, a banded Cholesky factor, then one column of the inverse per constraint.
              std::vector<int> perm, pos(N, -1); perm.reserve(N);
              { std::vector<char> seen(N, 0);
                for (int s0 = 0; s0 < N; s0++) { if (seen[s0]) continue;
                    int start = s0;
                    for (int pass = 0; pass < 2; pass++) {   // start from a far node, which gives a narrower band
                        std::vector<int> q{start}; std::vector<char> v2(N, 0); v2[start] = 1;
                        for (size_t h = 0; h < q.size(); h++)
                            for (auto& e : M[q[h]])
                                if (!v2[e.first] && !seen[e.first]) {
                                    v2[e.first] = 1;
                                    q.push_back(e.first);
                                }
                        start = q.back();
                    }
                    std::vector<int> q{start}; seen[start] = 1;
                    for (size_t h = 0; h < q.size(); h++) {
                        std::vector<int> nx;
                        for (auto& e : M[q[h]])
                            if (!seen[e.first]) {
                                seen[e.first] = 1;
                                nx.push_back(e.first);
                            }
                        std::sort(nx.begin(), nx.end(), [&](int x, int y) { return M[x].size() < M[y].size(); });
                        for (int x : nx) q.push_back(x);
                    }
                    for (int x : q) perm.push_back(x);
                } }
              std::reverse(perm.begin(), perm.end()); for (int i = 0; i < N; i++) pos[perm[i]] = i;
              int bw = 0;
              for (int c = 0; c < N; c++)
                  for (auto& e : M[c]) bw = std::max(bw, std::abs(pos[c] - pos[e.first]));
              // L(i, j), i - bw <= j <= i, at L[i * bs + (j - i + bw)]
              const int bs = bw + 1; std::vector<double> L((size_t)N * bs, 0.0);
              auto Lr = [&](int i, int j) -> double& { return L[(size_t)i * bs + (j - i + bw)]; };
              for (int c = 0; c < N; c++) {
                  Lr(pos[c], pos[c]) = 1;
                  for (auto& e : M[c])
                      if (pos[e.first] < pos[c]) Lr(pos[c], pos[e.first]) += e.second;
              }
              for (int i = 0; i < N; i++) {
                  for (int j = std::max(0, i - bw); j <= i; j++) {
                      double v = Lr(i, j);
                      for (int k = std::max(std::max(0, i - bw), j - bw); k < j; k++) v -= Lr(i, k) * Lr(j, k);
                      if (j == i) {
                          if (v <= 0)
                              throw OpenMMException(
                                  "openmm-opt: the constraints' coupling matrix is not positive definite (redundant constraints?)");
                          Lr(i, i) = std::sqrt(v);
                      } else Lr(i, j) = v / Lr(j, j);
                  }
              }
              const int nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
              std::vector<std::thread> th;
              for (int w = 0; w < nth; w++) th.emplace_back([&, w]() {
                  std::vector<double> x(N);
                  for (int col = w; col < N; col += nth) {
                      std::fill(x.begin(), x.end(), 0.0); x[col] = 1;
                      for (int i = col; i < N; i++) {
                          double v = x[i];
                          for (int k = std::max(col, i - bw); k < i; k++) v -= Lr(i, k) * x[k];
                          x[i] = v / Lr(i, i);
                      }
                      for (int i = N - 1; i >= 0; i--) {
                          double v = x[i];
                          for (int k = i + 1; k <= std::min(N - 1, i + bw); k++) v -= Lr(k, i) * x[k];
                          x[i] = v / Lr(i, i);
                      }
                      auto& row = Kof[cbase + perm[col]];
                      for (int i = 0; i < N; i++)
                          if (std::fabs(x[i]) > kCut || i == col) row.push_back({cbase + perm[i], x[i]});
                  }
              });
              for (auto& t : th) t.join();
          }
          // Kernel arrays. Each component's atoms and constraints start at a multiple of 32, since a warp handles one
          // group of 32 in K's layout and in the atom-constraint lists. Constraints are ordered by K row length and atoms
          // (in the shared arrays) by number of constraints, longest first.
          int maxA = 0, maxC = 0; std::vector<int> cOffP(1, 0), aOffP(1, 0), aCnt, cCnt;
          for (int m = 0; m < nb; m++) {
              const int A = aOff[m + 1] - aOff[m], C = cOff[m + 1] - cOff[m];
              maxA = std::max(maxA, A);
              maxC = std::max(maxC, C);
              aCnt.push_back(A);
              cCnt.push_back(C);
              aOffP.push_back(aOffP.back() + A); cOffP.push_back(cOffP.back() + C);
              if (m + 1 < nb) { aOffP.back() = (aOffP.back() + 31) & ~31; cOffP.back() = (cOffP.back() + 31) & ~31; }
          }
          // Shared memory: atom corrections, residuals and constraint corrections, overlaid by the atoms' positions in
          // double.
          bigShared = std::max((3 * (size_t)maxA + 4 * (size_t)maxC + 3) * 4, 24 * (size_t)maxA);
          bigShared = (bigShared + 7) & ~(size_t)7;
          const size_t NAP = aOffP.back(), NCP = cOffP.back(), NGA = (NAP + 31) / 32, NGC = (NCP + 31) / 32;
          std::vector<unsigned short> cA(NCP, 0), cB(NCP, 0), perm(NAP, 0);
          std::vector<float> cS(NCP, 0), cInvD(NCP, 0), aWf(NAP, 0);
          std::vector<double> cDd(NCP, 1), aW(NAP, 0);
          std::vector<int> kOff(NGC, 0), kLen(NGC, 0), aiOff(NGA, 0), aiDeg(NGA, 0), aInc, atomP(NAP, 0), newOf(NC);
          std::vector<unsigned> kE;
          double kMax = 0; for (auto& row : Kof) for (auto& e : row) kMax = std::max(kMax, std::fabs(e.second));
          const double kScale = kMax / 32767;
          for (int m = 0; m < nb; m++) {
              const int cb0 = cOff[m], N = cOff[m + 1] - cb0, ab0 = aOff[m], A = aOff[m + 1] - ab0;
              std::vector<int> ord(N), aord(A), aNew(A);
              for (int c = 0; c < N; c++) ord[c] = cb0 + c;
              std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return Kof[x].size() > Kof[y].size(); });
              for (int c = 0; c < N; c++) newOf[ord[c]] = c;   // index within the component
              auto degOf = [&](int i) { return acStart[i + 1] - acStart[i]; };
              for (int i = 0; i < A; i++) aord[i] = ab0 + i;
              std::stable_sort(aord.begin(), aord.end(), [&](int x, int y) { return degOf(x) > degOf(y); });
              for (int i = 0; i < A; i++) aNew[aord[i] - ab0] = i;
              for (int c = 0; c < N; c++) {
                  const int o = ord[c], g = cOffP[m] + c;
                  cA[g] = aNew[ca[o] - ab0];
                  cB[g] = aNew[cb[o] - ab0];
                  cS[g] = (float)S[o];
                  cInvD[g] = (float)(1 / len[o]);
                  cDd[g] = len[o];
              }
              for (int g0 = 0; g0 < N; g0 += 32) {
                  int L = 0; for (int c = g0; c < std::min(N, g0 + 32); c++) L = std::max(L, (int)Kof[ord[c]].size());
                  L = (L + 3) & ~3;
                  const size_t at = kE.size();
                  kOff[(cOffP[m] + g0) >> 5] = (int)at;
                  kLen[(cOffP[m] + g0) >> 5] = L;
                  kE.resize(at + (size_t)L * 32, 0u);
                  for (int c = g0; c < std::min(N, g0 + 32); c++) { const auto& row = Kof[ord[c]];
                      for (size_t q = 0; q < row.size(); q++)
                          kE[at + q * 32 + (c - g0)] = (unsigned)newOf[row[q].first] |
                              (unsigned)(unsigned short)(short)std::lround(row[q].second / kScale) << 16;
                  }
              }
              for (int i = 0; i < A; i++) {
                  atomP[aOffP[m] + i] = atom[ab0 + i];
                  aW[aOffP[m] + i] = wv[atom[ab0 + i]];
                  perm[aOffP[m] + i] = aNew[i];
                  aWf[aOffP[m] + aNew[i]] = (float)wv[atom[ab0 + i]];
              }
              for (int g0 = 0; g0 < A; g0 += 32) {
                  int D = 0; for (int i = g0; i < std::min(A, g0 + 32); i++) D = std::max(D, degOf(aord[i]));
                  const size_t at = aInc.size();
                  aiOff[(aOffP[m] + g0) >> 5] = (int)at;
                  aiDeg[(aOffP[m] + g0) >> 5] = D;
                  aInc.resize(at + (size_t)D * 32, N << 1);
                  for (int i = g0; i < std::min(A, g0 + 32); i++)
                      for (int q = 0; q < degOf(aord[i]); q++) {
                          const int e = acIdx[acStart[aord[i]] + q];
                          aInc[at + (size_t)q * 32 + (i - g0)] = newOf[e >> 1] << 1 | (e & 1);
                      }
              }
          }
          auto up = [&](const void* h, size_t bytes) {
              void* d;
              CK(cudaMalloc(&d, std::max<size_t>(bytes, 8)));
              if (bytes) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
              bigMem.push_back(d);
              return d;
          };
          auto work = [&](size_t bytes) {
              void* d;
              CK(cudaMalloc(&d, bytes));
              CK(cudaMemset(d, 0, bytes));
              bigMem.push_back(d);
              return d;
          };
          big.ncomp = nb; big.maxA = maxA; big.maxC = maxC; big.kScale = (float)kScale; big.NC = NCP;
          big.aOff = (int*)up(aOffP.data(), aOffP.size() * 4);
          big.cOff = (int*)up(cOffP.data(), cOffP.size() * 4);
          big.aCnt = (int*)up(aCnt.data(), aCnt.size() * 4);
          big.cCnt = (int*)up(cCnt.data(), cCnt.size() * 4);
          big.atom = (int*)up(atomP.data(), NAP * 4);
          big.aiOff = (int*)up(aiOff.data(), NGA * 4);
          big.aiDeg = (int*)up(aiDeg.data(), NGA * 4);
          big.aInc = (int*)up(aInc.data(), aInc.size() * 4);
          big.kOff = (int*)up(kOff.data(), NGC * 4);
          big.kLen = (int*)up(kLen.data(), NGC * 4);
          big.kE = (unsigned*)up(kE.data(), kE.size() * 4);
          big.cA = (unsigned short*)up(cA.data(), NCP * 2);
          big.cB = (unsigned short*)up(cB.data(), NCP * 2);
          big.perm = (unsigned short*)up(perm.data(), NAP * 2);
          big.cS = (float*)up(cS.data(), NCP * 4);
          big.cInvD = (float*)up(cInvD.data(), NCP * 4);
          big.aWf = (float*)up(aWf.data(), NAP * 4);
          big.cD = (double*)up(cDd.data(), NCP * 8); big.aW = (double*)up(aW.data(), NAP * 8);
          big.cBv = (float*)work(3 * NCP * 4);
          big.cPrev = (float*)work(NCP * 4);
          big.cRV = (double*)work(NCP * 8);
          big.cDU = (double*)work(3 * NCP * 8);
          big.X = (double*)work(3 * NAP * 8);
          big.V = (double*)work(3 * NAP * 8);
          big.flag = (int*)work(16); big.maxIt = 60; big.tol = (float)tolC;
          if (cu.getUseDoublePrecision())
              CK(cudaFuncSetAttribute(
                  ommBigStep<double4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bigShared));
          else
              CK(cudaFuncSetAttribute(ommBigStep<float4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bigShared));
          // Components too large for a block: arrays for the ommGrid* kernels, using the same K (rows grouped 32
          // constraints at a time).
          const int ga0 = aOff[nb], gc0 = cOff[nb], GA = (int)NA - ga0, GC = (int)NC - gc0;
          if (GC) {
              std::vector<int> ord(GC), gnew(GC); for (int c = 0; c < GC; c++) ord[c] = gc0 + c;
              std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return Kof[x].size() > Kof[y].size(); });
              for (int c = 0; c < GC; c++) gnew[ord[c] - gc0] = c;
              const int NG = (GC + 31) / 32;
              int D = 0;
              for (int i = ga0; i < (int)NA; i++) D = std::max(D, acStart[i + 1] - acStart[i]);
              std::vector<int> gA(GC), gB(GC), kOff(NG), kLen(NG), nOff(NG), nLen(NG), kJ, nJ, gInc((size_t)D * GA, -1),
                  gAtom(GA);
              std::vector<float> gS(GC), gInvD(GC), kV, nC;
              std::vector<double> gD(GC), gW(GA);
              for (int i = 0; i < GA; i++) {
                  gAtom[i] = atom[ga0 + i];
                  gW[i] = wv[atom[ga0 + i]];
                  for (int q = acStart[ga0 + i]; q < acStart[ga0 + i + 1]; q++)
                      gInc[(size_t)(q - acStart[ga0 + i]) * GA + i] = gnew[(acIdx[q] >> 1) - gc0] << 1 | (acIdx[q] & 1);
              }
              for (int c = 0; c < GC; c++) {
                  const int o = ord[c];
                  gA[c] = ca[o] - ga0;
                  gB[c] = cb[o] - ga0;
                  gS[c] = (float)S[o];
                  gInvD[c] = (float)(1 / len[o]);
                  gD[c] = len[o];
              }
              for (int g0 = 0; g0 < GC; g0 += 32) {
                  const int g1 = std::min(GC, g0 + 32); int L = 0, Ln = 0;
                  for (int c = g0; c < g1; c++) {
                      const int o = ord[c];
                      L = std::max(L, (int)Kof[o].size());
                      Ln = std::max(Ln, acStart[ca[o] + 1] - acStart[ca[o]] + acStart[cb[o] + 1] - acStart[cb[o]]);
                  }
                  L = (L + 3) & ~3;
                  size_t at = kJ.size();
                  kOff[g0 >> 5] = (int)at;
                  kLen[g0 >> 5] = L;
                  kJ.resize(at + (size_t)L * 32, 0);
                  kV.resize(at + (size_t)L * 32, 0.f);
                  for (int c = g0; c < g1; c++) {
                      const auto& row = Kof[ord[c]];
                      for (size_t q = 0; q < row.size(); q++) {
                          kJ[at + q * 32 + (c - g0)] = gnew[row[q].first - gc0];
                          kV[at + q * 32 + (c - g0)] = (float)row[q].second;
                      }
                  }
                  at = nJ.size();
                  nOff[g0 >> 5] = (int)at;
                  nLen[g0 >> 5] = Ln;
                  nJ.resize(at + (size_t)Ln * 32, 0);
                  nC.resize(at + (size_t)Ln * 32, 0.f);
                  // Correction to x_a - x_b: +w_a times the sum over a's constraints, -w_b over b's (each signed by the
                  // end the atom is on).
                  for (int c = g0; c < g1; c++) { const int o = ord[c]; int q = 0;
                      for (int end = 0; end < 2; end++) { const int ap = end ? cb[o] : ca[o];
                          for (int e = acStart[ap]; e < acStart[ap + 1]; e++, q++) {
                              nJ[at + (size_t)q * 32 + (c - g0)] = gnew[(acIdx[e] >> 1) - gc0];
                              nC[at + (size_t)q * 32 + (c - g0)] =
                                  (float)((end ? -1.0 : 1.0) * ((acIdx[e] & 1) ? 1.0 : -1.0) * wv[atom[ap]]);
                          }
                      }
                  }
              }
              grid.NA = GA; grid.NC = GC; grid.D = D; grid.tol = (float)tolC;
              gridPairs(tolC);
              grid.atom = (int*)up(gAtom.data(), GA * 4);
              grid.aInc = (int*)up(gInc.data(), gInc.size() * 4);
              grid.cA = (int*)up(gA.data(), GC * 4);
              grid.cB = (int*)up(gB.data(), GC * 4);
              grid.nbOff = (int*)up(nOff.data(), NG * 4);
              grid.nbLen = (int*)up(nLen.data(), NG * 4);
              grid.nbJ = (int*)up(nJ.data(), nJ.size() * 4);
              grid.nbC = (float*)up(nC.data(), nC.size() * 4);
              grid.kOff = (int*)up(kOff.data(), NG * 4);
              grid.kLen = (int*)up(kLen.data(), NG * 4);
              grid.kJ = (int*)up(kJ.data(), kJ.size() * 4);
              grid.kV = (float*)up(kV.data(), kV.size() * 4);
              grid.cS = (float*)up(gS.data(), GC * 4);
              grid.cInvD = (float*)up(gInvD.data(), GC * 4);
              grid.cD = (double*)up(gD.data(), GC * 8);
              grid.aW = (double*)up(gW.data(), GA * 8);
              grid.X = (double*)work(3 * (size_t)GA * 8);
              grid.V = (double*)work(3 * (size_t)GA * 8);
              grid.B = (double*)work(3 * (size_t)GC * 8);
              grid.rv = (double*)work((size_t)GC * 8);
              grid.du = (double*)work(3 * (size_t)GC * 8);
              grid.lam = (double*)work((size_t)GC * 8);
              grid.F = (double*)work(3 * (size_t)GC * 8);
              grid.r = (float*)work((size_t)GC * 4);
              grid.prev = (float*)work((size_t)GC * 4);
              grid.worst = (int*)work(2 * OMM_GRIDW * 4);
              grid.done = (int*)work(8);
              grid.tail = (int*)work(8);
              grid.flag = (int*)work(16);
          }
          };
      } }
    for (int i = 0; i < n; i++) if (!inCl[i]) { omm::Cluster U{}; U.atom[0] = i; U.na = 1; hc.push_back(U); }
    nunits = hc.size();
    CK(cudaMalloc(&units, nunits * sizeof(omm::Cluster)));
    CK(cudaMemcpy(units, hc.data(), nunits * sizeof(omm::Cluster), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&invm, n * 8)); CK(cudaMemcpy(invm, wv.data(), n * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&internal, n * 4));
    CK(cudaMalloc(&stepCount, 8));
    CK(cudaMemset(stepCount, 0, 8));
    CK(cudaMalloc(&ke, 8));
    CK(cudaMalloc(&ctxStep, 8));
    CK(cudaMalloc(&mom, 2 * sizeof(double4)));
    CK(cudaMalloc(&momBins, OMM_PBINS * sizeof(double4)));
    CK(cudaMemset(momBins, 0, OMM_PBINS * sizeof(double4)));
    CK(cudaMemset(mom, 0, 2 * sizeof(double4)));
    CK(cudaStreamCreate(&gs));
#ifndef OMMOPT_NO_QUEUE
    gq = std::make_shared<CudaQueue>((CUstream)gs);
#endif
    const double dt = integ.getStepSize(), kB = 0.00831446261815324;
    ic.dt = dt; ic.inv_dt = 1 / dt; ic.a = std::exp(-integ.getFriction() * dt); ic.kT = kB * integ.getTemperature();
    ic.bn = std::sqrt(ic.kT * (1 - ic.a * ic.a));
    // seed 0 means a fresh random seed, as in OpenMM
    ic.seed = integ.getRandomNumberSeed() ? (unsigned)integ.getRandomNumberSeed() : (unsigned)std::random_device{}();
    ic.tol = (float)integ.getConstraintTolerance();
    Vec3 a, b, c; system.getDefaultPeriodicBoxVectors(a, b, c);
    // box constants for wrapv, which rejoins a cluster split by the periodic box
    ic.L[0] = a[0]; ic.L[1] = b[1]; ic.L[2] = c[2]; for (int k = 0; k < 3; k++) ic.invL[k] = 1 / ic.L[k];
    ic.off[0] = b[0]; ic.off[1] = c[0]; ic.off[2] = c[1];
    CK(cudaMemcpyToSymbol(omm::IC, &ic, sizeof ic)); shared->constsOf = this;
    // A run of steps can be one graph only if every force evaluates on the device alone and keeps no state between
    // steps that a graph would freeze: the bonded, custom bonded and external forces, the engine's own forces, the
    // CMMotionRemover (done inside the graph) and a MonteCarloBarostat (its moves happen on directly taken steps).
    // Anything else, such as OpenMM's NonbondedForce (its list checks its size on the host) or another plugin's force,
    // means steps are taken one at a time, OpenMM's way.
    for (int i = 0; i < system.getNumForces(); i++) {
        const Force& f = system.getForce(i);
        if (auto* cm = dynamic_cast<const CMMotionRemover*>(&f)) { cmFreq = std::max(1, cm->getFrequency()); continue; }
        if (asOmm(&f, &cu)) ommGroups |= 1 << f.getForceGroup();
        // OpenMM's four Monte Carlo barostats count calls the same way and move the box through the same kernel. Two in
        // one System, or one with frequency 0, means steps are taken one at a time.
        { int fq = -1;
            if (auto* mc = dynamic_cast<const MonteCarloBarostat*>(&f)) {
                fq = mc->getFrequency();
                devBaroOk = integ.deviceBarostat && !barostat;
                baroKind = 0;
            } else if (auto* ma = dynamic_cast<const MonteCarloAnisotropicBarostat*>(&f)) {
                fq = ma->getFrequency();
                devBaroOk =
                    integ.deviceBarostat && !barostat && (ma->getScaleX() || ma->getScaleY() || ma->getScaleZ());
                baroKind = 1;
            } else if (auto* mb = dynamic_cast<const MonteCarloMembraneBarostat*>(&f)) {
                fq = mb->getFrequency();
                devBaroOk = integ.deviceBarostat && !barostat;
                baroKind = 2;
            } else if (auto* mf = dynamic_cast<const MonteCarloFlexibleBarostat*>(&f)) {
                fq = mf->getFrequency();
                devBaroOk = integ.deviceBarostat && !barostat && mf->getScaleMoleculesAsRigid();
                baroKind = 3;
            }
          if (fq > 0 && !barostat) { barostat = true; baroFreq = fq; baroForce = &f; continue; } }
        // A CustomExternalForce's energy is not preserved by rigid molecule moves, and a periodic one takes the box as a
        // launch argument; the native loop's own kernel handles both. Outside the loop the barostat's moves are
        // OpenMM's, and a periodic one means steps are taken one at a time (see executeIn).
        if (dynamic_cast<const CustomExternalForce*>(&f)) {
            externalForce = true;
            if (f.usesPeriodicBoundaryConditions()) periodicExt = true;
        }
        // CustomCentroidBondForce, RMSDForce and CustomCVForce run in the native loop. OpenMM's own kernels are not
        // known to work in a graph (a CustomCVForce's expression is evaluated on the host), so outside the loop steps
        // are taken one at a time.
        else if (dynamic_cast<const CustomCentroidBondForce*>(&f) || dynamic_cast<const RMSDForce*>(&f) ||
            cvNative(f)) {
            needLoop = true;
            continue;
        }
        // A CustomNonbondedForce the loop handles; OpenMM's own keeps a neighbour list that needs the host between steps.
        else if (pairNative(f, system)) {
            needLoop = true;
            pairForces = true;
            continue;
        } else if ((dynamic_cast<const CustomGBForce*>(&f) || dynamic_cast<const GBSAOBCForce*>(&f)) &&
            shared->deviceForces.count(&f))
            continue;   // GB forces computed by the engine's own kernels (OmmGB.cuh) run on the device alone
        else if (!asOmm(&f, &cu) && f.usesPeriodicBoundaryConditions()) boxInGraphs = false;
        if (dynamic_cast<const HarmonicBondForce*>(&f) || dynamic_cast<const HarmonicAngleForce*>(&f) ||
            dynamic_cast<const PeriodicTorsionForce*>(&f) || dynamic_cast<const RBTorsionForce*>(&f) ||
            dynamic_cast<const CMAPTorsionForce*>(&f) || dynamic_cast<const CustomBondForce*>(&f) ||
            dynamic_cast<const CustomAngleForce*>(&f) || dynamic_cast<const CustomTorsionForce*>(&f) ||
            dynamic_cast<const CustomExternalForce*>(&f) || dynamic_cast<const CustomCompoundBondForce*>(&f) ||
            asOmm(&f, &cu))
            continue;
        if (graphable)
            fprintf(stderr, "openmm-opt: the System's %s needs the host between steps: stepping one at a time\n",
                f.getName().c_str());
        graphable = false;
    }
    if (!baroForce || !boxInGraphs || !graphable) devBaroOk = false;
    if (barostat && !boxInGraphs && graphable) {
        fprintf(stderr,
            "openmm-opt: a periodic force beside the barostat takes the box as a launch argument: stepping one at a time\n");
        graphable = false;
    }
    icBox[0] = seenBox[0] = a; icBox[1] = seenBox[1] = b; icBox[2] = seenBox[2] = c;
    // Requirements on the System for running the native loop inside the graphs.
    { auto no = [&](const std::string& w) { if (nat.why.empty()) nat.why = w; };
      if (!integ.nativeLoop) no("nativeLoop is off");
      std::vector<OmmSite> hSites; std::vector<OmmLocalSite> hLocal; std::vector<OmmSymSite> hSym;
      for (int i = 0; i < n; i++) if (system.isVirtualSite(i)) {
          const VirtualSite& vs = system.getVirtualSite(i); OmmSite T{}; T.site = i;
          if (auto* s2 = dynamic_cast<const TwoParticleAverageSite*>(&vs)) {
              T.kind = 2;
              for (int k = 0; k < 2; k++) {
                  T.p[k] = s2->getParticle(k);
                  T.w[k] = s2->getWeight(k);
              }
          } else if (auto* s3 = dynamic_cast<const ThreeParticleAverageSite*>(&vs)) {
              T.kind = 3;
              for (int k = 0; k < 3; k++) {
                  T.p[k] = s3->getParticle(k);
                  T.w[k] = s3->getWeight(k);
              }
          } else if (auto* so = dynamic_cast<const OutOfPlaneSite*>(&vs)) {
              T.kind = 4;
              for (int k = 0; k < 3; k++) T.p[k] = so->getParticle(k);
              T.w[0] = so->getWeight12();
              T.w[1] = so->getWeight13();
              T.w[2] = so->getWeightCross();
          } else if (auto* lc = dynamic_cast<const LocalCoordinatesSite*>(&vs)) {
              OmmLocalSite L{}; L.site = i; L.np = lc->getNumParticles();
              if (L.np > 4) { no("a LocalCoordinatesSite of more than four atoms"); break; }
              std::vector<double> wo, wx, wy;
              lc->getOriginWeights(wo);
              lc->getXWeights(wx);
              lc->getYWeights(wy);
              const Vec3 lp = lc->getLocalPosition();
              for (int k = 0; k < L.np; k++) {
                  L.p[k] = lc->getParticle(k);
                  L.wo[k] = wo[k];
                  L.wx[k] = wx[k];
                  L.wy[k] = wy[k];
                  if (system.isVirtualSite(L.p[k])) no("a virtual site placed from another");
              }
              for (int d = 0; d < 3; d++) L.l[d] = lp[d];
              hLocal.push_back(L); continue;
          }
#ifndef OMMOPT_NO_SYMSITE   // SymmetrySite exists only in newer OpenMM
          else if (auto* sy = dynamic_cast<const SymmetrySite*>(&vs)) {
              OmmSymSite Y{};
              Y.site = i;
              Y.p = sy->getParticle(0);
              Y.box = sy->getUseBoxVectors();
              Vec3 rx, ry, rz;
              sy->getRotationMatrix(rx, ry, rz);
              const Vec3 off = sy->getOffsetVector();
              for (int d = 0; d < 3; d++) { Y.R[d] = rx[d]; Y.R[3 + d] = ry[d]; Y.R[6 + d] = rz[d]; Y.t[d] = off[d]; }
              if (system.isVirtualSite(Y.p)) no("a virtual site placed from another");
              hSym.push_back(Y); symSites = true; continue;
          }
#endif
          else { no("a virtual site of a kind openmm-opt's loop does not place"); break; }
          for (int k = 0; k < (T.kind == 2 ? 2 : 3); k++)
              if (system.isVirtualSite(T.p[k])) no("a virtual site placed from another");
          hSites.push_back(T);
      }
      const int groups = integ.getIntegrationForceGroups(); int ommForces = 0;
      for (int i = 0; i < system.getNumForces(); i++) {
          const Force& f = system.getForce(i);
          // any frequency: the step's start zeroes the momentum removed on the steps between
          if (auto* cm = dynamic_cast<const CMMotionRemover*>(&f)) continue;
          if (&f == baroForce) continue;   // the barostat's moves run on the device (nativeOn)
          if (asOmm(&f, &cu)) ommForces++;
          else if (!dynamic_cast<const HarmonicBondForce*>(&f) && !dynamic_cast<const HarmonicAngleForce*>(&f) &&
              !dynamic_cast<const PeriodicTorsionForce*>(&f) && !dynamic_cast<const CMAPTorsionForce*>(&f) &&
              !dynamic_cast<const RBTorsionForce*>(&f) && !dynamic_cast<const CustomExternalForce*>(&f) &&
              !dynamic_cast<const CustomBondForce*>(&f) && !dynamic_cast<const CustomAngleForce*>(&f) &&
              !dynamic_cast<const CustomTorsionForce*>(&f) && !dynamic_cast<const CustomCompoundBondForce*>(&f) &&
              !dynamic_cast<const CustomCentroidBondForce*>(&f) && !dynamic_cast<const RMSDForce*>(&f) &&
              !cvNative(f) && !pairNative(f, system))
              no("the System's " + f.getName());
          // A force outside the integration's groups is not part of the step, but a barostat move uses every force's
          // energy, so with a barostat such a force whose energy a move changes rules out the loop.
          if (!((groups >> f.getForceGroup()) & 1) &&
              (asOmm(&f, &cu) ||
                  (baroForce &&
                      (dynamic_cast<const CustomExternalForce*>(&f) || dynamic_cast<const CustomCVForce*>(&f) ||
                          dynamic_cast<const RMSDForce*>(&f) || dynamic_cast<const CustomNonbondedForce*>(&f)))))
              no("a force outside the integration's force groups");
      }
      if (ommForces != 1) no("not one force openmm-opt computes in the System");
      if (nat.why.empty()) {
          // The step kernel's units in compact form (Unit and UnitShape in integrate.cuh).
          std::vector<omm::Unit> hU;
          std::vector<omm::UnitShape> hS;
          std::map<std::vector<double>, int> seen;
          double total = 0;
          for (int i = 0; i < n; i++) total += mass[i];
          for (int u = 0; u < nunits; u++) {
              const omm::Cluster& C = hc[u]; omm::UnitShape S{};
              if (C.na == 1 && system.isVirtualSite(C.atom[0])) continue;   // virtual sites are placed by ommSitePlace
              hU.push_back(omm::Unit{});
              omm::Unit& U_ = hU.back();
              S.na = C.na;
              S.nc = C.nc;
              S.water = C.water;
              S.dOH = C.dOH;
              S.dHH = C.dHH;
              std::vector<double> key = {(double)C.na, (double)C.nc, (double)C.water, C.dOH, C.dHH};
              for (int k = 0; k < 3; k++) { S.d2[k] = k < C.nc ? C.d2[k] : 0.0; key.push_back(S.d2[k]); }
              for (int t = 0; t < 4; t++) {
                  S.w[t] = t < C.na ? wv[C.atom[t]] : 0;
                  S.m[t] = S.w[t] != 0 ? 1 / S.w[t] : 0;
                  S.sw[t] = std::sqrt(S.w[t]);
                  key.push_back(S.w[t]);
                  U_.atom[t] = C.atom[t < C.na ? t : 0];
              }
              auto it = seen.find(key);
              if (it == seen.end()) {
                  it = seen.emplace(key, (int)hS.size()).first;
                  hS.push_back(S);
              }
              U_.shape = it->second;
          }
          nat.nU = (int)hU.size();
          nat.nSites = (int)hSites.size();
          nat.nLocal = (int)hLocal.size();
          nat.nSym = (int)hSym.size();
          if (nat.nSym) {
              CK(cudaMalloc(&nat.dSym, hSym.size() * sizeof(OmmSymSite)));
              CK(cudaMemcpy(nat.dSym, hSym.data(), hSym.size() * sizeof(OmmSymSite), cudaMemcpyHostToDevice));
          }
          if (nat.nLocal) {
              CK(cudaMalloc(&nat.dLocal, hLocal.size() * sizeof(OmmLocalSite)));
              CK(cudaMemcpy(nat.dLocal, hLocal.data(), hLocal.size() * sizeof(OmmLocalSite), cudaMemcpyHostToDevice));
          }
          if (nat.nSites) {
              CK(cudaMalloc(&nat.dSites, hSites.size() * sizeof(OmmSite)));
              CK(cudaMemcpy(nat.dSites, hSites.data(), hSites.size() * sizeof(OmmSite), cudaMemcpyHostToDevice));
          }
          nat.invM = cmFreq && total > 0 ? 1 / total : 0;   // no CMMotionRemover: no momentum removal
          CK(cudaMalloc(&nat.dU, hU.size() * sizeof(omm::Unit)));
          CK(cudaMemcpy(nat.dU, hU.data(), hU.size() * sizeof(omm::Unit), cudaMemcpyHostToDevice));
          // filled at each graph's start by ommLaneSlots
          if (nat.nU) CK(cudaMalloc(&nat.laneSlot, hU.size() * 4 * sizeof(int)));
          CK(cudaMalloc(&nat.dShape, hS.size() * sizeof(omm::UnitShape)));
          CK(cudaMemcpy(nat.dShape, hS.data(), hS.size() * sizeof(omm::UnitShape), cudaMemcpyHostToDevice));
          CK(cudaMalloc(&nat.x, n * sizeof(double3)));
          CK(cudaMalloc(&nat.v, n * sizeof(double3)));
          CK(cudaMalloc(&nat.f, n * sizeof(float4)));
          if (cu.getUseDoublePrecision()) CK(cudaMalloc(&nat.fD, n * sizeof(double4)));
          CK(cudaMalloc(&nat.P, (3 + 4 * omm::PBINS) * 8)); CK(cudaMemset(nat.P, 0, (3 + 4 * omm::PBINS) * 8));
          CK(cudaMalloc(&nat.flags, 2 * NFL * 4)); CK(cudaMemset(nat.flags, 0, 2 * NFL * 4));
          CK(cudaMalloc(&nat.bwork, 16));
          CK(cudaMemset(nat.bwork, 0, 16));
          CK(cudaMalloc(&nat.span, 4));
          CK(cudaMemset(nat.span, 0, 4));
          {
              std::vector<int> id(n);
              for (int i = 0; i < n; i++) id[i] = i;
              CK(cudaMalloc(&nat.ident, n * 4));
              CK(cudaMemcpy(nat.ident, id.data(), n * 4, cudaMemcpyHostToDevice));
          }
          CK(cudaDeviceGetAttribute(&nat.nSM, cudaDevAttrMultiProcessorCount, cu.getDeviceIndex()));
          {
              int perSM = 2048;
              CK(cudaDeviceGetAttribute(&perSM, cudaDevAttrMaxThreadsPerMultiProcessor, cu.getDeviceIndex()));
              // lanes per unit for this GPU and system (integrate.cuh)
              nat.lanes = omm::stepLanes(nat.nU, nat.nSM, perSM);
          }
          if (const char* e = std::getenv("OPENMM_OPT_LANES")) {
              const int l = std::atoi(e);
              if (l == 1 || l == 4) nat.lanes = l;
          }   // testing only: force either path on any system
      } }
    if (nh) {
        if (integ.nhChain > 8) throw OpenMMException("openmm-opt: a chain of at most 8 beads");
        static const double W1[] = {1.0}, W3[] = {0.828981543588751, -0.657963087177502, 0.828981543588751},
                            W5[] = {0.2967324292201065, 0.2967324292201065, -0.186929716880426, 0.2967324292201065,
                                0.2967324292201065},
                            W7[] = {0.78451361047756, 0.235573213359357, -1.17767998417887, 1.31518632068391,
                                -1.17767998417887, 0.235573213359357, 0.78451361047756};
        const double* W = integ.nhYS == 1 ? W1
            : integ.nhYS == 3             ? W3
            : integ.nhYS == 5             ? W5
            : integ.nhYS == 7             ? W7
                                          : nullptr;
        if (!W) throw OpenMMException("openmm-opt: the number of Yoshida-Suzuki weights must be 1, 3, 5 or 7");
        if (integ.nhMTS < 1) throw OpenMMException("openmm-opt: at least one multiple time step");
        // Degrees of freedom as OpenMM counts them: three per particle with mass, minus the constraints, minus three
        // with a CMMotionRemover.
        int massive = 0; for (int i = 0; i < n; i++) massive += system.getParticleMass(i) > 0;
        nhK.len = integ.nhChain;
        nhK.mts = integ.nhMTS;
        nhK.nys = integ.nhYS;
        nhK.ndof = 3 * massive - nc - (cmFreq ? 3 : 0);
        for (int k = 0; k < integ.nhYS; k++) nhK.w[k] = W[k];
        nhK.kT = kB * integ.getTemperature(); nhK.dt = (float)dt; nhK.freq = (float)integ.nhFrequency;
        // The chain's masses are ndof kT / freq^2 and kT / freq^2, so a zero temperature or frequency would divide by
        // zero.
        if (!(integ.getTemperature() > 0))
            throw OpenMMException("openmm-opt's NoseHooverIntegrator: the temperature must be above zero");
        if (!(integ.nhFrequency > 0))
            throw OpenMMException("openmm-opt's NoseHooverIntegrator: the collision frequency must be above zero");
        if (nhK.ndof <= 0)
            throw OpenMMException("openmm-opt's NoseHooverIntegrator: no degrees of freedom to thermostat");
        CK(cudaMalloc(&nhState, 17 * 8));
        CK(cudaMemset(nhState, 0, 17 * 8));
        {
            const double one = 1;
            CK(cudaMemcpy(nhState + 16, &one, 8, cudaMemcpyHostToDevice));
        }
        CK(cudaMalloc(&keBins, OMM_PBINS * 8)); CK(cudaMemset(keBins, 0, OMM_PBINS * 8));
    }
}

void IntegrateOmmLangevinMiddleKernel::oneStep(ContextImpl& context, const OmmLangevinMiddleIntegrator& integ,
    cudaStream_t st, int offset, bool captured, bool move, int next) {
    // One step. Outside a graph the step starts as in OpenMM's integrators, with the forces' updates (CMMotionRemover,
    // barostat). Inside a graph the CMMotionRemover's removal and the barostat's moves run on the device, and OpenMM's
    // barostat is not called.
    // When the engine's force is the context's only one, in mixed precision, with no virtual sites or big components,
    // the step kernel reads its forces straight from the engine's slots (OmmSlotForces), and when another step follows
    // in the graph (next; 2 means a barostat move) it writes that step's positions to the engine (OmmNextIn). This
    // avoids two separate passes over every atom (OmmForce.cu).
    OmmNextIn N; OmmSlotForces F;
    const bool own = captured && !cu.getUseDoublePrecision() &&
        !(shared->links.size() == 1 && shared->links[0]->nb->prm.dbl) && !big.ncomp && !grid.NC && !vsites &&
        shared->links.size() == 1 && shared->links[0]->nextIn && shared->links[0]->nextIn(N, next == 2);
    if (!own || !next) N = OmmNextIn{};
    if (own) { F.fslot = shared->links[0]->nb->fslot; F.slotOf = shared->links[0]->nb->inv; }
    if (!captured && baroOn()) {
        bool invalid = false;
        for (ForceImpl* fi : context.getForceImpls())
            if (fi != baro) fi->updateContextState(context, invalid);
        shared->baroMoved = false;
    } else if (!captured) {
        shared->baroMoved = false;
        context.updateContextState();
        if (baro) baroCalls++;
    } else if (cmFreq) {
        double4* velm = (double4*)cu.getVelm().getDevicePointer();
        ommMomentumBins<<<1, OMM_PBINS, 0, st>>>(momBins, mom, ctxStep, offset, cmFreq, offset > 0);
        if (offset == 0) ommMomentum<<<(n + 255) / 256, 256, 0, st>>>(n, velm, mom, ctxStep, offset, cmFreq);
    }
    // After a barostat move the buffer already holds this state's forces (OmmShared), and a rejected move only needs
    // the list restored to the old box. This does not hold with virtual sites, whose forces OpenMM redistributes at the
    // end of an evaluation, nor with a CustomNonbondedForce, whose forces OpenMM omits when asked only for the energy.
    if (!captured && shared->baroMoved && shared->baroForcesOk && graphable && !vsites && !pairForces) {
        if (shared->baroRejected) for (OmmLink* l : shared->links) l->listOnly(context);
    } else {
        if (own) shared->links[0]->noOut = true;
        if (move) shared->links[0]->beforeOut = [this](cudaStream_t s1) { baroHook(s1); };
        try {
            context.calcForcesAndEnergy(true, false, integ.getIntegrationForceGroups());
        } catch (...) {
            if (move) shared->links[0]->beforeOut = nullptr;
            if (own) shared->links[0]->noOut = false;
            throw;
        }
        if (move) shared->links[0]->beforeOut = nullptr;
        // not in the integration's force groups, so not evaluated
        if (own && shared->links[0]->noOut) { shared->links[0]->noOut = false; N = OmmNextIn{}; F = OmmSlotForces{}; }
    }
    // wait for the engine's forces, computed beside OpenMM's (OmmForce.cu)
    for (OmmLink* l : shared->links) if (l->pending) { CK(cudaStreamWaitEvent(st, l->done, 0)); l->pending = false; }
    // An accepted move: scale OpenMM's positions (after its bonded kernel has read them) and the step kernel's box.
    if (move) {
        const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer();
        if (cu.getUseDoublePrecision())
            ommBaroApply<double4><<<(n + 255) / 256, 256, 0, st>>>(
                n, (double4*)cu.getPosq().getDevicePointer(), atomIndex, baroMol, baroCentre, baroInv, baroS);
        else
            ommBaroApply<float4><<<(n + 255) / 256, 256, 0, st>>>(
                n, (float4*)cu.getPosq().getDevicePointer(), atomIndex, baroMol, baroCentre, baroInv, baroS);
        void* ic; CK(cudaGetSymbolAddress(&ic, omm::IC)); ommBaroIC<<<1, 1, 0, st>>>(baroS, (omm::IntegratorConsts*)ic);
    }
    const long long* force = (const long long*)cu.getLongForceBuffer().getDevicePointer();
    double4* velm = (double4*)cu.getVelm().getDevicePointer();
    // Nose-Hoover splits the step: phase 1 is the kick (then the chain from its kinetic energy), phase 2 the rest.
    for (int phase = nh ? 1 : 0; phase <= (nh ? 2 : 0); phase++) {
        const int cmf = captured && phase != 2 ? cmFreq : 0;
        double4* bins = captured && cmFreq && phase != 1 ? momBins : nullptr;
        if (cu.getUseDoublePrecision())
            ommIntegrate<double4><<<std::max(1, (nunits + 31) / 32), 32, 0, st>>>(nunits, units, internal,
                (double4*)cu.getPosq().getDevicePointer(), nullptr, velm, force, cu.getPaddedNumAtoms(), invm,
                stepCount, offset, mom, ctxStep, cmf, bins, phase, nhState ? nhState + 16 : nullptr, keBins);
        else
            ommIntegrate<float4><<<std::max(1, (nunits + 31) / 32), 32, 0, st>>>(nunits, units, internal,
                (float4*)cu.getPosq().getDevicePointer(), (float4*)cu.getPosqCorrection().getDevicePointer(), velm,
                force, cu.getPaddedNumAtoms(), invm, stepCount, offset, mom, ctxStep, cmf, bins, phase,
                nhState ? nhState + 16 : nullptr, keBins, N, F);
    if (big.ncomp || grid.NC) {   // big components, stepped beside the units
        const int pad = cu.getPaddedNumAtoms(); const bool dbl = cu.getUseDoublePrecision();
        void* posq = (void*)cu.getPosq().getDevicePointer();
        float4* corr = dbl ? nullptr : (float4*)cu.getPosqCorrection().getDevicePointer();
        if (big.ncomp) {
            if (dbl)
                ommBigStep<double4><<<big.ncomp, OMM_BIGT, bigShared, st>>>(big, internal, (double4*)posq, nullptr,
                    velm, force, pad, stepCount, offset, mom, ctxStep, cmf, bins, phase,
                    nhState ? nhState + 16 : nullptr, keBins);
            else
                ommBigStep<float4><<<big.ncomp, OMM_BIGT, bigShared, st>>>(big, internal, (float4*)posq, corr, velm,
                    force, pad, stepCount, offset, mom, ctxStep, cmf, bins, phase, nhState ? nhState + 16 : nullptr,
                    keBins);
        }
        if (grid.NC) {
            const int cb = (grid.NC + 255) / 256, ab = (grid.NA + 255) / 256;
            auto solve = [&](int ph) {
                ommGridStart<<<cb, 256, 0, st>>>(grid, ph);
                for (int k = 0; k <= grid.P[ph]; k++) {
                    ommGridRes<<<cb, 256, 0, st>>>(grid, ph, k);
                    if (k < grid.P[ph]) ommGridPass<<<cb, 256, 0, st>>>(grid, ph, k);
                }
                ommGridTail<<<1, 1024, 0, st>>>(grid, ph);
            };
            if (phase != 2) {
                if (dbl)
                    ommGridIn<double4><<<ab, 256, 0, st>>>(
                        grid, internal, (double4*)posq, nullptr, velm, force, pad, mom, ctxStep, offset, cmf);
                else
                    ommGridIn<float4><<<ab, 256, 0, st>>>(
                        grid, internal, (float4*)posq, corr, velm, force, pad, mom, ctxStep, offset, cmf);
                solve(0);
                if (phase == 1) ommGridKE<<<ab, 256, 0, st>>>(grid, keBins);
            }
            if (phase != 1) {
                ommGridMid<<<ab, 256, 0, st>>>(grid, stepCount, offset, phase == 2 ? nhState + 16 : nullptr);
                solve(1);
                if (dbl) ommGridOut<double4><<<ab, 256, 0, st>>>(grid, internal, (double4*)posq, nullptr, velm, bins);
                else ommGridOut<float4><<<ab, 256, 0, st>>>(grid, internal, (float4*)posq, corr, velm, bins);
            }
        }
    }

        if (phase == 1) switch (nhK.len) {
#define OMM_CHAIN(L) case L: ommChain<L><<<1, OMM_PBINS, 0, st>>>(nhK, keBins, nhState, nhState + 16); break;
            OMM_CHAIN(1) OMM_CHAIN(2) OMM_CHAIN(3) OMM_CHAIN(4) OMM_CHAIN(5) OMM_CHAIN(6) OMM_CHAIN(7) OMM_CHAIN(8)
#undef OMM_CHAIN
        }
    }
    // A step kernel that failed to launch (e.g. its block needs more registers than the device has) is an error, not
    // a silent no-op.
    CK(cudaGetLastError());
    cu.getIntegrationUtilities().computeVirtualSites();   // massless sites placed from their atoms' new positions
    if (captured) {   // record the step's end for the next step's forces (OmmShared's evPrev)
                      // The event is owned by this kernel and its CUDA context, because the shared record can outlive
                      // a context.
        if (!evPrev) CK(cudaEventCreateWithFlags(&evPrev, cudaEventDisableTiming));
        shared->evPrev = evPrev; CK(cudaEventRecord(evPrev, st)); shared->prevSet = true;
    }
    if (N.out) shared->links[0]->posIn = true;
    if (!captured) shared->evalsSinceStep = 0;
}

void IntegrateOmmLangevinMiddleKernel::execute(
    ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps) {
    try {
        executeIn(context, integ, steps);
    } catch (std::runtime_error& e) { throw OpenMMException(std::string("openmm-opt: ") + e.what()); }
}
void IntegrateOmmLangevinMiddleKernel::executeIn(
    ContextImpl& context, const OmmLangevinMiddleIntegrator& integ, int steps) {
    if (steps <= 0) return;   // OpenMM's step(0) does nothing; a negative count would rewind noiseUsed
    ContextSelector selector(cu);
    cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
    const double dt = integ.getStepSize();
    const double kT = 0.00831446261815324 * integ.getTemperature(), a = std::exp(-integ.getFriction() * dt);
    // setStepSize, setTemperature or setFriction since the last call, or another integrator in a CompoundIntegrator
    // wrote its own constants. The step kernels read these from constant memory, so the graphs need not be recaptured.
    if (dt != ic.dt || kT != ic.kT || a != ic.a || shared->constsOf != this) {
        if (nh && !(kT > 0))
            throw OpenMMException("openmm-opt's NoseHooverIntegrator: the temperature must be above zero");
        // the chain takes its step and kT as launch arguments
        if (nh && (dt != ic.dt || kT != nhK.kT)) { nhK.dt = (float)dt; nhK.kT = kT; dropGraphs(); }
        ic.dt = dt; ic.inv_dt = 1 / dt; ic.a = a; ic.kT = kT; ic.bn = std::sqrt(kT * (1 - a * a));
        CK(cudaMemcpyToSymbolAsync(omm::IC, &ic, sizeof ic, 0, cudaMemcpyHostToDevice, st)); shared->constsOf = this;
        icBox[0] = Vec3();   // forces the box to be written again below
    }
    relabel(st);   // positions set, or atoms reordered, since the last call
    gridSteps = steps;
    if (bigBuild) { std::vector<Vec3> p; context.getPositions(p); bigBuild(p); bigBuild = nullptr; }
    // setConstraintTolerance since the last call
    if (const double tol = integ.getConstraintTolerance(); (float)tol != ic.tol) {
        ic.tol = big.tol = grid.tol = (float)tol; gridPairs(tol);
        CK(cudaMemcpyToSymbolAsync(
            omm::IC, &ic.tol, sizeof ic.tol, offsetof(omm::IntegratorConsts, tol), cudaMemcpyHostToDevice, st));
        if (big.ncomp || grid.NC) dropGraphs();   // their kernels take it as a launch argument
    }
    if (barostat && !baro) for (ForceImpl* fi : context.getForceImpls()) if (&fi->getOwner() == baroForce) baro = fi;
    if (barostat && !baro) throw OpenMMException("openmm-opt: the System's barostat has no ForceImpl in the context");
    // setFrequency since the last call; 0 turns a barostat off, and OpenMM's own reads it every step
    if (barostat && graphable) {
        const int fq = baroKind == 0 ? static_cast<const MonteCarloBarostat*>(baroForce)->getFrequency()
            : baroKind == 1          ? static_cast<const MonteCarloAnisotropicBarostat*>(baroForce)->getFrequency()
            : baroKind == 2          ? static_cast<const MonteCarloMembraneBarostat*>(baroForce)->getFrequency()
                                     : static_cast<const MonteCarloFlexibleBarostat*>(baroForce)->getFrequency();
        if (fq != baroFreq) { dropGraphs(); baroFreq = fq; baroResync = true; }
    }
    if (barostat && spanMol < 0) {
        // Device moves keep each molecule rigid and do not re-evaluate bonded terms, so every angle, torsion and
        // compound bond must lie inside one molecule (OpenMM's molecules are defined by bonds and centroid bonds).
        const System& sys_ = context.getSystem(); const auto& mols = context.getMolecules(); std::vector<int> mo(n);
        for (size_t m = 0; m < mols.size(); m++) for (int a_ : mols[m]) mo[a_] = (int)m;
        spanMol = symSites ? 1 : 0;   // a SymmetrySite does not move rigidly with its molecule
        if (!shared->baroRigid) spanMol = 1;
        for (int i = 0; i < sys_.getNumForces(); i++)
            if (dynamic_cast<const RMSDForce*>(&sys_.getForce(i)))
                spanMol = 1;   // a top-level RMSDForce's energy changes with a move
                               // (inside a CustomCVForce it is evaluated at the trial)
        auto chk = [&](std::initializer_list<int> at) { for (int a_ : at) if (mo[a_] != mo[*at.begin()]) spanMol = 1; };
        for (int i = 0; i < sys_.getNumForces() && !spanMol; i++) {
            const Force& f = sys_.getForce(i); int p[8], q; double d[6]; std::vector<double> pv; std::vector<int> ps;
            if (auto* ha = dynamic_cast<const HarmonicAngleForce*>(&f))
                for (int k = 0; k < ha->getNumAngles(); k++) {
                    ha->getAngleParameters(k, p[0], p[1], p[2], d[0], d[1]);
                    chk({p[0], p[1], p[2]});
                }
            else if (auto* pt = dynamic_cast<const PeriodicTorsionForce*>(&f))
                for (int k = 0; k < pt->getNumTorsions(); k++) {
                    pt->getTorsionParameters(k, p[0], p[1], p[2], p[3], q, d[0], d[1]);
                    chk({p[0], p[1], p[2], p[3]});
                }
            else if (auto* rb = dynamic_cast<const RBTorsionForce*>(&f))
                for (int k = 0; k < rb->getNumTorsions(); k++) {
                    rb->getTorsionParameters(k, p[0], p[1], p[2], p[3], d[0], d[1], d[2], d[3], d[4], d[5]);
                    chk({p[0], p[1], p[2], p[3]});
                }
            else if (auto* cm = dynamic_cast<const CMAPTorsionForce*>(&f))
                for (int k = 0; k < cm->getNumTorsions(); k++) {
                    cm->getTorsionParameters(k, q, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
                    chk({p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]});
                }
            else if (auto* ca = dynamic_cast<const CustomAngleForce*>(&f))
                for (int k = 0; k < ca->getNumAngles(); k++) {
                    ca->getAngleParameters(k, p[0], p[1], p[2], pv);
                    chk({p[0], p[1], p[2]});
                }
            else if (auto* ct = dynamic_cast<const CustomTorsionForce*>(&f))
                for (int k = 0; k < ct->getNumTorsions(); k++) {
                    ct->getTorsionParameters(k, p[0], p[1], p[2], p[3], pv);
                    chk({p[0], p[1], p[2], p[3]});
                }
            // A one-particle compound bond that reads its coordinates (a restraint to a point) changes with a move;
            // multi-particle ones, read as differences, do not. Expression invariance is not checked beyond that.
            else if (auto* cc = dynamic_cast<const CustomCompoundBondForce*>(&f)) {
                if (cc->getNumParticlesPerBond() == 1 && usesXYZ(cc->getEnergyFunction())) spanMol = 1;
                for (int k = 0; k < cc->getNumBonds() && !spanMol; k++) {
                    cc->getBondParameters(k, ps, pv);
                    for (int a_ : ps)
                        if (mo[a_] != mo[ps[0]]) spanMol = 1;
                }
            }
            // Centroid bonds: the same rule for one-group bonds, and every group of a bond must lie in one molecule
            // (a one-group bond joins nothing into OpenMM's molecules).
            else if (auto* cg = dynamic_cast<const CustomCentroidBondForce*>(&f)) {
                if (cg->getNumGroupsPerBond() == 1 && usesXYZ(cg->getEnergyFunction())) spanMol = 1;
                std::vector<int> gm(cg->getNumGroups(), -2); std::vector<int> ga; std::vector<double> gw;
                for (int g = 0; g < cg->getNumGroups() && !spanMol; g++) {
                    cg->getGroupParameters(g, ga, gw);
                    for (int a_ : ga) {
                        if (gm[g] == -2) gm[g] = mo[a_];
                        else if (mo[a_] != gm[g]) spanMol = 1;
                    }
                }
                for (int k = 0; k < cg->getNumBonds() && !spanMol; k++) {
                    cg->getBondParameters(k, ps, pv);
                    for (int g : ps)
                        if (gm[g] != gm[ps[0]]) spanMol = 1;
                }
            }
        }
    }
    // React to what the user changed since the last call (OpenMM's stateChanged). New positions: the first steps are
    // taken directly so the force sees them and rebuilds its list. New parameters, which OpenMM's kernels take as
    // arguments: recapture. A new box: direct steps too, so the engine's force takes it (and recapture where a periodic
    // force takes the box as an argument).
    Vec3 bx[3]; context.getPeriodicBoxVectors(bx[0], bx[1], bx[2]);
    if (bx[0] != seenBox[0] || bx[1] != seenBox[1] || bx[2] != seenBox[2]) {
        warm = 0;
        if (!boxInGraphs || (periodicExt && !nativeOn())) dropGraphs();
    }
    // new positions: their span is checked again before the loop takes them
    if (integ.positionsChanged) { warm = 0; nat.chain = false; nat.checked = false; }
    // Steps taken by another integrator (in a CompoundIntegrator), or a step count set, since this kernel's last call:
    // the slots the last graph left no longer match the atoms, and OpenMM's barostat counted calls this kernel did not.
    // The next move is OpenMM's, and both counts restart from it.
    if (stepSeen >= 0 && context.getStepCount() != stepSeen) {
        warm = 0;
        nat.chain = false;
        if (baro) baroResync = true;
    }
    struct StepSeen {
        long long& s;
        ContextImpl& c;
        ~StepSeen() { s = c.getStepCount(); }
    } stepSeenAt{stepSeen, context};
    // the graphs hold the old groups' forces, and the native loop was built for them
    if (integ.getIntegrationForceGroups() != intGroups) {
        intGroups = integ.getIntegrationForceGroups(); dropGraphs(); warm = 0; nat.used = false;
        if (nat.why.empty())
            nat.why = "the integration's force groups changed since the Context was made or reinitialized";
    }
    // direct steps first: a force takes new values on a step it is called on
    if (integ.parametersChanged) { dropGraphs(); warm = 0; }
    // After updateParametersInContext or a parameter change, the native loop's bonded terms are reread before its next
    // graph. A CustomNonbondedForce in the engine's pass uses the engine force's exceptions as its exclusions, so
    // changed exceptions must still cover those exclusions (OpenMM's own cannot change exclusions in a Context).
    if (integ.systemChanged && pairForces) {
        const System& sy = context.getSystem();
        for (int i = 0; i < sy.getNumForces(); i++)
            if (dynamic_cast<const CustomNonbondedForce*>(&sy.getForce(i)) && !pairNative(sy.getForce(i), sy))
                throw OpenMMException(
                    "openmm-opt: the NonbondedForce's exceptions no longer cover the CustomNonbondedForce's exclusions, which openmm-opt computes from them - reinitialize the Context");
    }
    // the build drops the graphs if its arrays changed
    if (integ.systemChanged || integ.parametersChanged) nat.dirty = true;
    integ.positionsChanged = integ.parametersChanged = integ.systemChanged = false;
    // a timing does not span two calls, which would include the host's time between them
    tuneOn = integ.tuneList; if (tune.state == 1) tune.phase = 1;
    // The noise counter is the context's step count, so a run loaded from a checkpoint replays the same noise. It never
    // goes behind what has already been drawn (setState and setStepCount can move the step count back); it then runs
    // ahead by whole CMMotionRemover periods, because the native loop ties that phase to the counter.
    long long noise = context.getStepCount();
    if (integ.noiseUsed > noise) {
        const int period = std::max(1, cmFreq);
        noise += (integ.noiseUsed - noise + period - 1) / period * period;
    }
    integ.noiseUsed = noise + steps;
    const long long ctx0 = context.getStepCount(), noise0 = noise; const int steps0 = steps;
    if (ctx0 != devCtx || noise0 != devNoise) {
        const long long t = ctx0;
        CK(cudaMemcpyAsync(ctxStep, &t, 8, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(stepCount, &noise, 8, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
    }
    devCtx = devNoise = -1;   // unknown until this call ends normally
    while (steps > 0) {
        const void* pos = (const void*)cu.getPosq().getDevicePointer();
        const void* frc = (const void*)cu.getLongForceBuffer().getDevicePointer();
        if (pos != gPos || frc != gForce) { dropGraphs(); gPos = pos; gForce = frc; }
        context.getPeriodicBoxVectors(bx[0], bx[1], bx[2]);
        if (bx[0] != icBox[0] || bx[1] != icBox[1] || bx[2] != icBox[2]) setBoxConstants(bx, st);
        // the run's next graph: K steps, or with a barostat the steps up to its next move (0: this step moves it)
        int len = K;
        const bool dev = baroOn();
        // A call's last steps run as a graph of their length rather than one at a time, however few when a device
        // barostat move is due: a direct step leaves the move to the next graph, so one step per call would never move
        // the box.
        if (steps < len && (steps >= 4 || (dev && sinceMove % baroFreq == baroFreq - 1))) len = steps;
        if (barostat && !dev && !baroResync && integ.deviceBarostat && !baroSaid && warm >= 2) {
            baroSaid = true;
            fprintf(stderr,
                "openmm-opt: the barostat's moves are OpenMM's own, on steps taken directly (on the device: one of OpenMM's four Monte Carlo barostats - moving molecules rigidly - one openmm-opt force whole in the integration's groups, a CustomExternalForce only in openmm-opt's loop, every angle, torsion and compound bond inside one molecule, a box with room for the list's skins)\n");
        }
        if (dev && !baroS) baroSetup(context);
        if (baro && baroFreq > 0 && !dev)
            len = baroResync ? 0 : std::min<long long>(len, (baroFreq - (baroCalls + 1) % baroFreq) % baroFreq);
        // In the native loop, device moves happen on a graph's first step, where the re-sort at the start of each graph
        // has just rebuilt the list the move's trial needs (on the last step, the next graph's re-sort would rebuild it
        // again one step later). A graph is cut short to reach that point when K keeps the moves aligned: K a multiple
        // or a divisor of the barostat frequency.
        if (dev && len == K && graphable && warm >= 2 && (K % baroFreq == 0 || baroFreq % K == 0) && nativeOn()) {
            const int lead = (baroFreq - 1 - sinceMove % baroFreq) % baroFreq;
            if (lead > 0 && lead < len) len = lead;
        }
        // device moves: offset s of a graph moves when it is the baroFreq-th step since the last move
        const int phase = dev ? sinceMove % baroFreq : 0; const bool moves = dev && phase + len >= baroFreq;
        // a force that must be called directly (OmmForce.cu), or lists grown since the graphs were captured
        for (OmmLink* l : shared->links) if ((l->wantsDirect && l->wantsDirect()) || l->nb->listsStale) warm = 0;
        // a force joined, left or was rebuilt
        if (shared->generation != seenGeneration) { dropGraphs(); seenGeneration = shared->generation; }
        // An engine force's parameters changed. The native loop keeps its own copies of terms and charges, so take
        // direct steps first (which bring the charges in) and reread the terms.
        if (shared->paramGeneration != seenParam) {
            seenParam = shared->paramGeneration;
            if (nat.why.empty()) {
                nat.dirty = true;
                dropGraphs();
                warm = 0;
            }
        }   // charges reach the loop's positions only through a direct step
        // A periodic CustomExternalForce beside a barostat outside the native loop: OpenMM's kernel takes the box as a
        // launch argument, which a graph would freeze.
        const bool hostBox = ((barostat && periodicExt) || needLoop) && warm >= 2 && !nativeOn();
        if (hostBox && !hostBoxSaid && !(baroResync && baroFreq > 0)) {
            hostBoxSaid = true;
            std::string why;
            nativeOn(&why);
            fprintf(stderr, "openmm-opt: %s, outside openmm-opt's loop (%s): stepping one at a time\n",
                needLoop ? "a CustomCentroidBondForce, RMSDForce, CustomCVForce or CustomNonbondedForce"
                         : "a periodic CustomExternalForce beside the barostat",
                why.c_str());
        }
        if (graphable && !hostBox && warm >= 2 && len > 0 && steps >= len) {
            const bool native = nativeOn();   // the native loop's graphs re-sort at their start
            // Do not chain after the loop's arrays were rebuilt (a re-sort writes the slot-order parameters), nor into a
            // graph whose first step moves the box, which needs the re-sort's list.
            const bool chained = native && nat.chain && !nat.dirty && !(dev && phase == baroFreq - 1) &&
                shared->links.size() == 1 && *shared->links[0]->sinceSort == nat.sortAt;
            nat.chain = false;
            bool sortFirst = native && !chained;
            for (OmmLink* l : shared->links) sortFirst |= *l->sinceSort + len / 2 >= OMM_RESORT;
            const long long key =
                2LL * len + sortFirst + (dev ? (long long)(phase + 1) << 32 : 0) + (native ? 1LL << 62 : 0);
            if (native) {
                if (nat.dirty && nativeBuild(context, gs)) dropGraphs();
                if (!nat.live) nativeIn(gs);
                if (!nat.checked) {
                    nativeSpan(gs);
                    CK(cudaStreamSynchronize(gs));
                    nativeSpanRead();
                    nat.checked = true;
                    if (nat.off) {
                        nat.live = false;
                        continue;
                    }
                }   // positions are unchanged: nothing to write back
            } else nativeOut(gs);
            if (moves) baroUpload(context, st);
            std::vector<int> since; for (OmmLink* l : shared->links) since.push_back(*l->sinceSort);
            cudaGraphExec_t& graph = graphs[key]; const bool capturedNow = !graph;
            if (!graph) {
                // the count as the capture reads it: a re-sort at the first step, or none
                for (OmmLink* l : shared->links) *l->sinceSort = sortFirst ? OMM_RESORT - 1 : -1000000;
                // Capture len steps with OpenMM's force evaluation from OpenMM's stream. A force that synchronises or
                // reads back on the host breaks the capture, and steps are then taken one at a time from here on.
                cudaGraph_t g = nullptr; bool ok = true;
                // the shear bound, from the graph's first re-sort on
                if (dev && baroKind == 3) shared->links[0]->nb->imgMax = &baroS->imgM;
                // size the capture's buffers beforehand: no allocation or free inside a capture
                if (dev) baroSize();
                if (native) nativeSize(*shared->links[0]->nb);
                // OpenMM works on the legacy default stream, which cannot be captured. For the capture its current
                // queue points at our stream, which is blocking and so ordered with the default stream; the graph runs
                // there.
#ifdef OMMOPT_NO_QUEUE
                cu.setCurrentStream((CUstream)gs);
#else
                cu.setCurrentQueue(gq);
#endif
                {   // if the capture cannot begin, give OpenMM its queue back before raising
                    const cudaError_t eb = cudaStreamBeginCapture(gs, cudaStreamCaptureModeRelaxed);
                    if (eb != cudaSuccess) {
#ifdef OMMOPT_NO_QUEUE
                        cu.restoreDefaultStream();
#else
                        cu.restoreDefaultQueue();
#endif
                        CK(eb);
                    }
                }
                // the engine's forces leave out what the constraints take (OmmForce.cu)
                shared->dynamicsOnly = true; shared->prevSet = false;
                try {
                    if (native) nativeCapture(len, gs, dev, phase, sortFirst);
                    else {
                    for (int s = 0; s < len; s++) {
                        const bool mv = dev && (phase + s) % baroFreq == baroFreq - 1;
                        // the step after a move rebuilds the list (built for the old box) if the move was accepted
                        if (dev && s > 0 && (phase + s - 1) % baroFreq == baroFreq - 1)
                            shared->links[0]->relistIf = &baroS->accept;
                        const int next = s + 1 < len ? (dev && (phase + s + 1) % baroFreq == baroFreq - 1 ? 2 : 1) : 0;
                        try {
                            oneStep(context, integ, gs, s, true, mv, next);
                        } catch (...) {
                            if (dev) shared->links[0]->relistIf = nullptr;
                            throw;
                        }
                        if (dev) shared->links[0]->relistIf = nullptr;
                    }
                    ommAdvance<<<1, 1, 0, gs>>>(stepCount, ctxStep, len);
                    }
                } catch (std::exception& ex) {
                    ok = false;
                    fprintf(stderr, "openmm-opt: capturing a step: %s\n", ex.what());
                }
                shared->dynamicsOnly = false;
                shared->prevSet = false;
                for (OmmLink* l : shared->links) {
                    l->pending = false;
                    l->posIn = false;
                }
                const cudaError_t e = cudaStreamEndCapture(gs, &g);
#ifdef OMMOPT_NO_QUEUE
                cu.restoreDefaultStream();
#else
                cu.restoreDefaultQueue();
#endif
                // The native loop below NATIVE_PRIORITY_MIN atoms is instantiated without stream priorities: with them
                // the mesh kernels run beside the pair kernels and both slow down.
                if (!ok || e != cudaSuccess ||
                    instantiateGraph(&graph, g, !(native && n < NATIVE_PRIORITY_MIN)) != cudaSuccess) {
                    cudaGetLastError(); if (g) cudaGraphDestroy(g); graphs.erase(key); dropGraphs(); graphable = false;
                    for (size_t i = 0; i < since.size(); i++) *shared->links[i]->sinceSort = since[i];
                    fprintf(stderr, "openmm-opt: a force cannot be captured into a graph; stepping one at a time\n");
                    continue;
                }
                CK(cudaGraphDestroy(g));
            }
            CK(cudaGraphLaunch(graph, gs)); nat.used = native;
            const bool tuning = tuneOn && tune.state < 2 && len == K && (tuneNpt || !baro) &&
                shared->links.size() == 1 && shared->links[0]->tunable && shared->links[0]->tunable();
            for (size_t i = 0; i < since.size(); i++)
                *shared->links[i]->sinceSort = sortFirst
                    ? (native ? len - 1 : (len - 1) % OMM_RESORT)
                    : since[i] + len;   // the native loop re-sorts only at a graph's start
            if (moves) {
                // A move on the graph's last step: the list must be rebuilt by whatever step follows an accepted move,
                // so force a re-sort there either way.
                if ((phase + len) % baroFreq == 0) *shared->links[0]->sinceSort = OMM_RESORT;
                baroStale = true; shared->links[0]->nb->deviceBox = true;   // see Nonbonded::mirrorDeviceBox
            }
            if (dev) sinceMove = (phase + len) % baroFreq;
            if (native) { nat.chain = len % 2 == 0; nat.sortAt = *shared->links[0]->sinceSort; }
            // the barostat's calls for these steps only count; the next one that moves is this run's next step
            if (baro && !dev) {
                bool invalid = false; shared->baroMoved = false;
                for (int s = 0; s < len; s++) baro->updateContextState(context, invalid); baroCalls += len;
                if (shared->baroMoved)
                    throw OpenMMException(
                        "openmm-opt: the barostat moved the box on a call that only counts (its frequency is not what its Force says)");
            }
            // Check the force's overflow flags (a list or spread tile past its room) every few graphs, since it
            // synchronises.
            ++launches; sinceCheck += len;
            // Testing only (OPENMM_OPT_CHECK_EACH): check the flags after every graph and report the step and the
            // list-tuning state with a blown run's error, to locate where a NaN begins.
            const bool checkNow = !shared->links.empty() && (sinceCheck >= 4 * K || checkEach);
            if (checkEach && checkNow) {
                CK(cudaStreamSynchronize(gs)); int z = 0;
                CK(cudaMemcpy(&z, shared->links[0]->nb->blown, 4, cudaMemcpyDeviceToHost));
                const bool ci = tune.i < tune.cand.size();
                if (z)
                    fprintf(stderr,
                        "openmm-opt: blown in the graph of steps %lld-%lld (list timing: state %d stage %d candidate %zu, "
                        "skins %.3f / %.3f cap %d, applied at step %lld; warm %d)\n",
                        (long long)context.getStepCount(), (long long)context.getStepCount() + len, tune.state,
                        tune.stage, tune.i, ci ? tune.cand[tune.i][0] : 0.0, ci ? tune.cand[tune.i][1] : 0.0,
                        ci ? (int)tune.cand[tune.i][2] : 0, tune.appliedAt, warm);
            }
            if (checkNow) {
                sinceCheck = 0; CK(cudaStreamSynchronize(gs));
                if (spanDue) { spanDue = false; nativeSpanRead(); }   // a previous call's span, read with the flags
                for (OmmLink* l : shared->links) {
                    l->nb->checkFlags("OmmLangevinMiddleIntegrator");
                    if (l->nb->listsStale) {
                        shared->generation++;
                        warm = 0;
                    }
                }   // a list grew: direct steps let the force rebuild it, then graphs are recaptured
            }
            // Copy the box the moves left to the host's mirrors every few graphs (this synchronises), before a direct
            // step, and at the call's end. Until then the device's box is ahead of the host's, which nothing between
            // graphs reads, except OpenMM's atom reordering when its own utilities use a cutoff (then every graph).
            if (baroStale &&
                ((cu.getNonbondedUtilities().getUseCutoff() && !native) || checkNow || warm < 2 || baroNear))
                baroCatchUp(context, st);
            context.setTime(context.getTime() + len * dt);
            context.setStepCount(context.getStepCount() + len);
            steps -= len;
            // OpenMM's arrays are not the native loop's: for the loop, OpenMM's atoms are reordered (and molecules
            // wrapped) only on direct steps.
            if (!native) {
                cu.reorderAtoms();
                if (cu.getAtomsWereReordered()) {
                    relabel(st);
                    warm = 0;
                    nat.chain = false;
                }
            }
            // as the run's last step would have left it (OmmForce.cu)
            for (OmmLink* l : shared->links) *l->seenReorder = cu.getStepsSinceReorder() - 1;
            stepNow = context.getStepCount();
            if (tuning) {
                if (tune.state == 0) {
                    int c; shared->links[0]->getList(tune.base[0], tune.base[1], c); tune.base[2] = c;
                    tune.state = 1; tune.bestC = tune.base; tuneRing(tune.base, true); tuneApply(tune.cand[0]);
                } else tuneAfterGraph(capturedNow, len);
            }
            continue;
        } else {
            // a step on OpenMM's arrays: the next graph re-sorts
            baroCatchUp(context, st); nativeOut(gs); nat.chain = false;
            // A move due in a call that ends before any graph (e.g. parameters or positions set every step or two) is
            // made by OpenMM's barostat.
            if (dev && sinceMove == baroFreq - 1 && warm + steps <= 2) {
                bool invalid = false;
                for (int s = 0; s < baroFreq; s++) baro->updateContextState(context, invalid);
                sinceMove = -1;
            }
            oneStep(context, integ, st, 0, false); ommAdvance<<<1, 1, 0, st>>>(stepCount, ctxStep, 1);
            // counted from the first step, before the engine's force exists to confirm it can take the moves
            if (devBaroOk && sinceMove < baroFreq - 1) sinceMove++;
            if (baroResync && shared->baroMoved) { baroResync = false; baroCalls = sinceMove = 0; }
            context.setTime(context.getTime() + dt); context.setStepCount(context.getStepCount() + 1); steps--; warm++;
            // the box the engine's force took on this step
            context.getPeriodicBoxVectors(seenBox[0], seenBox[1], seenBox[2]);
        }
        cu.reorderAtoms(); if (cu.getAtomsWereReordered()) relabel(st);
        // a direct step comes next, so the force sees the reordering
        if (cu.getAtomsWereReordered()) { warm = 0; nat.chain = false; }
    }
    baroCatchUp(context, st);
    // Copy the loop's positions and velocities out without waiting: OpenMM's own work (a State's copies) is on the
    // legacy default stream, which is ordered after gs because gs is a blocking stream. Their span and the force's
    // flags are read every 4 K steps, as inside a call; with shorter calls, at the end of the call that reaches it.
    if (nat.live) { nativeOut(gs); spanDue = true; }
    // a long call can afford the wait
    const bool due = sinceCheck >= 4 * K || launches == 0 || !graphable || warm < 2 || steps0 >= 4 * K;
    if (big.ncomp || grid.NC) { CK(cudaStreamSynchronize(st)); CK(cudaStreamSynchronize(gs)); checkBig(); }
    if (grid.NC) {   // give a solve two more pass pairs if its tail ran in over a tenth of this call's steps
        int tl[2]; CK(cudaMemcpy(tl, grid.tail, 8, cudaMemcpyDeviceToHost)); bool more = false;
        for (int ph = 0; ph < 2; ph++) {
            if (gridSteps >= 50 && (tl[ph] - gridTail[ph]) * 10 > gridSteps && grid.P[ph] < OMM_GRIDW - 3) {
                grid.P[ph] += 2;
                more = true;
            }
            gridTail[ph] = tl[ph];
        }
        if (more) dropGraphs();
    }
    if (due) {
        CK(cudaStreamSynchronize(gs));
        if (spanDue) { spanDue = false; nativeSpanRead(); }
        if (launches) {
            sinceCheck = 0;
            for (OmmLink* l : shared->links) {
                l->nb->checkFlags("OmmLangevinMiddleIntegrator");
                if (l->nb->listsStale) {
                    shared->generation++;
                    warm = 0;
                }
            }
        }   // as in the loop: graphs hold the old lists
    }
    devCtx = ctx0 + steps0; devNoise = noise0 + steps0;
}

double IntegrateOmmLangevinMiddleKernel::kineticEnergy() {
    ContextSelector selector(cu);
    cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
    CK(cudaMemsetAsync(ke, 0, 8, st));
    ommKinetic<<<(n + 255) / 256, 256, 0, st>>>(n, (const double4*)cu.getVelm().getDevicePointer(), ke);
    double e; CK(cudaMemcpyAsync(&e, ke, 8, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    return e;
}
