// IntegrateOmmLangevinMiddleKernel's setup and stepping: initialize, oneStep, execute and the graphs, kineticEnergy.
// (part of OmmIntegrator.cuh, included there inside namespace OmmPlugin after its includes: not a standalone header)

void IntegrateOmmLangevinMiddleKernel::initialize(const System& system, const OmmLangevinMiddleIntegrator& integ) {
    // (an integrator's kernel initialises the context's arrays: OpenMM's own do)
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
    // constraint clusters (connected components of the constraint graph): waters (SETTLE) and stars (SHAKE), as
    // omm-md's
    std::vector<int> parent(n); for (int i = 0; i < n; i++) parent[i] = i;
    std::function<int(int)> root = [&](int a) { while (parent[a] != a) a = parent[a] = parent[parent[a]]; return a; };
    std::vector<int> ci, cj; std::vector<double> cd;
    for (int k = 0; k < system.getNumConstraints(); k++) {
        int p, q; double d; system.getConstraintParameters(k, p, q, d);
        if (mass[p] == 0 && mass[q] == 0) continue;   // (two fixed atoms: left out, as OpenMM leaves it)
        ci.push_back(p); cj.push_back(q); cd.push_back(d); parent[root(p)] = root(q);
    }
    const int nc = ci.size();
    // a component that is not a water or a star (AllBonds' chains, HAngles' triangles) is a 'big' one: ommBigStep's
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
          if (cna[r] == 3 && cnc[r] == 3) {   // a water: an oxygen and two hydrogens of one mass, two equal O-H lengths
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
    // the big components' arrays
    { std::vector<int> compOf(n, -1), order; int ncomp = 0;
      // the components that are a block each first (ommBigStep: those that fit one's shared memory, or all by
      // constraint_kernel='block'), then the others (ommGrid*). A block where it fits: many components are many blocks
      // side by side, each done when it is done (Cellulose's 108 chains: 123 ns/day in blocks, 86 on the grid, where
      // every component takes the passes the worst needs); one component is about the same either way (DHFR: the grid
      // 2-10% ahead in most settings, 4% behind at 4 fs)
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
          // (the rest at the first step: K takes the structure's angles where they are not the force field's)
          const System* sysp = &system; const double tolC = integ.getConstraintTolerance();
          bigBuild = [=](const std::vector<Vec3>& pos) mutable {
          const size_t NA = atom.size(), NC = ca.size();
          // K: the inverse of the coupling matrix at the reference angles - where two constraints share an atom, the
          // angle a third constraint between their other atoms fixes, else the HarmonicAngleForce term's (OpenMM's CCMA
          // makes those choices) - unless the structure's own angle, at the first step, is more than 0.12 in its cosine
          // from that, and then the structure's: a ring's angles are not its force field's equilibrium ones (a
          // histidine's five: 120 degrees each by the force field, 105-110 in the ring), and with those K was wrong
          // exactly there - the rings' constraints were the last to converge, 0.37 a pass where the rest were 0.2
          // (DHFR: 4.5 position passes a step to 3, 5.2 velocity passes to 4.5). Under 0.12 the difference is the
          // structure's thermal motion, and the force field's angle is the better mean (every angle from the structure:
          // HAngles 10 velocity passes for 6). M_cj = delta + w_shared S_c S_j cos(angle).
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
                  { double v1[3], v2[3], n1 = 0, n2 = 0, dt = 0;   // (the angle as the structure has it)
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
              // reverse Cuthill-McKee, a banded Cholesky factor, a column of the inverse a constraint
              std::vector<int> perm, pos(N, -1); perm.reserve(N);
              { std::vector<char> seen(N, 0);
                for (int s0 = 0; s0 < N; s0++) { if (seen[s0]) continue;
                    int start = s0;
                    for (int pass = 0; pass < 2; pass++) {   // a far node of the start's: a narrower band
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
          // the kernel's arrays. A component's atoms and constraints start at a multiple of 32 (a warp's 32 are a group
          // of K's layout, and of the atoms' constraints'); the constraints are numbered by their rows' lengths, the
          // atoms (in the shared arrays) by their constraints' number, the longest first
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
          // (shared: the atoms' corrections, the residuals, the constraints' corrections - and under them, the atoms'
          // positions in double)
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
              for (int c = 0; c < N; c++) newOf[ord[c]] = c;   // (the place in the component)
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
          // the components past a block: ommGrid*'s arrays, the same K (its rows a group of 32 constraints at a time)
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
                  // x_a - x_b's correction: + w_a sum over a's constraints, - w_b over b's (each +-F by its end there)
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
    // (0: a fresh seed, as OpenMM's)
    ic.seed = integ.getRandomNumberSeed() ? (unsigned)integ.getRandomNumberSeed() : (unsigned)std::random_device{}();
    ic.tol = (float)integ.getConstraintTolerance();
    Vec3 a, b, c; system.getDefaultPeriodicBoxVectors(a, b, c);
    // (wrapv: a cluster split by the box)
    ic.L[0] = a[0]; ic.L[1] = b[1]; ic.L[2] = c[2]; for (int k = 0; k < 3; k++) ic.invL[k] = 1 / ic.L[k];
    ic.off[0] = b[0]; ic.off[1] = c[0]; ic.off[2] = c[1];
    CK(cudaMemcpyToSymbol(omm::IC, &ic, sizeof ic)); shared->constsOf = this;
    // a run of steps can be one graph only if every force evaluates on the device alone and keeps no state between
    // steps a graph would freeze: the forces known to (the bonded, the custom bonded and external ones, omm's), the
    // CMMotionRemover, which the graph does itself, and a MonteCarloBarostat, whose moves are on steps taken directly.
    // Anything else - another barostat, OpenMM's NonbondedForce (its list checks its size on the host), a force from
    // another plugin - and the steps are taken one at a time, OpenMM's way.
    for (int i = 0; i < system.getNumForces(); i++) {
        const Force& f = system.getForce(i);
        if (auto* cm = dynamic_cast<const CMMotionRemover*>(&f)) { cmFreq = std::max(1, cm->getFrequency()); continue; }
        if (asOmm(&f, &cu)) ommGroups |= 1 << f.getForceGroup();
        // (OpenMM's four Monte Carlo barostats count their calls the same way and move the box through the same kernel;
        // two in one System, or one with frequency 0, and the steps are taken one at a time)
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
        // (a CustomExternalForce: its energy is not a rigid molecule's to keep, and periodic it takes the box as a
        // launch argument - both omm-md's loop's own kernel's to take; outside the loop the barostat's moves are
        // OpenMM's, and with a periodic one the steps are taken one at a time: executeIn)
        if (dynamic_cast<const CustomExternalForce*>(&f)) {
            externalForce = true;
            if (f.usesPeriodicBoundaryConditions()) periodicExt = true;
        }
        // (a CustomCentroidBondForce: a kernel of omm-md's loop's; OpenMM's own is not known to run in a graph -
        // outside the loop the steps are taken one at a time)
        else if (dynamic_cast<const CustomCentroidBondForce*>(&f) || dynamic_cast<const RMSDForce*>(&f) ||
            cvNative(f)) {
            needLoop = true;
            continue;
        }
        // (a CustomNonbondedForce the loop takes: OpenMM's own keeps a list of its utilities' - the host between steps)
        else if (pairNative(f, system)) {
            needLoop = true;
            pairForces = true;
            continue;
        } else if ((dynamic_cast<const CustomGBForce*>(&f) || dynamic_cast<const GBSAOBCForce*>(&f)) &&
            shared->deviceForces.count(&f))
            continue;   // (a CustomGBForce or GBSAOBCForce in omm's own kernels: OmmGB.cuh - on the device alone)   //
                        // (a CustomCVForce of the loop's kinds: OpenMM evaluates its expression on the host)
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
    // omm-md's loop in the graphs (Native): what the System must be for it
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
#ifndef OMMOPT_NO_SYMSITE   // (SymmetrySite: newer OpenMM only)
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
          // (every frequency: the step's start zeroes the momentum it removes on the steps between)
          if (auto* cm = dynamic_cast<const CMMotionRemover*>(&f)) continue;
          if (&f == baroForce) continue;   // (the barostat, its moves on the device: nativeOn)
          if (asOmm(&f, &cu)) ommForces++;
          else if (!dynamic_cast<const HarmonicBondForce*>(&f) && !dynamic_cast<const HarmonicAngleForce*>(&f) &&
              !dynamic_cast<const PeriodicTorsionForce*>(&f) && !dynamic_cast<const CMAPTorsionForce*>(&f) &&
              !dynamic_cast<const RBTorsionForce*>(&f) && !dynamic_cast<const CustomExternalForce*>(&f) &&
              !dynamic_cast<const CustomBondForce*>(&f) && !dynamic_cast<const CustomAngleForce*>(&f) &&
              !dynamic_cast<const CustomTorsionForce*>(&f) && !dynamic_cast<const CustomCompoundBondForce*>(&f) &&
              !dynamic_cast<const CustomCentroidBondForce*>(&f) && !dynamic_cast<const RMSDForce*>(&f) &&
              !cvNative(f) && !pairNative(f, system))
              no("the System's " + f.getName());
          // (a force outside the integration's groups is no part of the step - but a barostat's move takes every
          // force's energy: one whose energy a move changes keeps the loop off beside a barostat)
          if (!((groups >> f.getForceGroup()) & 1) &&
              (asOmm(&f, &cu) ||
                  (baroForce &&
                      (dynamic_cast<const CustomExternalForce*>(&f) || dynamic_cast<const CustomCVForce*>(&f) ||
                          dynamic_cast<const RMSDForce*>(&f) || dynamic_cast<const CustomNonbondedForce*>(&f)))))
              no("a force outside the integration's force groups");
      }
      if (ommForces != 1) no("not one force openmm-opt computes in the System");
      if (nat.why.empty()) {
          // the step kernel's units, compact (integrate.cuh's Unit and UnitShape; md.cu)
          std::vector<omm::Unit> hU;
          std::vector<omm::UnitShape> hS;
          std::map<std::vector<double>, int> seen;
          double total = 0;
          for (int i = 0; i < n; i++) total += mass[i];
          for (int u = 0; u < nunits; u++) {
              const omm::Cluster& C = hc[u]; omm::UnitShape S{};
              if (C.na == 1 && system.isVirtualSite(C.atom[0])) continue;   // (a site: ommSitePlace's)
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
          nat.invM = cmFreq && total > 0 ? 1 / total : 0;   // (no CMMotionRemover: no removal)
          CK(cudaMalloc(&nat.dU, hU.size() * sizeof(omm::Unit)));
          CK(cudaMemcpy(nat.dU, hU.data(), hU.size() * sizeof(omm::Unit), cudaMemcpyHostToDevice));
          // (filled at each graph's start: ommLaneSlots)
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
              // (lanes a unit for this GPU and system: integrate.cuh)
              nat.lanes = omm::stepLanes(nat.nU, nat.nSM, perSM);
          }
          if (const char* e = std::getenv("OPENMM_OPT_LANES")) {
              const int l = std::atoi(e);
              if (l == 1 || l == 4) nat.lanes = l;
          }   // (tests only: either path on any system - the one another GPU would choose)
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
        // (OpenMM's count: three a particle with mass, less the constraints, less three with a CMMotionRemover)
        int massive = 0; for (int i = 0; i < n; i++) massive += system.getParticleMass(i) > 0;
        nhK.len = integ.nhChain;
        nhK.mts = integ.nhMTS;
        nhK.nys = integ.nhYS;
        nhK.ndof = 3 * massive - nc - (cmFreq ? 3 : 0);
        for (int k = 0; k < integ.nhYS; k++) nhK.w[k] = W[k];
        nhK.kT = kB * integ.getTemperature(); nhK.dt = (float)dt; nhK.freq = (float)integ.nhFrequency;
        // (the chain's masses are ndof kT / freq^2 and kT / freq^2: none at all - a division by zero, NaN in every
        // velocity)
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
    // the step's start as OpenMM's integrators take it: the forces' updates (a CMMotionRemover, a barostat), or inside
    // a graph the CMMotionRemover's removal on the device (the barostat's moves on the device: OpenMM's barostat is not
    // called - the other forces' updates as ContextImpl makes them) omm's force, when it is the context's one and every
    // atom is a unit's, with nothing moving atoms or forces behind the step kernel (single or mixed precision; no
    // virtual sites): its forces are read by the step kernel from the engine's slots - no ommOut - and, when a step
    // follows in the graph (next; 2: a barostat's move), that step's positions go to the engine from the step kernel -
    // no ommIn (OmmForce.cu: OmmSlotForces, OmmNextIn). Both kernels were passes over every atom alone on the device,
    // 39 and 19 us of Cellulose's step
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
    // (after a barostat's move the buffer holds this state's forces already - OmmShared - and a rejected move leaves
    // only the list to bring back to the old box; not with virtual sites, whose forces OpenMM moves at an evaluation's
    // end, nor with a CustomNonbondedForce, whose forces it leaves out when asked for the energy alone)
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
        // (not in the integration's force groups: not evaluated)
        if (own && shared->links[0]->noOut) { shared->links[0]->noOut = false; N = OmmNextIn{}; F = OmmSlotForces{}; }
    }
    // (omm's forces, beside OpenMM's: OmmForce.cu)
    for (OmmLink* l : shared->links) if (l->pending) { CK(cudaStreamWaitEvent(st, l->done, 0)); l->pending = false; }
    // (an accepted move: OpenMM's positions scaled - after its bonded kernel has read them - and the step kernel's box)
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
    // (Nose-Hoover: the kick, the chain from its kinetic energy, the rest of the step - phases 1 and 2)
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
    if (big.ncomp || grid.NC) {   // (the components past a water or a star: their step, beside the units')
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
    // (a step kernel that could not be launched - its block past the device's registers - is an error here, not a run
    // that integrates nothing)
    CK(cudaGetLastError());
    cu.getIntegrationUtilities().computeVirtualSites();   // (massless sites placed from their atoms' new positions)
    if (captured) {   // (the step's end, for the next step's forces to start from: OmmShared's evPrev - this kernel's
                      // event, made in its CUDA context and gone with it: the shared record outlives a context, and a
                      // later one at the same address found the old context's event there - a crash in a suite's 30th
                      // case)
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
    if (steps <= 0) return;   // (OpenMM's step(0) does nothing; a negative count would take noiseUsed back)
    ContextSelector selector(cu);
    cudaStream_t st = (cudaStream_t)cu.getCurrentStream();
    const double dt = integ.getStepSize();
    const double kT = 0.00831446261815324 * integ.getTemperature(), a = std::exp(-integ.getFriction() * dt);
    // setStepSize, setTemperature or setFriction since the last call, or another of a CompoundIntegrator's wrote its
    // own: the step kernels read these from constant memory, so the graphs need not be captured again
    if (dt != ic.dt || kT != ic.kT || a != ic.a || shared->constsOf != this) {
        if (nh && !(kT > 0))
            throw OpenMMException("openmm-opt's NoseHooverIntegrator: the temperature must be above zero");
        // (the chain takes its step and kT as launch arguments)
        if (nh && (dt != ic.dt || kT != nhK.kT)) { nhK.dt = (float)dt; nhK.kT = kT; dropGraphs(); }
        ic.dt = dt; ic.inv_dt = 1 / dt; ic.a = a; ic.kT = kT; ic.bn = std::sqrt(kT * (1 - a * a));
        CK(cudaMemcpyToSymbolAsync(omm::IC, &ic, sizeof ic, 0, cudaMemcpyHostToDevice, st)); shared->constsOf = this;
        icBox[0] = Vec3();   // (the box written again below)
    }
    relabel(st);   // (positions set, or the atoms reordered, since the last call)
    gridSteps = steps;
    if (bigBuild) { std::vector<Vec3> p; context.getPositions(p); bigBuild(p); bigBuild = nullptr; }
    // (setConstraintTolerance since the last call)
    if (const double tol = integ.getConstraintTolerance(); (float)tol != ic.tol) {
        ic.tol = big.tol = grid.tol = (float)tol; gridPairs(tol);
        CK(cudaMemcpyToSymbolAsync(
            omm::IC, &ic.tol, sizeof ic.tol, offsetof(omm::IntegratorConsts, tol), cudaMemcpyHostToDevice, st));
        if (big.ncomp || grid.NC) dropGraphs();   // (their kernels take it as a launch argument)
    }
    if (barostat && !baro) for (ForceImpl* fi : context.getForceImpls()) if (&fi->getOwner() == baroForce) baro = fi;
    if (barostat && !baro) throw OpenMMException("openmm-opt: the System's barostat has no ForceImpl in the context");
    // (setFrequency since the last call - 0 turns a barostat off: OpenMM's own reads it every step)
    if (barostat && graphable) {
        const int fq = baroKind == 0 ? static_cast<const MonteCarloBarostat*>(baroForce)->getFrequency()
            : baroKind == 1          ? static_cast<const MonteCarloAnisotropicBarostat*>(baroForce)->getFrequency()
            : baroKind == 2          ? static_cast<const MonteCarloMembraneBarostat*>(baroForce)->getFrequency()
                                     : static_cast<const MonteCarloFlexibleBarostat*>(baroForce)->getFrequency();
        if (fq != baroFreq) { dropGraphs(); baroFreq = fq; baroResync = true; }
    }
    if (barostat && spanMol < 0) {
        // the device's moves keep each molecule rigid and evaluate no bonded term again: every angle, torsion and
        // compound bond must then be inside one molecule (bonds and centroid bonds make OpenMM's molecules)
        const System& sys_ = context.getSystem(); const auto& mols = context.getMolecules(); std::vector<int> mo(n);
        for (size_t m = 0; m < mols.size(); m++) for (int a_ : mols[m]) mo[a_] = (int)m;
        spanMol = symSites ? 1 : 0;   // (a SymmetrySite is not its molecule's rigid part: a move's are OpenMM's)
        if (!shared->baroRigid) spanMol = 1;
        for (int i = 0; i < sys_.getNumForces(); i++)
            if (dynamic_cast<const RMSDForce*>(&sys_.getForce(i)))
                spanMol = 1;   // (an RMSDForce of the System's own: its energy changes with a move - as a
                               // CustomCVForce's variable it is taken at the trial)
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
            // (a one-particle compound bond reading its coordinates - a restraint to a point - changes with a move; one
            // over several, read as differences, does not: an expression's invariance is not checked past that)
            else if (auto* cc = dynamic_cast<const CustomCompoundBondForce*>(&f)) {
                if (cc->getNumParticlesPerBond() == 1 && usesXYZ(cc->getEnergyFunction())) spanMol = 1;
                for (int k = 0; k < cc->getNumBonds() && !spanMol; k++) {
                    cc->getBondParameters(k, ps, pv);
                    for (int a_ : ps)
                        if (mo[a_] != mo[ps[0]]) spanMol = 1;
                }
            }
            // (centroid bonds: the same for a one-group bond, and every group of a bond inside one molecule - OpenMM's
            // molecules need not join them: a one-group bond joins nothing)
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
    // what a user changed since the last call (OpenMM tells the integrator: stateChanged): new positions - the first
    // steps taken directly, so the force sees them (and rebuilds its list); new parameters, which OpenMM's kernels take
    // as arguments - captured again; a new box - the first steps taken directly too, so omm's force takes it (captured
    // again where a periodic force takes the box as an argument)
    Vec3 bx[3]; context.getPeriodicBoxVectors(bx[0], bx[1], bx[2]);
    if (bx[0] != seenBox[0] || bx[1] != seenBox[1] || bx[2] != seenBox[2]) {
        warm = 0;
        if (!boxInGraphs || (periodicExt && !nativeOn())) dropGraphs();
    }
    // (new positions: their span checked again before the loop takes them)
    if (integ.positionsChanged) { warm = 0; nat.chain = false; nat.checked = false; }
    // steps taken since this kernel's last call by another (a CompoundIntegrator's other integrator, or a step count
    // set): the slots the last graph left are not the atoms', and OpenMM's barostat counted calls this kernel did not -
    // the next move OpenMM's, both counts begun again from it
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
    // (the graphs hold the old groups' forces, and omm-md's loop was built for them)
    if (integ.getIntegrationForceGroups() != intGroups) {
        intGroups = integ.getIntegrationForceGroups(); dropGraphs(); warm = 0; nat.used = false;
        if (nat.why.empty())
            nat.why = "the integration's force groups changed since the Context was made or reinitialized";
    }
    // (direct steps first: a force takes new values on a step it is called on)
    if (integ.parametersChanged) { dropGraphs(); warm = 0; }
    // (a force's updateParametersInContext, or a parameter: omm-md's loop's bonded terms read again before its next
    // graph) (a CustomNonbondedForce in the engine's pass takes the omm force's exceptions as its exclusions:
    // exceptions changed since, by updateParametersInContext, must still hold its exclusions - OpenMM's own cannot
    // change its exclusions in a Context)
    if (integ.systemChanged && pairForces) {
        const System& sy = context.getSystem();
        for (int i = 0; i < sy.getNumForces(); i++)
            if (dynamic_cast<const CustomNonbondedForce*>(&sy.getForce(i)) && !pairNative(sy.getForce(i), sy))
                throw OpenMMException(
                    "openmm-opt: the NonbondedForce's exceptions no longer cover the CustomNonbondedForce's exclusions, which openmm-opt computes from them - reinitialize the Context");
    }
    // (the graphs dropped by the build, where its arrays changed)
    if (integ.systemChanged || integ.parametersChanged) nat.dirty = true;
    integ.positionsChanged = integ.parametersChanged = integ.systemChanged = false;
    // (a timing does not span two calls: the host's time between them)
    tuneOn = integ.tuneList; if (tune.state == 1) tune.phase = 1;
    // (the noise's counter is the context's step count too: a checkpoint restores that, so a run loaded from one
    // replays the same noise - a counter of the integrator's own, from 0, drew a different stream: 0.11 nm apart in 200
    // steps) (but never behind what it has drawn: setState and setStepCount take the step count back too. Ahead of the
    // count by whole periods of the CMMotionRemover, whose phase it is in omm-md's loop)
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
    devCtx = devNoise = -1;   // (until this call ends as it should)
    while (steps > 0) {
        const void* pos = (const void*)cu.getPosq().getDevicePointer();
        const void* frc = (const void*)cu.getLongForceBuffer().getDevicePointer();
        if (pos != gPos || frc != gForce) { dropGraphs(); gPos = pos; gForce = frc; }
        context.getPeriodicBoxVectors(bx[0], bx[1], bx[2]);
        if (bx[0] != icBox[0] || bx[1] != icBox[1] || bx[2] != icBox[2]) setBoxConstants(bx, st);
        // the run's next graph: K steps, or with a barostat the steps up to its next move (0: this step moves it)
        int len = K;
        const bool dev = baroOn();
        // (a call's last steps: a graph of their length, not one at a time - however few when the device's barostat's
        // move is due, which a step taken directly leaves to the next graph: a run stepped a step a call would never
        // move its box)
        if (steps < len && (steps >= 4 || (dev && sinceMove % baroFreq == baroFreq - 1))) len = steps;
        if (barostat && !dev && !baroResync && integ.deviceBarostat && !baroSaid && warm >= 2) {
            baroSaid = true;
            fprintf(stderr,
                "openmm-opt: the barostat's moves are OpenMM's own, on steps taken directly (on the device: one of OpenMM's four Monte Carlo barostats - moving molecules rigidly - one openmm-opt force whole in the integration's groups, a CustomExternalForce only in openmm-opt's loop, every angle, torsion and compound bond inside one molecule, a box with room for the list's skins)\n");
        }
        if (dev && !baroS) baroSetup(context);
        if (baro && baroFreq > 0 && !dev)
            len = baroResync ? 0 : std::min<long long>(len, (baroFreq - (baroCalls + 1) % baroFreq) % baroFreq);
        // (omm-md's loop: the device's moves on a graph's first step, where the re-sort that begins each of its graphs
        // has just rebuilt the list the move's trial needs - on a graph's last step the next graph's re-sort rebuilt it
        // again a step later: DHFR NPT, 50 of 630 rebuilds in 2,500 steps. A graph cut short to get there, where the
        // graphs' length keeps the moves there: a multiple of the barostat's frequency, or a divisor)
        if (dev && len == K && graphable && warm >= 2 && (K % baroFreq == 0 || baroFreq % K == 0) && nativeOn()) {
            const int lead = (baroFreq - 1 - sinceMove % baroFreq) % baroFreq;
            if (lead > 0 && lead < len) len = lead;
        }
        // (the device's moves: offset s of a graph moves when it is the baroFreq-th step since the last move)
        const int phase = dev ? sinceMove % baroFreq : 0; const bool moves = dev && phase + len >= baroFreq;
        // (a force to be called: OmmForce.cu; or lists grown since the graphs were captured)
        for (OmmLink* l : shared->links) if ((l->wantsDirect && l->wantsDirect()) || l->nb->listsStale) warm = 0;
        // (a force joined, left or was built again)
        if (shared->generation != seenGeneration) { dropGraphs(); seenGeneration = shared->generation; }
        // (an omm force's parameters changed: omm-md's loop's terms and charges are its own copies - steps taken
        // directly first, the force's charges in with them, and the terms read again)
        if (shared->paramGeneration != seenParam) {
            seenParam = shared->paramGeneration;
            if (nat.why.empty()) {
                nat.dirty = true;
                dropGraphs();
                warm = 0;
            }
        }   // (always: the charges reach the loop's positions only through a step taken directly)
        // (a periodic CustomExternalForce beside a barostat outside omm-md's loop: OpenMM's kernel takes the box as a
        // launch argument, a graph's frozen)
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
            const bool native = nativeOn();   // (omm-md's loop: a graph of it re-sorts at its start)
            // (not after the loop's arrays were built again - the slot order's parameters are written by a re-sort -
            // nor into a graph whose first step moves the box, which wants the re-sort's list: 33b7bb4)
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
                }   // (the positions as they came: nothing to write back)
            } else nativeOut(gs);
            if (moves) baroUpload(context, st);
            std::vector<int> since; for (OmmLink* l : shared->links) since.push_back(*l->sinceSort);
            cudaGraphExec_t& graph = graphs[key]; const bool capturedNow = !graph;
            if (!graph) {
                // (the count as the capture reads it: a re-sort at the first step, or none)
                for (OmmLink* l : shared->links) *l->sinceSort = sortFirst ? OMM_RESORT - 1 : -1000000;
                // len steps, OpenMM's force evaluation with them, captured from OpenMM's stream; a force that
                // synchronises or reads back on the host breaks the capture, and the steps are then taken one at a time
                // from here on
                cudaGraph_t g = nullptr; bool ok = true;
                // (the shear's bound, from the graph's first re-sort on)
                if (dev && baroKind == 3) shared->links[0]->nb->imgMax = &baroS->imgM;
                // (the buffers the capture uses, sized before it: no free or allocation inside it)
                if (dev) baroSize();
                if (native) nativeSize(*shared->links[0]->nb);
                // (OpenMM works on the legacy default stream, which cannot be captured: its current queue is pointed at
                // our stream - blocking, so ordered with the default stream's work - for the capture, and the graph
                // runs there)
#ifdef OMMOPT_NO_QUEUE
                cu.setCurrentStream((CUstream)gs);
#else
                cu.setCurrentQueue(gq);
#endif
                {   // (a capture that cannot begin: OpenMM's queue given back before the error goes up)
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
                // (omm's forces leave out what the constraints take: OmmForce.cu)
                shared->dynamicsOnly = true; shared->prevSet = false;
                try {
                    if (native) nativeCapture(len, gs, dev, phase, sortFirst);
                    else {
                    for (int s = 0; s < len; s++) {
                        const bool mv = dev && (phase + s) % baroFreq == baroFreq - 1;
                        // (the step after a move: the list, the old box's, rebuilt if the move was accepted)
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
                // (omm-md's loop below NATIVE_PRIORITY_MIN atoms without the streams' priorities, as md.cu's graph:
                // with them the mesh runs beside the pairs and both slow - ApoA1 566 against 580, and again on the split
                // cutoff: NVT 317 against 324, NPT 340 against 347; from there with them - Cellulose 1169 against 1186)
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
                    : since[i] + len;   // (omm-md's loop re-sorts only at a graph's start)
            if (moves) {
                // (a move the graph's last step: the list is rebuilt after an accepted one by the step that follows,
                // which may be any - a re-sort there, whichever way the move went)
                if ((phase + len) % baroFreq == 0) *shared->links[0]->sinceSort = OMM_RESORT;
                baroStale = true; shared->links[0]->nb->deviceBox = true;   // (Nonbonded::mirrorDeviceBox)
            }
            if (dev) sinceMove = (phase + len) % baroFreq;
            if (native) { nat.chain = len % 2 == 0; nat.sortAt = *shared->links[0]->sinceSort; }
            // (the barostat's calls for these steps: each only counts - the next that moves is this run's next step)
            if (baro && !dev) {
                bool invalid = false; shared->baroMoved = false;
                for (int s = 0; s < len; s++) baro->updateContextState(context, invalid); baroCalls += len;
                if (shared->baroMoved)
                    throw OpenMMException(
                        "openmm-opt: the barostat moved the box on a call that only counts (its frequency is not what its Force says)");
            }
            // (the force's flags - a list or spread tile past its room - every few graphs: a synchronisation, ~0.1% of
            // the run)
            ++launches; sinceCheck += len;
            // (tests only, OPENMM_OPT_CHECK_EACH: the flags after every graph, and the step and the list timing's state
            // said with a blown run's error - where a NaN begins)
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
                if (spanDue) { spanDue = false; nativeSpanRead(); }   // (an earlier call's span, read with the flags)
                for (OmmLink* l : shared->links) {
                    l->nb->checkFlags("OmmLangevinMiddleIntegrator");
                    if (l->nb->listsStale) {
                        shared->generation++;
                        warm = 0;
                    }
                }   // (a list grown: steps taken directly, the force rebuilding it, graphs captured again)
            }
            // the box the moves left, for the host's mirrors - every few graphs (a synchronisation; until then the
            // device's box is ahead of the host's, which nothing between graphs reads: OpenMM reorders its atoms, by
            // the host's box, only with a cutoff of its own utilities - then every graph), before a step taken directly
            // and at the call's end
            if (baroStale &&
                ((cu.getNonbondedUtilities().getUseCutoff() && !native) || checkNow || warm < 2 || baroNear))
                baroCatchUp(context, st);
            context.setTime(context.getTime() + len * dt);
            context.setStepCount(context.getStepCount() + len);
            steps -= len;
            // (OpenMM's arrays are not the loop's: its atoms are reordered - and its molecules wrapped - on the steps
            // taken directly)
            if (!native) {
                cu.reorderAtoms();
                if (cu.getAtomsWereReordered()) {
                    relabel(st);
                    warm = 0;
                    nat.chain = false;
                }
            }
            // (as the run's last step would have left it: OmmForce.cu)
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
            // (a step on OpenMM's arrays: the next graph re-sorts)
            baroCatchUp(context, st); nativeOut(gs); nat.chain = false;
            // (a move due in a call that ends before any graph - a parameter or positions set every step or two:
            // OpenMM's barostat makes it)
            if (dev && sinceMove == baroFreq - 1 && warm + steps <= 2) {
                bool invalid = false;
                for (int s = 0; s < baroFreq; s++) baro->updateContextState(context, invalid);
                sinceMove = -1;
            }
            oneStep(context, integ, st, 0, false); ommAdvance<<<1, 1, 0, st>>>(stepCount, ctxStep, 1);
            // (counted from the first step, before the force's engine is there to say it can take the moves)
            if (devBaroOk && sinceMove < baroFreq - 1) sinceMove++;
            if (baroResync && shared->baroMoved) { baroResync = false; baroCalls = sinceMove = 0; }
            context.setTime(context.getTime() + dt); context.setStepCount(context.getStepCount() + 1); steps--; warm++;
            // (the box omm's force took on this step)
            context.getPeriodicBoxVectors(seenBox[0], seenBox[1], seenBox[2]);
        }
        cu.reorderAtoms(); if (cu.getAtomsWereReordered()) relabel(st);
        // (a step taken directly next, so the force sees the reordering)
        if (cu.getAtomsWereReordered()) { warm = 0; nat.chain = false; }
    }
    baroCatchUp(context, st);
    // (the loop's positions and velocities out without a wait: OpenMM's own work - a State's copies - is on the legacy
    // default stream, ordered after gs, a blocking stream. Their span, and the force's flags, read every 4 K steps, as
    // inside a call: with a call of fewer, at the end of the one that gets there)
    if (nat.live) { nativeOut(gs); spanDue = true; }
    // (a long call's wait costs it nothing)
    const bool due = sinceCheck >= 4 * K || launches == 0 || !graphable || warm < 2 || steps0 >= 4 * K;
    if (big.ncomp || grid.NC) { CK(cudaStreamSynchronize(st)); CK(cudaStreamSynchronize(gs)); checkBig(); }
    if (grid.NC) {   // (a solve's pairs: two more where the tail ran in over a tenth of this call's steps)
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
        }   // (as in the loop: graphs hold the old lists)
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
