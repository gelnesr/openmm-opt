// A system as the engine loads it from a binary export: nonbonded parameters, exceptions, the other forces,
// and OpenMM's reference forces and energies.
#pragma once
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <stdexcept>

namespace omm {

struct HostSystem {
    int n = 0, nexc = 0;
    double box[3], cutoff, tol;
    // Off-diagonal terms (b_x, c_x, c_y) of OpenMM's reduced triclinic box; all zero for a rectangular box.
    double boxOff[3] = {0, 0, 0};
    std::vector<double> pos, q, sig, eps;              // pos: n*3
    std::vector<int> ei, ej;
    std::vector<double> eqq, esig, eeps;
    std::vector<double> ref_force; double ref_energy = 0;
    // The rest of the system (bonds, angles, torsions, constraints); not needed by the nonbonded force alone.
    bool full = false;
    std::vector<double> mass;
    std::vector<int> bi, bj; std::vector<double> br0, bk;
    std::vector<int> ai, aj, ak; std::vector<double> at0, akk;
    std::vector<int> ti, tj, tk, tl, tn; std::vector<double> tph, tkk;
    std::vector<int> ci, cj; std::vector<double> cd;
    std::vector<double> all_force; double all_energy = 0;
    // Dispersion correction coefficient; the energy correction is disp / V.
    double disp = 0;

    static HostSystem load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        HostSystem s; int32_t h[3];
        auto rd = [&](void* p, size_t sz, size_t cnt) {
            if (fread(p, sz, cnt, f) != cnt) throw std::runtime_error("short read: " + path);
        };
        rd(h, 4, 3);
        if (h[0] != 0x4f4d4d31) throw std::runtime_error(path + " is not an omm system (magic)");
        s.n = h[1]; s.nexc = h[2];
        double hd[5]; rd(hd, 8, 5);
        s.box[0] = hd[0]; s.box[1] = hd[1]; s.box[2] = hd[2]; s.cutoff = hd[3]; s.tol = hd[4];
        auto vec = [&](std::vector<double>& v, size_t cnt) { v.resize(cnt); rd(v.data(), 8, cnt); };
        vec(s.pos, 3 * (size_t)s.n); vec(s.q, s.n); vec(s.sig, s.n); vec(s.eps, s.n);
        s.ei.resize(s.nexc); s.ej.resize(s.nexc); rd(s.ei.data(), 4, s.nexc); rd(s.ej.data(), 4, s.nexc);
        vec(s.eqq, s.nexc); vec(s.esig, s.nexc); vec(s.eeps, s.nexc);
        vec(s.ref_force, 3 * (size_t)s.n); rd(&s.ref_energy, 8, 1);
        s.mass.resize(s.n);
        if (fread(s.mass.data(), 8, s.n, f) == (size_t)s.n) {
            s.full = true;
            int32_t m;
            rd(&m, 4, 1);
            for (int k = 0; k < m; k++) {
                int32_t ij[2];
                double v[2];
                rd(ij, 4, 2);
                rd(v, 8, 2);
                s.bi.push_back(ij[0]);
                s.bj.push_back(ij[1]);
                s.br0.push_back(v[0]);
                s.bk.push_back(v[1]);
            }
            rd(&m, 4, 1);
            for (int k = 0; k < m; k++) {
                int32_t ij[3];
                double v[2];
                rd(ij, 4, 3);
                rd(v, 8, 2);
                s.ai.push_back(ij[0]);
                s.aj.push_back(ij[1]);
                s.ak.push_back(ij[2]);
                s.at0.push_back(v[0]);
                s.akk.push_back(v[1]);
            }
            rd(&m, 4, 1);
            for (int k = 0; k < m; k++) { int32_t ij[5]; double v[2]; rd(ij, 4, 5); rd(v, 8, 2);
                s.ti.push_back(ij[0]);
                s.tj.push_back(ij[1]);
                s.tk.push_back(ij[2]);
                s.tl.push_back(ij[3]);
                s.tn.push_back(ij[4]);
                s.tph.push_back(v[0]);
                s.tkk.push_back(v[1]);
            }
            rd(&m, 4, 1);
            for (int k = 0; k < m; k++) {
                int32_t ij[2];
                double v;
                rd(ij, 4, 2);
                rd(&v, 8, 1);
                s.ci.push_back(ij[0]);
                s.cj.push_back(ij[1]);
                s.cd.push_back(v);
            }
            vec(s.all_force, 3 * (size_t)s.n); rd(&s.all_energy, 8, 1);
            if (fread(&s.disp, 8, 1, f) != 1) s.disp = 0;   // a file without this field has no dispersion correction
        }
        fclose(f);
        return s;
    }
};

}  // namespace omm
