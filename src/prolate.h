// The prolate spheroidal wave function psi_0^c on [-1,1], and what the prolate split builds from it. Host C++, double precision.
//
// psi_0^c is the eigenfunction of smallest eigenvalue of  L = -d/dx (1-x^2) d/dx + c^2 x^2, which in the normalised
// Legendre basis Pb_n = sqrt(n+1/2) P_n is symmetric tridiagonal over even n alone:
//   L[n][n]   = n(n+1) + c^2 (2n^2+2n-1) / ((2n+3)(2n-1))
//   L[n][n+2] = c^2 (n+1)(n+2) / ((2n+3) sqrt((2n+1)(2n+5)))
// solved by inverse iteration (L is positive definite; the gap to the next even eigenvalue is ~3x, so it converges
// in a few dozen steps). The kernels never see the Legendre series: they evaluate psi as a polynomial in u = x^2
// (Horner), fitted here by Chebyshev interpolation in u - as omm's reference (colabfold-cuda's omm/ref/prolate.py) does
// in numpy.
#pragma once
#include <cmath>
#include <vector>
#include <stdexcept>

namespace omm {

struct Prolate {
    double c = 0;
    std::vector<double> b;      // psi = sum_k b[k] Pb_{2k}(x)
    double mass = 0;            // int_{-1}^{1} psi
    std::vector<double> a;      // psi(x) ~= sum_j a[j] x^(2j), |x| <= 1
    std::vector<double> gx, gw; // Gauss-Legendre nodes and weights on [-1,1], for chihat

    explicit Prolate(double c_, int terms = 48, int degree = 14) : c(c_) {
        const int M = terms;
        std::vector<double> d(M), e(M, 0.0);   // diagonal, superdiagonal (n = 2k)
        for (int k = 0; k < M; k++) {
            double n = 2.0 * k;
            d[k] = n * (n + 1) + c * c * (2 * n * n + 2 * n - 1) / ((2 * n + 3) * (2 * n - 1));
            if (k + 1 < M) e[k] = c * c * (n + 1) * (n + 2) / ((2 * n + 3) * std::sqrt((2 * n + 1) * (2 * n + 5)));
        }
        b.assign(M, 1.0);
        for (int it = 0; it < 200; it++) {            // inverse iteration: solve L y = b (Thomas), normalise
            std::vector<double> cp(M), dp(M);
            cp[0] = e[0] / d[0]; dp[0] = b[0] / d[0];
            for (int k = 1; k < M; k++) {
                double m = d[k] - e[k - 1] * cp[k - 1];
                cp[k] = e[k] / m; dp[k] = (b[k] - e[k - 1] * dp[k - 1]) / m;
            }
            std::vector<double> y(M);
            y[M - 1] = dp[M - 1];
            for (int k = M - 2; k >= 0; k--) y[k] = dp[k] - cp[k] * y[k + 1];
            double nrm = 0; for (double v : y) nrm += v * v;
            nrm = std::sqrt(nrm);
            double change = 0;
            for (int k = 0; k < M; k++) { double v = y[k] / nrm; change += std::fabs(v - b[k]); b[k] = v; }
            if (change < 1e-15) break;
        }
        if (eval_series(0.0) < 0) for (double& v : b) v = -v;
        mass = std::sqrt(2.0) * b[0];                 // only Pb_0 integrates to nonzero: sqrt(1/2) * 2
        // Chebyshev interpolation of psi(sqrt(u)) on u in [0,1] at degree+1 nodes, then to monomials in u
        const int D = degree, K = D + 1;
        std::vector<double> f(K), ch(K, 0.0);
        for (int j = 0; j < K; j++) {
            double t = std::cos(M_PI * (j + 0.5) / K);           // node in [-1,1]; u = (t+1)/2
            f[j] = eval_series(std::sqrt(0.5 * (t + 1)));
        }
        for (int m = 0; m < K; m++) {
            double s = 0;
            for (int j = 0; j < K; j++) s += f[j] * std::cos(M_PI * m * (j + 0.5) / K);
            ch[m] = s * (m == 0 ? 1.0 : 2.0) / K;
        }
        // sum_m ch[m] T_m(2u-1) -> monomials in u: build T_m(2u-1) coefficient vectors by the recurrence
        a.assign(K, 0.0);
        std::vector<double> T0(K, 0.0), T1(K, 0.0), T2(K);
        T0[0] = 1; T1[0] = -1; if (K > 1) T1[1] = 2;
        for (int j = 0; j < K; j++) a[j] += ch[0] * T0[j] + (K > 1 ? ch[1] * T1[j] : 0);
        for (int m = 2; m < K; m++) {
            // T_m = 2 (2u-1) T_{m-1} - T_{m-2}
            for (int j = 0; j < K; j++) T2[j] = -2 * T1[j] - T0[j] + (j ? 4 * T1[j - 1] : 0);
            for (int j = 0; j < K; j++) a[j] += ch[m] * T2[j];
            T0 = T1; T1 = T2;
        }
        // Gauss-Legendre, 160 points
        const int Q = 160; gx.resize(Q); gw.resize(Q);
        for (int i = 0; i < Q; i++) {
            double x = std::cos(M_PI * (i + 0.75) / (Q + 0.5)), dp = 0;
            for (int it = 0; it < 100; it++) {
                double p0 = 1, p1 = x;
                for (int n = 2; n <= Q; n++) {
                    double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n;
                    p0 = p1;
                    p1 = p2;
                }
                dp = Q * (x * p1 - p0) / (x * x - 1);
                double dx = p1 / dp; x -= dx;
                if (std::fabs(dx) < 1e-16) break;
            }
            gx[i] = x; gw[i] = 2 / ((1 - x * x) * dp * dp);
        }
    }
    // psi from the Legendre series (the reference the fit is checked against)
    double eval_series(double x) const {
        double p0 = 1, p1 = x, s = b[0] * std::sqrt(0.5);
        for (int n = 2; n < 2 * (int)b.size(); n++) {
            double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2;
            if (n % 2 == 0) s += b[n / 2] * std::sqrt(n + 0.5) * p1;
        }
        return s;
    }
    double psi(double x) const {                    // the fit, as a kernel evaluates it; 0 outside [-1,1]
        double u = x * x; if (u >= 1) return 0;
        double s = 0; for (int j = (int)a.size() - 1; j >= 0; j--) s = s * u + a[j];
        return s;
    }
    double chi(double x) const { return psi(x) / mass; }
    // g(s) = int_{-s}^{s} chi = s * Pg(s^2), Pg's coefficients 2 a_j / ((2j+1) mass); 1 for s >= 1
    std::vector<double> pg() const {
        std::vector<double> p(a.size());
        for (size_t j = 0; j < a.size(); j++) p[j] = 2 * a[j] / ((2 * j + 1) * mass);
        return p;
    }
    double g(double s) const {
        s = std::fabs(s); if (s >= 1) return 1;
        auto p = pg(); double u = s * s, v = 0; for (int j = (int)p.size() - 1; j >= 0; j--) v = v * u + p[j];
        return s * v;
    }
    double chihat(double k) const {                 // int chi(x) e^{-ikx} dx
        double s = 0; for (size_t i = 0; i < gx.size(); i++) s += gw[i] * psi(gx[i]) * std::cos(k * gx[i]);
        return s / mass;
    }
    double x2() const {
        double s = 0;
        for (size_t i = 0; i < gx.size(); i++) s += gw[i] * psi(gx[i]) * gx[i] * gx[i];
        return s / mass;
    }
};

// ---- the smooth split: chi's value at the cutoff made zero, its force continuous there
// omm's split above is psi_0^c fitted to degree D in u: chi(1) is small but not zero (c 9.99: 5e-4 of chi(0)), so a
// pair's short-range force jumps by qq 2 chi(1)/(mass rc^2) as it crosses the cutoff (1.3e-3 of qq/rc^2; OpenMM's PME
// at its default tolerance jumps 3.2e-3, and its energy too). smoothSplit(c, m, D) is instead the polynomial of degree
// D in u with (1-u)^m as a factor that concentrates the most of its transform in |k| < c (the prolate's own criterion,
// in that space: a generalised symmetric eigenproblem, solved here), so chi and its first m-1 derivatives vanish at the
// cutoff. At D = 7 (the float kernels'), measured against the exact Ewald sum of each split on DHFR (CPU model): m = 1
// takes the force jump to ~1e-8 for +4% force error (default tier 3.21e-4 -> 3.35e-4; P6 c12: 5.98e-5 -> 6.31e-5); m =
// 2 costs +16..49% (too few coefficients left). The rest of Prolate (pg, g, chihat, x2, chi) follows a and mass
// unchanged. A symmetric, row-major
inline void jacobiEigen(std::vector<double>& A, int n, std::vector<double>& V, std::vector<double>& w) {
    V.assign(n * n, 0.0); for (int i = 0; i < n; i++) V[i * n + i] = 1;
    for (int sweep = 0; sweep < 100; sweep++) {
        double off = 0; for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) off += A[i * n + j] * A[i * n + j];
        if (off < 1e-30) break;
        for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) {
            const double apq = A[p * n + q]; if (std::fabs(apq) < 1e-300) continue;
            const double th = (A[q * n + q] - A[p * n + p]) / (2 * apq);
            const double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1)),
                         cs = 1 / std::sqrt(t * t + 1), sn = t * cs;
            for (int k = 0; k < n; k++) {   // A <- J^T A J (columns, then rows)
                const double akp = A[k * n + p], akq = A[k * n + q];
                A[k * n + p] = cs * akp - sn * akq; A[k * n + q] = sn * akp + cs * akq;
            }
            for (int k = 0; k < n; k++) {
                const double apk = A[p * n + k], aqk = A[q * n + k];
                A[p * n + k] = cs * apk - sn * aqk; A[q * n + k] = sn * apk + cs * aqk;
            }
            for (int k = 0; k < n; k++) {
                const double vkp = V[k * n + p], vkq = V[k * n + q];
                V[k * n + p] = cs * vkp - sn * vkq; V[k * n + q] = sn * vkp + cs * vkq;
            }
        }
    }
    w.resize(n); for (int i = 0; i < n; i++) w[i] = A[i * n + i];
}
inline Prolate smoothSplit(double c, int m, int degree) {
    Prolate S(c, 48, degree);          // (its quadrature; a and mass are replaced below)
    if (m <= 0) return S;
    const int D = degree, J = D - m + 1;
    if (J < 2) throw std::runtime_error("smoothSplit: degree too low for the edge order");
    // basis in u: (1-u)^m P_2j(sqrt u), j < J (P_2j in x has only even powers: a polynomial in u of degree j)
    std::vector<std::vector<double>> basis(J);
    {
        std::vector<std::vector<double>> P(2 * J);            // Legendre P_n in x, monomial coefficients
        P[0] = {1.0}; if (2 * J > 1) P[1] = {0.0, 1.0};
        for (int n = 2; n < 2 * J; n++) {
            P[n].assign(n + 1, 0.0);
            for (size_t k = 0; k < P[n - 1].size(); k++) P[n][k + 1] += (2.0 * n - 1) / n * P[n - 1][k];
            for (size_t k = 0; k < P[n - 2].size(); k++) P[n][k] -= (n - 1.0) / n * P[n - 2][k];
        }
        std::vector<double> edge{1.0};                         // (1-u)^m
        for (int i = 0; i < m; i++) {
            std::vector<double> e(edge.size() + 1, 0.0);
            for (size_t k = 0; k < edge.size(); k++) {
                e[k] += edge[k];
                e[k + 1] -= edge[k];
            }
            edge = e;
        }
        for (int j = 0; j < J; j++) {
            std::vector<double> pu(j + 1); for (int k = 0; k <= j; k++) pu[k] = P[2 * j][2 * k];
            std::vector<double> b(D + 1, 0.0);
            for (size_t x = 0; x < edge.size(); x++) for (size_t y = 0; y < pu.size(); y++) b[x + y] += edge[x] * pu[y];
            basis[j] = b;
        }
    }
    const int Q = (int)S.gx.size();
    auto evalU = [](const std::vector<double>& b, double u) {
        double s = 0;
        for (int k = (int)b.size() - 1; k >= 0; k--) s = s * u + b[k];
        return s;
    };
    std::vector<double> phi((size_t)J * Q);
    for (int j = 0; j < J; j++) for (int q = 0; q < Q; q++) phi[(size_t)j * Q + q] = evalU(basis[j], S.gx[q] * S.gx[q]);
    // B: total L2 of the transforms (Parseval: int_0^inf f^ g^ dk = pi int_-1^1 f g dx); C: their L2 in [0, c]
    std::vector<double> B(J * J, 0.0), C(J * J, 0.0), Fk((size_t)J * Q);
    for (int i = 0; i < J; i++)
        for (int j = 0; j < J; j++) {
            double s = 0;
            for (int q = 0; q < Q; q++) s += S.gw[q] * phi[(size_t)i * Q + q] * phi[(size_t)j * Q + q];
            B[i * J + j] = M_PI * s;
        }
    for (int t = 0; t < Q; t++) {                              // the k nodes: the same Gauss-Legendre rule on [0, c]
        const double k = 0.5 * c * (S.gx[t] + 1), wk = 0.5 * c * S.gw[t];
        for (int j = 0; j < J; j++) {
            double s = 0;
            for (int q = 0; q < Q; q++) s += S.gw[q] * phi[(size_t)j * Q + q] * std::cos(k * S.gx[q]);
            Fk[(size_t)j * Q + t] = s;
        }
        for (int i = 0; i < J; i++)
            for (int j = 0; j < J; j++) C[i * J + j] += wk * Fk[(size_t)i * Q + t] * Fk[(size_t)j * Q + t];
    }
    // B = L L^T; M = L^-1 C L^-T; the top eigenvector y of M; the coefficients L^-T y
    std::vector<double> L(J * J, 0.0);
    for (int i = 0; i < J; i++) for (int j = 0; j <= i; j++) {
        double s = B[i * J + j]; for (int k = 0; k < j; k++) s -= L[i * J + k] * L[j * J + k];
        if (i == j) {
            if (s <= 0) throw std::runtime_error("smoothSplit: basis not positive definite");
            L[i * J + i] = std::sqrt(s);
        } else L[i * J + j] = s / L[j * J + j];
    }
    std::vector<double> Li(J * J, 0.0);                       // L^-1 (lower triangular)
    for (int col = 0; col < J; col++) for (int i = 0; i < J; i++) {
        double s = i == col ? 1.0 : 0.0; for (int k = 0; k < i; k++) s -= L[i * J + k] * Li[k * J + col];
        Li[i * J + col] = s / L[i * J + i];
    }
    std::vector<double> T(J * J, 0.0), M(J * J, 0.0);
    for (int i = 0; i < J; i++)
        for (int j = 0; j < J; j++) {
            double s = 0;
            for (int k = 0; k < J; k++) s += Li[i * J + k] * C[k * J + j];
            T[i * J + j] = s;
        }
    for (int i = 0; i < J; i++)
        for (int j = 0; j < J; j++) {
            double s = 0;
            for (int k = 0; k < J; k++) s += T[i * J + k] * Li[j * J + k];
            M[i * J + j] = s;
        }
    std::vector<double> V, w; jacobiEigen(M, J, V, w);
    int top = 0; for (int i = 1; i < J; i++) if (w[i] > w[top]) top = i;
    std::vector<double> coef(J, 0.0);                          // L^-T y
    for (int i = J - 1; i >= 0; i--) {
        double s = V[i * J + top];
        for (int k = i + 1; k < J; k++) s -= L[k * J + i] * coef[k];
        coef[i] = s / L[i * J + i];
    }
    std::vector<double> a(D + 1, 0.0);
    for (int j = 0; j < J; j++) for (int k = 0; k <= D; k++) a[k] += coef[j] * basis[j][k];
    if (a[0] < 0) for (double& v : a) v = -v;
    double mass = 0; for (int k = 0; k <= D; k++) mass += 2 * a[k] / (2 * k + 1);
    S.a = a; S.mass = mass;
    return S;
}

}  // namespace omm
