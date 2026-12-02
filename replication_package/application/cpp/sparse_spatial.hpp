// sparse_spatial.hpp: sparse replacements for the dense DAGAR areal block of study33.cpp.
//
// study33.cpp factorises the L x L matrices P = Q(rho)/tau2 + diag(Om) and Q(rho)
// densely (chol_lower, O(L^3) per factorisation), which is impractical on the
// county graph (L = 2,499) where several factorisations are needed per sweep.  The
// routines here compute the same conditional laws with an envelope (skyline)
// Cholesky factorisation in a reverse Cuthill-McKee ordering of the sparsity
// pattern of Q.  The pattern is local on a planar graph, so the cost is
// O(sum_i w_i^2), with w_i the envelope width of row i.
//
// Unchanged relative to the dense code: the target distribution of every draw, the
// number of N(0,1) variates consumed per call (L per field draw), the closed-form
// log det Q, the quadratic form and the sum-to-zero projection.  Different: the
// Cholesky factor is that of the permuted matrix, so a given vector of normals maps
// to a different, equally distributed, field.
//
// Also provides the collapsed (phi integrated out) Metropolis updates of rho and
// tau_k used by app_fit.cpp.  Include after study33.cpp (uses DagarNB, dagar_coef,
// dagar_quadform, SpatialState, logit_, RNG, die).
#pragma once
#include <vector>
#include <algorithm>
#include <cmath>
#include <queue>

// Envelope (skyline) storage of a symmetric matrix and, after envchol_factor, of
// its lower Cholesky factor, in the permuted ("new") coordinates.
struct EnvChol {
  int N = 0;
  std::vector<int> perm;      // perm[new] = old
  std::vector<int> iperm;     // iperm[old] = new
  std::vector<int> fc;        // first column of row i (new coords), fc[i] <= i
  std::vector<size_t> rp;     // row i occupies val[rp[i] .. rp[i] + (i - fc[i])]
  std::vector<double> val;    // envelope values; the diagonal is the last entry of a row
  size_t nnz_env = 0;
  std::vector<std::vector<int>> nbr_all;   // symmetric neighbour lists of pattern(Q), OLD coordinates
  inline double& at(int i, int j) { return val[rp[i] + (size_t)(j - fc[i])]; }
  inline double at(int i, int j) const { return val[rp[i] + (size_t)(j - fc[i])]; }
};

// Sparsity pattern of the DAGAR precision Q = (I-B)' F (I-B): l ~ j for j in N_<(l),
// and j ~ j' for j, j' in N_<(l) (N_<(l): neighbours of l earlier in the ordering).
static std::vector<std::vector<int>> dagar_q_pattern(const DagarNB& nb) {
  const int L = nb.L;
  std::vector<std::vector<int>> g(L);
  for (int l = 0; l < L; l++) {
    const auto& nl = nb.nbr[l];
    for (size_t a = 0; a < nl.size(); a++) {
      g[l].push_back(nl[a]);
      g[nl[a]].push_back(l);
      for (size_t c = a + 1; c < nl.size(); c++) {
        g[nl[a]].push_back(nl[c]);
        g[nl[c]].push_back(nl[a]);
      }
    }
  }
  for (auto& v : g) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); }
  return g;
}

// Reverse Cuthill-McKee over every connected component (pseudo-peripheral start).
static std::vector<int> rcm_order(const std::vector<std::vector<int>>& g) {
  const int L = (int)g.size();
  std::vector<int> order; order.reserve(L);
  std::vector<char> seen(L, 0);
  auto bfs_last = [&](int s, std::vector<int>& lvl) {
    std::fill(lvl.begin(), lvl.end(), -1);
    std::queue<int> q; q.push(s); lvl[s] = 0; int last = s;
    while (!q.empty()) {
      int u = q.front(); q.pop(); last = u;
      for (int v : g[u]) if (lvl[v] < 0) { lvl[v] = lvl[u] + 1; q.push(v); }
    }
    // the farthest node of minimum degree among the last level
    int best = last;
    for (int u = 0; u < L; u++)
      if (lvl[u] == lvl[last] && g[u].size() < g[best].size()) best = u;
    return best;
  };
  std::vector<int> lvl(L);
  for (int s0 = 0; s0 < L; s0++) {
    if (seen[s0]) continue;
    // pseudo-peripheral node: a few BFS sweeps
    int s = s0;
    for (int it = 0; it < 3; it++) s = bfs_last(s, lvl);
    std::vector<int> comp;
    std::queue<int> q; q.push(s); seen[s] = 1;
    while (!q.empty()) {
      int u = q.front(); q.pop(); comp.push_back(u);
      std::vector<int> nx;
      for (int v : g[u]) if (!seen[v]) { seen[v] = 1; nx.push_back(v); }
      std::sort(nx.begin(), nx.end(), [&](int a, int b) {
        return g[a].size() != g[b].size() ? g[a].size() < g[b].size() : a < b; });
      for (int v : nx) q.push(v);
    }
    order.insert(order.end(), comp.begin(), comp.end());
  }
  std::reverse(order.begin(), order.end());
  return order;
}

// Symbolic set-up, done once per graph: pattern, RCM permutation, row envelopes.
static EnvChol envchol_setup(const DagarNB& nb) {
  EnvChol E;
  E.N = nb.L;
  E.nbr_all = dagar_q_pattern(nb);
  E.perm = rcm_order(E.nbr_all);
  E.iperm.assign(E.N, 0);
  for (int i = 0; i < E.N; i++) E.iperm[E.perm[i]] = i;
  E.fc.assign(E.N, 0);
  for (int i = 0; i < E.N; i++) {
    int f = i;
    for (int jo : E.nbr_all[E.perm[i]]) { int j = E.iperm[jo]; if (j < f) f = j; }
    E.fc[i] = f;
  }
  E.rp.assign(E.N + 1, 0);
  for (int i = 0; i < E.N; i++) E.rp[i + 1] = E.rp[i] + (size_t)(i - E.fc[i] + 1);
  E.nnz_env = E.rp[E.N];
  E.val.assign(E.nnz_env, 0.0);
  return E;
}

// Fill E.val with  scale * Q(rho) + diag(dg)  (dg in OLD coordinates; may be null).
static void envchol_fill_Q(EnvChol& E, double rho, const DagarNB& nb, double scale,
                           const std::vector<double>* dg) {
  std::fill(E.val.begin(), E.val.end(), 0.0);
  std::vector<double> b, tau;
  dagar_coef(rho, nb.n_lt, b, tau);
  std::vector<int> idx; std::vector<double> v;
  for (int l = 0; l < nb.L; l++) {
    idx.clear(); v.clear();
    idx.push_back(E.iperm[l]); v.push_back(1.0);
    for (int j : nb.nbr[l]) { idx.push_back(E.iperm[j]); v.push_back(-b[l]); }
    const double t = tau[l] * scale;
    for (size_t a = 0; a < idx.size(); a++)
      for (size_t c = 0; c < idx.size(); c++) {
        int r = idx[a], s = idx[c];
        if (s > r) continue;                 // lower triangle only
        E.at(r, s) += t * v[a] * v[c];
      }
  }
  if (dg) for (int l = 0; l < nb.L; l++) { int i = E.iperm[l]; E.at(i, i) += (*dg)[l]; }
}

// In-place envelope Cholesky (lower).  Returns false if not SPD.
static bool envchol_factor(EnvChol& E) {
  const int N = E.N;
  for (int i = 0; i < N; i++) {
    const int fi = E.fc[i];
    double* Ri = &E.val[E.rp[i]];            // Ri[j - fi]
    for (int j = fi; j < i; j++) {
      const int fj = E.fc[j];
      const double* Rj = &E.val[E.rp[j]];
      const int k0 = std::max(fi, fj);
      double s = Ri[j - fi];
      for (int k = k0; k < j; k++) s -= Ri[k - fi] * Rj[k - fj];
      Ri[j - fi] = s / Rj[j - fj];
    }
    double d = Ri[i - fi];
    for (int k = fi; k < i; k++) d -= Ri[k - fi] * Ri[k - fi];
    if (!(d > 0.0) || !std::isfinite(d)) return false;
    Ri[i - fi] = std::sqrt(d);
  }
  return true;
}

// Solve L y = b in NEW coordinates (in place).
static void envchol_lsolve(const EnvChol& E, std::vector<double>& y) {
  for (int i = 0; i < E.N; i++) {
    const int fi = E.fc[i];
    const double* Ri = &E.val[E.rp[i]];
    double s = y[i];
    for (int k = fi; k < i; k++) s -= Ri[k - fi] * y[k];
    y[i] = s / Ri[i - fi];
  }
}
// Solve L' x = y in NEW coordinates (in place).
static void envchol_ltsolve(const EnvChol& E, std::vector<double>& y) {
  for (int i = E.N - 1; i >= 0; i--) {
    const int fi = E.fc[i];
    const double* Ri = &E.val[E.rp[i]];
    const double xi = y[i] / Ri[i - fi];
    y[i] = xi;
    for (int k = fi; k < i; k++) y[k] -= Ri[k - fi] * xi;
  }
}
// x = M^{-1} b with b, x in OLD coordinates (M the factored matrix).
static void envchol_solve_old(const EnvChol& E, const std::vector<double>& b, std::vector<double>& x) {
  std::vector<double> y(E.N);
  for (int l = 0; l < E.N; l++) y[E.iperm[l]] = b[l];
  envchol_lsolve(E, y);
  envchol_ltsolve(E, y);
  x.resize(E.N);
  for (int l = 0; l < E.N; l++) x[l] = y[E.iperm[l]];
}

// ---------------------------------------------------------------------------
// Sparse versions of the engine's dagar_logdet / update_field_k / rho updates:
// same arguments plus an EnvChol workspace, same laws, same RNG consumption.
// ---------------------------------------------------------------------------

// log |E'Q(rho)E| up to a rho-free constant (cf. the engine's dagar_logdet); E spans 1-perp
// when centred, otherwise log |Q(rho)| = sum_l log F_l.
static double dagar_logdet_sp(double rho, const DagarNB& nb, bool centred, EnvChol& E) {
  std::vector<double> b, tau;
  dagar_coef(rho, nb.n_lt, b, tau);
  double ld = 0.0;
  for (int l = 0; l < nb.L; l++) ld += std::log(tau[l]);
  if (!centred) return ld;
  envchol_fill_Q(E, rho, nb, 1.0, nullptr);
  if (!envchol_factor(E)) die("dagar_logdet_sp: Q(rho) not SPD");
  std::vector<double> one(nb.L, 1.0), x;
  envchol_solve_old(E, one, x);
  double s = 0.0;
  for (int l = 0; l < nb.L; l++) s += x[l];
  if (!(s > 0.0)) die("dagar_logdet_sp: 1'Q^{-1}1 <= 0");
  return ld + std::log(s) - std::log(static_cast<double>(nb.L));
}

// phi_k | . ~ N(P^{-1} g, P^{-1}), P = Q(rho)/tau2 + diag(Om), then projected onto 1'phi = 0.
static void update_field_k_sp(double* phi_k, double tau2, double rho,
                              const std::vector<double>& Om, const std::vector<double>& Gl,
                              const DagarNB& nb, RNG& rng, bool centred, EnvChol& E) {
  const int L = nb.L;
  envchol_fill_Q(E, rho, nb, 1.0 / tau2, &Om);
  if (!envchol_factor(E)) die("update_field_k_sp: (Q/tau2 + Om) not SPD");
  // mean, in NEW coords
  std::vector<double> mu(L);
  for (int l = 0; l < L; l++) mu[E.iperm[l]] = Gl[l];
  envchol_lsolve(E, mu);
  envchol_ltsolve(E, mu);
  // L normals, consumed in the same count as the dense routine
  std::vector<double> z(L);
  for (int l = 0; l < L; l++) z[l] = rng.norm();
  envchol_ltsolve(E, z);                     // Cov = P^{-1} (permuted)
  for (int l = 0; l < L; l++) phi_k[l] = mu[E.iperm[l]] + z[E.iperm[l]];
  if (!centred) return;
  std::vector<double> one(L, 1.0), v;
  envchol_solve_old(E, one, v);              // v = P^{-1} 1
  double sphi = 0.0, sv = 0.0;
  for (int l = 0; l < L; l++) { sphi += phi_k[l]; sv += v[l]; }
  if (!(sv > 0.0)) die("update_field_k_sp: 1'P^{-1}1 <= 0");
  const double c = sphi / sv;
  for (int l = 0; l < L; l++) phi_k[l] -= c * v[l];
}

// log p(rho | phi_k, tau_k for k in [k_lo, k_hi)) up to a constant (uniform prior on rho).
static double rho_log_cond_shared_sp(double rho, const SpatialState& sp, const DagarNB& nb,
                                     int k_lo, int k_hi, bool centred, EnvChol& E) {
  const int L = nb.L;
  const int nk = k_hi - k_lo;
  double out = 0.5 * nk * dagar_logdet_sp(rho, nb, centred, E);
  for (int k = k_lo; k < k_hi; k++)
    out -= 0.5 * dagar_quadform(rho, &sp.phi[(size_t)k * L], nb) / sp.tau2[k];
  return out;
}

// Random-walk MH on logit(rho) for a rho shared by outcomes [k_lo, k_hi), as in the
// engine's update_rho_shared but with a caller-supplied step.  Returns 1 on acceptance.
static int update_rho_shared_sp(SpatialState& sp, const DagarNB& nb, int k_lo, int k_hi,
                                RNG& rng, bool centred, EnvChol& E, double step) {
  const double cur = sp.rho[k_lo];
  const double theta_star = logit_(cur) + step * rng.norm();
  const double star = 1.0 / (1.0 + std::exp(-theta_star));
  if (!(star > 0.0) || !(star < 1.0)) return 0;
  const double la = rho_log_cond_shared_sp(star, sp, nb, k_lo, k_hi, centred, E) -
                    rho_log_cond_shared_sp(cur, sp, nb, k_lo, k_hi, centred, E) +
                    std::log(star * (1.0 - star)) - std::log(cur * (1.0 - cur));
  if (std::log(rng.unif()) < la) {
    for (int k = k_lo; k < k_hi; k++) sp.rho[k] = star;
    return 1;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Collapsed rho update (phi integrated out; cf. Knorr-Held and Rue, 2002).
//
// Given the working response of outcome k, summarised by the per-area weight Om_l
// and weighted residual G_l (the Gaussian "likelihood" exp(-phi'D phi/2 + G'phi)
// with D = diag(Om)), and the constrained prior phi ~ N(0, tau2 Q(rho)^{-1}) | 1'phi=0,
// the marginal of the data given (rho, tau2) is, up to rho-free constants,
//
//   log m(rho) = 1/2 log|E'Q E| - 1/2 log|E'P E| + 1/2 G'E(E'PE)^{-1}E'G
//
// with P = Q/tau2 + D and E any orthonormal basis of 1-perp.  Using
//   |E'ME| = |M| (1'M^{-1}1)/L   and   E(E'PE)^{-1}E' = P^{-1} - v v'/(1'v), v = P^{-1}1:
//
//   log m(rho) = 1/2 [sum_l log F_l + log 1'Q^{-1}1]  - 1/2 [log|P| + log 1'v]
//                + 1/2 [G'mu - (1'mu)^2 / 1'v],        mu = P^{-1}G.
//
// (F_l: the DAGAR conditional precisions.)  A random-walk MH step on logit(rho)
// targeting prod_k m_k(rho) x prior, followed by an exact draw of every phi_k from
// its full conditional at the new rho, is a blocked update of (rho, phi_{1:K}) given
// (tau, rest).  It has the same stationary law as the engine's phi-then-rho scheme
// but avoids the strong phi-rho coupling that makes that scheme mix slowly when
// rho | phi is concentrated, as on a large graph.
// ---------------------------------------------------------------------------
// The data-dependent part of log m(rho) for one outcome: -1/2 [log|P| + log 1'v]
// + 1/2 [G'mu - (1'mu)^2 / 1'v].
static double collapsed_logm_k(double rho, double tau2, const std::vector<double>& Om,
                               const std::vector<double>& Gl, const DagarNB& nb, EnvChol& E) {
  const int L = nb.L;
  envchol_fill_Q(E, rho, nb, 1.0 / tau2, &Om);
  if (!envchol_factor(E)) die("collapsed_logm_k: P not SPD");
  double ldP = 0.0;
  for (int i = 0; i < L; i++) ldP += 2.0 * std::log(E.val[E.rp[i] + (size_t)(i - E.fc[i])]);
  std::vector<double> one(L, 1.0), v, mu;
  envchol_solve_old(E, one, v);
  envchol_solve_old(E, Gl, mu);
  double sv = 0.0, smu = 0.0, gmu = 0.0;
  for (int l = 0; l < L; l++) { sv += v[l]; smu += mu[l]; gmu += Gl[l] * mu[l]; }
  if (!(sv > 0.0)) die("collapsed_logm_k: 1'P^{-1}1 <= 0");
  return -0.5 * (ldP + std::log(sv)) + 0.5 * (gmu - smu * smu / sv);
}

// prior part shared by every k: 1/2 log|E'Q(rho)E| (+ const), per outcome
static double collapsed_prior_part(double rho, const DagarNB& nb, EnvChol& EQ) {
  return 0.5 * dagar_logdet_sp(rho, nb, /*centred=*/true, EQ);
}

// Collapsed MH update of the rho shared by outcomes [k_lo, k_hi).
// OmK/GK: per-outcome area sums (index k - k_lo).  Returns 1 on acceptance.
// The caller then draws every phi_k exactly at the (new) rho.
static int update_rho_phi_collapsed(SpatialState& sp, const DagarNB& nb, int k_lo, int k_hi,
                                    const std::vector<std::vector<double>>& OmK,
                                    const std::vector<std::vector<double>>& GK,
                                    RNG& rng, EnvChol& E, EnvChol& EQ, double step) {
  const double cur = sp.rho[k_lo];
  const double theta_star = logit_(cur) + step * rng.norm();
  const double star = 1.0 / (1.0 + std::exp(-theta_star));
  int acc = 0;
  if (star > 0.0 && star < 1.0) {
    const int nk = k_hi - k_lo;
    double lc = nk * collapsed_prior_part(cur, nb, EQ), ls = nk * collapsed_prior_part(star, nb, EQ);
    for (int k = k_lo; k < k_hi; k++) {
      lc += collapsed_logm_k(cur, sp.tau2[k], OmK[k - k_lo], GK[k - k_lo], nb, E);
      ls += collapsed_logm_k(star, sp.tau2[k], OmK[k - k_lo], GK[k - k_lo], nb, E);
    }
    const double la = ls - lc + std::log(star * (1.0 - star)) - std::log(cur * (1.0 - cur));
    if (std::log(rng.unif()) < la) {
      for (int k = k_lo; k < k_hi; k++) sp.rho[k] = star;
      acc = 1;
    }
  }
  return acc;
}

// ---------------------------------------------------------------------------
// Collapsed tau_k update (phi_k integrated out): the same marginal as above, but
// now the tau dependence of the prior normaliser matters:
//   log m_k(rho, tau2) = 1/2 log|E'QE| - (L-1)/2 log tau2 + collapsed_logm_k(rho, tau2, ...)
// Target for theta = log tau2:  log m_k + log p(tau2) + theta, with
// tau2^{-1} ~ Gamma(a, b)  =>  p(tau2) propto tau2^{-(a+1)} exp(-b/tau2).
// RW-MH on theta; phi_k is redrawn exactly afterwards by the caller.  Returns 1 on accept.
// ---------------------------------------------------------------------------
static int update_tau_collapsed(double& tau2, double rho, const std::vector<double>& Om,
                                const std::vector<double>& Gl, const DagarNB& nb, EnvChol& E,
                                RNG& rng, double step, double a_ph, double b_ph) {
  const int L = nb.L;
  const double cur = tau2;
  const double star = std::exp(std::log(cur) + step * rng.norm());
  if (!(star > 0.0) || !std::isfinite(star)) return 0;
  auto target = [&](double t2) {
    return -0.5 * (L - 1) * std::log(t2) + collapsed_logm_k(rho, t2, Om, Gl, nb, E)
           - (a_ph + 1.0) * std::log(t2) - b_ph / t2 + std::log(t2);
  };
  const double la = target(star) - target(cur);
  if (std::log(rng.unif()) < la) { tau2 = star; return 1; }
  return 0;
}
