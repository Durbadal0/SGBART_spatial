/* ===========================================================================
 * competitors.cpp -- the two non-BART competitors of the simulation study:
 * a one-shot random forest (model rf) and knot-based BKMR (model bkmr).
 *
 * It #includes study32.cpp, so it uses the engine's DGM, seeds, RNG, linear
 * algebra and metric code, and writes the engine's summary CSVs and .done
 * sentinel.  Build and run:
 *   make competitors     (or: c++ -O2 -std=c++17 -o competitors competitors.cpp)
 *   ./competitors fit --dgm graded --K 10 --rep 1 --n 1500 --model bkmr \
 *        --link probit --weight none --cluster iid --component on --outdir DIR
 *
 * Switches.  component on = one mean function per outcome k; off = one pooled
 * mean function fit to the n*K stacked rows, as for pbart (model name rfpool /
 * bkmrpool).  cluster none = no cluster term; iid = an unstructured cluster
 * effect: a Gaussian random intercept in BKMR, the cluster as a categorical
 * predictor in RF.  weight none | balanced; link probit | logit (BKMR only).
 * ===========================================================================
 */
#ifndef COMPETITORS_CPP_INCLUDED
#define COMPETITORS_CPP_INCLUDED

#include <chrono>
#include <cstdio>
#include <numeric>
#define main s32_main_disabled
#include "study32.cpp"
#undef main

// ===========================================================================
// PART 1 -- ONE-SHOT RANDOM FOREST
// ===========================================================================
// A CART regression forest on the 0/1 outcome with case weights, fit once
// (not a Bayesian model, no posterior).  A leaf value is the weighted mean of y,
// i.e. a predicted probability, so forest predictions lie in [0, 1].  RF writes
// metrics, calib, roc and runtime CSVs but no params CSV.
//
// Split criterion: with W = sum w and S = sum w*y within each part,
//     SSE_total - SSE_L - SSE_R = S_L^2/W_L + S_R^2/W_R - S^2/W,
// so maximising S_L^2/W_L + S_R^2/W_R minimises the weighted SSE.
//
// Cluster factor with L levels: order the levels by their weighted mean
// response in the node and split the ordering as if numeric.  This finds the
// SSE-optimal subset split in O(L log L) (Breiman et al. 1984, Thm 4.5;
// Fisher 1958).
// ---------------------------------------------------------------------------

struct RFParams {
  int ntree = 200;
  int mtry = 0;            // 0 -> max(1, ncand/3)
  int min_node = 5;        // minimum rows in a child
  int max_depth = 30;
  double sample_frac = 1.0;
  bool use_cluster = false;
};

struct RFNode {
  int lo = 0, hi = 0;      // [lo,hi) into the tree's index array
  int var = -1;            // -1 leaf; 0..p-1 numeric; p == the cluster factor
  int left = -1, right = -1, depth = 0;
  double cut = 0.0;        // numeric threshold (x <= cut goes left)
  double mu = 0.0;         // leaf value = weighted mean
  std::vector<uint8_t> go_left;  // for var == p: level -> child (size L)
};

struct RFTree { std::vector<RFNode> nd; std::vector<int> idx; };
struct RFModel { std::vector<RFTree> trees; int p = 0, L = 0; bool use_cluster = false; };

// Weighted mean response per cluster level inside a node (for Breiman ordering).
static void rf_level_means(const std::vector<int>& idx, int lo, int hi,
                           const std::vector<int>& clus, int L,
                           const std::vector<double>& y, const std::vector<double>& w,
                           std::vector<double>& W, std::vector<double>& S) {
  W.assign(L, 0.0); S.assign(L, 0.0);
  for (int a = lo; a < hi; a++) {
    int i = idx[a], l = clus[i] - 1;
    W[l] += w[i]; S[l] += w[i] * y[i];
  }
}

static void rf_build_tree(RFTree& t, const std::vector<double>& X, int n, int p,
                          const std::vector<int>& clus, int L,
                          const std::vector<double>& y, const std::vector<double>& w,
                          const RFParams& pr, RNG& rng) {
  const int m = std::max(1, (int)(pr.sample_frac * n));
  t.idx.resize(m);
  for (int i = 0; i < m; i++) t.idx[i] = rng.unif_int(n);   // bootstrap
  t.nd.clear();
  RFNode root; root.lo = 0; root.hi = m; root.depth = 0;
  t.nd.push_back(root);

  const int ncand = p + (pr.use_cluster ? 1 : 0);
  const int mt = pr.mtry > 0 ? std::min(pr.mtry, ncand) : std::max(1, ncand / 3);
  std::vector<int> cand(ncand);
  std::iota(cand.begin(), cand.end(), 0);
  std::vector<std::pair<double, int>> buf;
  std::vector<double> Wl, Sl;
  std::vector<int> ord;

  for (size_t cur = 0; cur < t.nd.size(); cur++) {
    const int lo = t.nd[cur].lo, hi = t.nd[cur].hi, cnt = hi - lo, depth = t.nd[cur].depth;
    double sw = 0.0, sy = 0.0;
    for (int a = lo; a < hi; a++) { int i = t.idx[a]; sw += w[i]; sy += w[i] * y[i]; }
    t.nd[cur].mu = sw > 0.0 ? sy / sw : 0.0;
    if (cnt < 2 * pr.min_node || depth >= pr.max_depth || sw <= 0.0) continue;

    for (int a = 0; a < mt; a++) std::swap(cand[a], cand[a + rng.unif_int(ncand - a)]);

    double best = -std::numeric_limits<double>::infinity();
    int bvar = -1; double bcut = 0.0;
    std::vector<uint8_t> bgo;

    for (int a = 0; a < mt; a++) {
      const int v = cand[a];
      if (v < p) {                                  // ---- numeric column ----
        const double* xv = &X[(size_t)v * n];
        buf.clear(); buf.reserve(cnt);
        for (int b = lo; b < hi; b++) { int i = t.idx[b]; buf.push_back({xv[i], i}); }
        std::sort(buf.begin(), buf.end());
        double WL = 0.0, SL = 0.0;
        for (int b = 0; b + 1 < cnt; b++) {
          const int i = buf[b].second;
          WL += w[i]; SL += w[i] * y[i];
          if (buf[b].first == buf[b + 1].first) continue;      // no split inside a tie
          if (b + 1 < pr.min_node || cnt - b - 1 < pr.min_node) continue;
          const double WR = sw - WL, SR = sy - SL;
          if (WL <= 0.0 || WR <= 0.0) continue;
          const double gain = SL * SL / WL + SR * SR / WR;
          if (gain > best) { best = gain; bvar = v; bcut = 0.5 * (buf[b].first + buf[b + 1].first); bgo.clear(); }
        }
      } else {                                      // ---- cluster factor ----
        rf_level_means(t.idx, lo, hi, clus, L, y, w, Wl, Sl);
        ord.clear();
        for (int l = 0; l < L; l++) if (Wl[l] > 0.0) ord.push_back(l);
        if (ord.size() < 2) continue;
        std::sort(ord.begin(), ord.end(),
                  [&](int a1, int b1) { return Sl[a1] / Wl[a1] < Sl[b1] / Wl[b1]; });
        double WL = 0.0, SL = 0.0; int nleft = 0;
        for (size_t b = 0; b + 1 < ord.size(); b++) {
          const int l = ord[b];
          WL += Wl[l]; SL += Sl[l];
          int cntl = 0;
          for (int a2 = lo; a2 < hi; a2++) if (clus[t.idx[a2]] - 1 == l) cntl++;
          nleft += cntl;
          if (nleft < pr.min_node || cnt - nleft < pr.min_node) continue;
          const double WR = sw - WL, SR = sy - SL;
          if (WL <= 0.0 || WR <= 0.0) continue;
          const double gain = SL * SL / WL + SR * SR / WR;
          if (gain > best) {
            best = gain; bvar = p; bcut = 0.0;
            bgo.assign(L, 0);
            for (size_t c2 = 0; c2 <= b; c2++) bgo[ord[c2]] = 1;
          }
        }
      }
    }
    if (bvar < 0) continue;

    int mid;
    if (bvar < p) {
      const double* xb = &X[(size_t)bvar * n];
      mid = (int)(std::stable_partition(t.idx.begin() + lo, t.idx.begin() + hi,
                                        [&](int i) { return xb[i] <= bcut; }) - t.idx.begin());
    } else {
      mid = (int)(std::stable_partition(t.idx.begin() + lo, t.idx.begin() + hi,
                                        [&](int i) { return bgo[clus[i] - 1] != 0; }) - t.idx.begin());
    }
    if (mid <= lo || mid >= hi) continue;
    t.nd[cur].var = bvar; t.nd[cur].cut = bcut; t.nd[cur].go_left = bgo;
    RFNode l2, r2;
    l2.lo = lo; l2.hi = mid; l2.depth = depth + 1;
    r2.lo = mid; r2.hi = hi;  r2.depth = depth + 1;
    t.nd[cur].left  = (int)t.nd.size(); t.nd.push_back(l2);
    t.nd[cur].right = (int)t.nd.size(); t.nd.push_back(r2);
  }
}

static double rf_tree_predict_row(const RFTree& t, const std::vector<double>& X, int n,
                                  int p, int i, const std::vector<int>& clus) {
  int c = 0;
  while (t.nd[c].var >= 0) {
    const RFNode& nd = t.nd[c];
    bool goleft = (nd.var < p) ? (X[(size_t)nd.var * n + i] <= nd.cut)
                               : (nd.go_left[clus[i] - 1] != 0);
    c = goleft ? nd.left : nd.right;
  }
  return t.nd[c].mu;
}

static void rf_fit(RFModel& mod, const std::vector<double>& X, int n, int p,
                   const std::vector<int>& clus, int L,
                   const std::vector<double>& y, const std::vector<double>& w,
                   const RFParams& pr, RNG& rng) {
  mod.p = p; mod.L = L; mod.use_cluster = pr.use_cluster;
  mod.trees.assign(pr.ntree, RFTree());
  for (int b = 0; b < pr.ntree; b++)
    rf_build_tree(mod.trees[b], X, n, p, clus, L, y, w, pr, rng);
}

static void rf_predict(const RFModel& mod, const std::vector<double>& X, int n,
                       const std::vector<int>& clus, std::vector<double>& out) {
  out.assign(n, 0.0);
  for (const auto& t : mod.trees)
    for (int i = 0; i < n; i++) out[i] += rf_tree_predict_row(t, X, n, mod.p, i, clus);
  const double inv = 1.0 / (double)mod.trees.size();
  for (int i = 0; i < n; i++) out[i] *= inv;
}

// ===========================================================================
// PART 2 -- BKMR (knot-based Gaussian predictive process)
// ===========================================================================
// Model, fit separately per outcome (or once to the pooled rows); the cluster
// intercept b is present only with cluster = iid:
//     Y_i ~ Bern(g(eta_i)),   eta_i = alpha + h(x_i) + b[s_i]
//     h ~ GP(0, tau K_r),     K_r(x, x') = exp(-sum_m r_m (x_m - x'_m)^2)
// With M knots, as in the bkmr R package for large n:
//     h = B g,  B = K_nM,  R = K_MM,  g ~ N(0, tau R^{-1}).
// After probit (Albert-Chib) or logit (Polya-Gamma) augmentation, with
// working response z, diagonal weights Omega and u = z - alpha - b:
//     A = B' Omega B + R / tau,   g | . ~ N(A^{-1} B' Omega u, A^{-1}).
// ---------------------------------------------------------------------------

struct BkmrState {
  int n = 0, p = 0, M = 0, L = 0;
  std::vector<double> Xk;        // M x p knots, col-major
  std::vector<double> r;         // p kernel bandwidths (0 == excluded)
  std::vector<uint8_t> delta;    // p inclusion indicators
  std::vector<double> rho;       // p slab values (r = delta * rho)
  std::vector<double> B, R;      // n x M, M x M  (col-major / row-major resp.)
  std::vector<double> g;         // M
  double tau = 1.0, alpha = 0.0, sigb2 = 1.0;
  std::vector<double> b;         // L cluster intercepts
};

// K[a,b] = exp(-sum_m r_m (Xa[a,m]-Xb[b,m])^2), Kout is na x nb col-major-by-b.
static void bk_kernel(const std::vector<double>& Xa, int na,
                      const std::vector<double>& Xb, int nb, int p,
                      const std::vector<double>& r, std::vector<double>& Kout) {
  Kout.assign((size_t)na * nb, 0.0);
  for (int j = 0; j < p; j++) {
    const double rj = r[j];
    if (rj == 0.0) continue;
    const double* xa = &Xa[(size_t)j * na];
    const double* xb = &Xb[(size_t)j * nb];
    for (int b = 0; b < nb; b++) {
      const double v = xb[b];
      double* col = &Kout[(size_t)b * na];
      for (int a = 0; a < na; a++) { const double d = xa[a] - v; col[a] += rj * d * d; }
    }
  }
  for (auto& v : Kout) v = std::exp(-v);
}

// R = K_MM is near-singular when two knots are close, so a fixed ridge is
// added.  The caller applies it once, before bk_core, so that A and log|R| are
// computed from the same R (required by the determinant-lemma identity).
static const double BK_RIDGE = 1e-8;
static void bk_regularize(std::vector<double>& R, int M) {
  for (int a = 0; a < M; a++) R[(size_t)a * M + a] += BK_RIDGE;
}

// Quantities shared by the h draw and the collapsed r likelihood.
struct BkmrCore {
  std::vector<double> A;     // M x M, Cholesky-factorised in place
  std::vector<double> Bou;   // B' Omega u
  double logdetA = 0.0, logdetR = 0.0, quad = 0.0;   // quad = (B'Omega u)' A^-1 (B'Omega u)
  bool ok = false;
};

// Build A = B'Omega B + R/tau, factorise, and form B'Omega u.
static BkmrCore bk_core(const std::vector<double>& B, int n, int M,
                        const std::vector<double>& R, double tau,
                        const std::vector<double>& om, const std::vector<double>& u) {
  BkmrCore c;
  c.A.assign((size_t)M * M, 0.0);
  for (int a = 0; a < M; a++) {
    const double* Ba = &B[(size_t)a * n];
    for (int b = 0; b <= a; b++) {
      const double* Bb = &B[(size_t)b * n];
      double s = 0.0;
      for (int i = 0; i < n; i++) s += om[i] * Ba[i] * Bb[i];
      c.A[(size_t)a * M + b] = c.A[(size_t)b * M + a] = s;
    }
  }
  for (int a = 0; a < M; a++)
    for (int b = 0; b < M; b++) c.A[(size_t)a * M + b] += R[(size_t)a * M + b] / tau;
  c.Bou.assign(M, 0.0);
  for (int a = 0; a < M; a++) {
    const double* Ba = &B[(size_t)a * n];
    double s = 0.0;
    for (int i = 0; i < n; i++) s += om[i] * Ba[i] * u[i];
    c.Bou[a] = s;
  }
  std::vector<double> Rc = R;      // R already carries the ridge (bk_regularize)
  if (!chol_lower(Rc, M)) return c;
  c.logdetR = 0.0;
  for (int a = 0; a < M; a++) c.logdetR += 2.0 * std::log(Rc[(size_t)a * M + a]);
  if (!chol_lower(c.A, M)) return c;
  c.logdetA = 0.0;
  for (int a = 0; a < M; a++) c.logdetA += 2.0 * std::log(c.A[(size_t)a * M + a]);
  std::vector<double> x = c.Bou;
  solve_lower(c.A, M, x); solve_upperT(c.A, M, x);
  c.quad = 0.0;
  for (int a = 0; a < M; a++) c.quad += c.Bou[a] * x[a];
  c.ok = true;
  return c;
}

// log N(u; 0, S), S = tau B R^-1 B' + Omega^-1 (h integrated out), by the
// matrix determinant lemma and Woodbury, reusing A from bk_core:
//   log|S|    = M log tau - log|R| - sum log om + log|A|
//   u'S^-1 u  = u'Omega u - (B'Omega u)' A^-1 (B'Omega u)
static double bk_collapsed_loglik(const BkmrCore& c, int M, double tau,
                                  const std::vector<double>& om,
                                  const std::vector<double>& u) {
  if (!c.ok) return -std::numeric_limits<double>::infinity();
  const int n = (int)u.size();
  double sumlogom = 0.0, uOu = 0.0;
  for (int i = 0; i < n; i++) { sumlogom += std::log(om[i]); uOu += om[i] * u[i] * u[i]; }
  const double logdetS = M * std::log(tau) - c.logdetR - sumlogom + c.logdetA;
  const double q = uOu - c.quad;
  return -0.5 * (logdetS + q) - 0.5 * n * std::log(2.0 * M_PI);
}


// ===========================================================================
// PART 3 -- THE BKMR GIBBS SAMPLER
// ===========================================================================
// One sweep: (1) augmentation; (2) alpha; (3) h = B g from its Gaussian full
// conditional; (4) tau | g ~ InvGamma(a_tau + M/2, b_tau + g'Rg/2);
// (5) b_l ~ N(S_l / (1/sigma_b^2 + W_l), 1 / (1/sigma_b^2 + W_l)) and
//     sigma_b^2 | b ~ InvGamma(a_b + L/2, b_b + sum b^2 / 2);
// (6) Metropolis update of one randomly chosen r_m with spike-and-slab
//     selection (r_m = delta_m * rho_m), using the collapsed likelihood with h
//     integrated out (h and r are strongly dependent); (7) refresh eta;
// (8) store draws and accumulate test-set probabilities.
//
// Prior scale of r: with standard normal covariates E[d_m^2] = 2, so a prior
// with E[r_m] = O(1) would make K_r close to the identity.  r_m ~ Gamma(a_r,
// rate p * b_r) gives E[r_m] = a_r / (p * b_r) = O(1/p) and an O(1) exponent.
// ---------------------------------------------------------------------------

struct BkmrPrior {
  double a_r = 1.0, b_r = 1.0;     // r_m ~ Gamma(a_r, rate = p * b_r)
  double pi_r = 0.5;               // P(delta_m = 1)
  double a_tau = 2.0, b_tau = 1.0; // tau ~ InvGamma
  double a_b = 2.0, b_b = 1.0;     // sigma_b^2 ~ InvGamma
  double rw_sd = 0.5;              // log-scale random walk for rho_m
};

static double log_gamma_pdf(double x, double a, double rate) {
  if (x <= 0.0) return -std::numeric_limits<double>::infinity();
  return a * std::log(rate) - std::lgamma(a) + (a - 1.0) * std::log(x) - rate * x;
}

// Pick M knots as a random subsample of the training rows, without replacement
// (deterministic given the RNG stream).  Duplicate covariate rows, as in the
// pooled arm, are harmless because R carries a ridge.
static void bk_choose_knots(const std::vector<double>& X, int n, int p, int M,
                            RNG& rng, std::vector<double>& Xk) {
  // Sampling is without replacement, so M may not exceed n.
  if (M > n) die("bkmr: M knots exceeds n rows (" + std::to_string(M) + " > " +
                 std::to_string(n) + ")");
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  for (int i = n - 1; i > 0; i--) std::swap(perm[i], perm[rng.unif_int(i + 1)]);
  Xk.assign((size_t)M * p, 0.0);
  for (int a = 0; a < M; a++)
    for (int j = 0; j < p; j++) Xk[(size_t)j * M + a] = X[(size_t)j * n + perm[a]];
}

struct BkmrOut {
  std::vector<double> pisum;        // ntest accumulated predicted probabilities
  std::vector<double> alpha_draws, sigb_draws, tau_draws;
  std::vector<std::vector<double>> b_draws;   // S x L  (raw)
  int S = 0, r_accept = 0, r_prop = 0;
  double mean_included = 0.0;
};

// One BKMR chain on one working data set (nfit rows).  `clusf` and `clust` hold
// 1-based cluster ids, used only when use_cluster.  Predictions are
// accumulated on Xt (ntest rows).
static BkmrOut bkmr_run(const std::vector<double>& Xf, int nfit, int p,
                        const std::vector<int>& clusf, int L,
                        const std::vector<uint8_t>& Yf,
                        const std::vector<double>& bwt,      // PG b / probit weight
                        const std::vector<double>& kap,      // PG kappa
                        bool logit, bool balanced, bool use_cluster,
                        const std::vector<double>& Xt, int ntest,
                        const std::vector<int>& clust,
                        int M, int niter, int burnin, int thin,
                        const BkmrPrior& pri, RNG& rng) {
  BkmrOut out;
  out.pisum.assign(ntest, 0.0);
  const double pg_tail = trigamma_asym(PG_TRUNC + 0.5);

  BkmrState st;
  st.n = nfit; st.p = p; st.M = M; st.L = L;
  bk_choose_knots(Xf, nfit, p, M, rng, st.Xk);
  st.r.assign(p, 0.0); st.rho.assign(p, 0.0); st.delta.assign(p, 0);
  for (int m = 0; m < p; m++) {
    st.rho[m] = pri.a_r / (pri.b_r * p);          // prior mean
    st.delta[m] = 1;
    st.r[m] = st.rho[m];
  }
  st.g.assign(M, 0.0);
  st.b.assign(L, 0.0);
  st.tau = 1.0; st.alpha = 0.0; st.sigb2 = 1.0;

  bk_kernel(Xf, nfit, st.Xk, M, p, st.r, st.B);
  bk_kernel(st.Xk, M, st.Xk, M, p, st.r, st.R);
  bk_regularize(st.R, M);

  std::vector<double> z(nfit), om(nfit), h(nfit, 0.0), u(nfit), eta(nfit, 0.0);
  std::vector<double> Bt, ht(ntest, 0.0);

  for (int it = 1; it <= niter; it++) {
    // ---- (1) augmentation -------------------------------------------------
    for (int i = 0; i < nfit; i++) {
      if (!logit) {
        const double w = balanced ? bwt[i] : 1.0;
        om[i] = w;
        z[i] = rprobit_latent(rng, eta[i], Yf[i], 1.0 / std::sqrt(w));
      } else {
        double ec = eta[i];
        if (ec > 30.0) ec = 30.0;
        if (ec < -30.0) ec = -30.0;
        om[i] = rpg_draw(rng, bwt[i], ec, pg_tail);
        z[i] = kap[i] / om[i];
      }
    }

    // ---- (2) alpha | .  ---------------------------------------------------
    {
      double sw = 0.0, sr = 0.0;
      for (int i = 0; i < nfit; i++) {
        const double bl = use_cluster ? st.b[clusf[i] - 1] : 0.0;
        sw += om[i];
        sr += om[i] * (z[i] - h[i] - bl);
      }
      const double va = 1.0 / (1.0 / (SIGMA_ALPHA * SIGMA_ALPHA) + sw);
      st.alpha = va * sr + std::sqrt(va) * rng.norm();
    }

    // ---- (3) h = B g | .  (exact Gaussian full conditional) ---------------
    for (int i = 0; i < nfit; i++)
      u[i] = z[i] - st.alpha - (use_cluster ? st.b[clusf[i] - 1] : 0.0);
    BkmrCore core = bk_core(st.B, nfit, M, st.R, st.tau, om, u);
    if (!core.ok) die("bkmr: A = B'OmegaB + R/tau is not SPD");
    {
      std::vector<double> mu = core.Bou;
      solve_lower(core.A, M, mu); solve_upperT(core.A, M, mu);
      std::vector<double> xi(M);
      for (int a = 0; a < M; a++) xi[a] = rng.norm();
      solve_upperT(core.A, M, xi);            // Cov(L^-T xi) = A^-1
      for (int a = 0; a < M; a++) st.g[a] = mu[a] + xi[a];
      for (int i = 0; i < nfit; i++) {
        double v = 0.0;
        for (int a = 0; a < M; a++) v += st.B[(size_t)a * nfit + i] * st.g[a];
        h[i] = v;
      }
    }

    // ---- (4) tau | g ~ InvGamma(a + M/2, b + g'Rg/2) ----------------------
    {
      double gRg = 0.0;
      for (int a = 0; a < M; a++) {
        double s2 = 0.0;
        for (int b2 = 0; b2 < M; b2++) s2 += st.R[(size_t)a * M + b2] * st.g[b2];
        gRg += st.g[a] * s2;
      }
      if (gRg < 0.0) gRg = 0.0;
      const double sh = pri.a_tau + 0.5 * M, rt = pri.b_tau + 0.5 * gRg;
      st.tau = rt / rng.gamma(sh);            // InvGamma via 1/Gamma
      if (!(st.tau > 1e-12)) st.tau = 1e-12;
    }

    // ---- (5) cluster intercepts and their variance ------------------------
    if (use_cluster) {
      std::vector<double> W(L, 0.0), S(L, 0.0);
      for (int i = 0; i < nfit; i++) {
        const int l = clusf[i] - 1;
        W[l] += om[i];
        S[l] += om[i] * (z[i] - st.alpha - h[i]);
      }
      for (int l = 0; l < L; l++) {
        const double prec = 1.0 / st.sigb2 + W[l];
        const double v = 1.0 / prec;
        st.b[l] = v * S[l] + std::sqrt(v) * rng.norm();
      }
      double ss = 0.0;
      for (int l = 0; l < L; l++) ss += st.b[l] * st.b[l];
      st.sigb2 = (pri.b_b + 0.5 * ss) / rng.gamma(pri.a_b + 0.5 * L);
      if (!(st.sigb2 > 1e-12)) st.sigb2 = 1e-12;
    }

    // ---- (6) random-scan spike-and-slab update of ONE r_m -----------------
    {
      // Recompute u and A at the current tau and b (redrawn in steps 4-5), so
      // that the current and proposed collapsed likelihoods are evaluated at
      // the same tau and b and their difference is a valid Metropolis ratio.
      for (int i = 0; i < nfit; i++)
        u[i] = z[i] - st.alpha - (use_cluster ? st.b[clusf[i] - 1] : 0.0);
      BkmrCore cur = bk_core(st.B, nfit, M, st.R, st.tau, om, u);
      if (!cur.ok) die("bkmr: A = B'OmegaB + R/tau is not SPD (theta step)");
      const int m = rng.unif_int(p);
      const double ll_cur = bk_collapsed_loglik(cur, M, st.tau, om, u);
      std::vector<double> rprop = st.r;
      bool toggle = (rng.unif() < 0.5);
      double log_mh = 0.0;
      double rho_prop = st.rho[m];
      uint8_t del_prop = st.delta[m];
      if (toggle) {
        if (st.delta[m] == 1) {                       // ON -> OFF
          del_prop = 0; rprop[m] = 0.0;
          log_mh = std::log(1.0 - pri.pi_r) - std::log(pri.pi_r);
        } else {                                      // OFF -> ON, rho ~ prior
          del_prop = 1;
          rho_prop = rng.gamma(pri.a_r) / (pri.b_r * p);
          rprop[m] = rho_prop;
          log_mh = std::log(pri.pi_r) - std::log(1.0 - pri.pi_r);
        }
      } else {
        if (st.delta[m] == 0) { out.r_prop++; goto r_done; }   // nothing to refresh
        rho_prop = st.rho[m] * std::exp(pri.rw_sd * rng.norm());
        rprop[m] = rho_prop;
        // symmetric in log rho, so the ratio carries the Gamma prior and the
        // Jacobian rho'/rho of the log transform
        log_mh = log_gamma_pdf(rho_prop, pri.a_r, pri.b_r * p)
               - log_gamma_pdf(st.rho[m], pri.a_r, pri.b_r * p)
               + std::log(rho_prop) - std::log(st.rho[m]);
      }
      {
        std::vector<double> Bp, Rp;
        bk_kernel(Xf, nfit, st.Xk, M, p, rprop, Bp);
        bk_kernel(st.Xk, M, st.Xk, M, p, rprop, Rp);
        bk_regularize(Rp, M);
        BkmrCore cp = bk_core(Bp, nfit, M, Rp, st.tau, om, u);
        const double ll_prop = bk_collapsed_loglik(cp, M, st.tau, om, u);
        out.r_prop++;
        if (std::log(rng.unif()) < ll_prop - ll_cur + log_mh) {
          out.r_accept++;
          st.r = rprop; st.rho[m] = rho_prop; st.delta[m] = del_prop;
          st.B.swap(Bp); st.R.swap(Rp);
          // g and h are stale under the new kernel; redraw h from its exact
          // full conditional so the state is coherent before eta is refreshed.
          std::vector<double> mu = cp.Bou;
          solve_lower(cp.A, M, mu); solve_upperT(cp.A, M, mu);
          std::vector<double> xi(M);
          for (int a = 0; a < M; a++) xi[a] = rng.norm();
          solve_upperT(cp.A, M, xi);
          for (int a = 0; a < M; a++) st.g[a] = mu[a] + xi[a];
          for (int i = 0; i < nfit; i++) {
            double v = 0.0;
            for (int a = 0; a < M; a++) v += st.B[(size_t)a * nfit + i] * st.g[a];
            h[i] = v;
          }
        }
      }
      r_done:;
    }

    // ---- (7) refresh eta --------------------------------------------------
    for (int i = 0; i < nfit; i++)
      eta[i] = st.alpha + h[i] + (use_cluster ? st.b[clusf[i] - 1] : 0.0);

    // ---- (8) keep ---------------------------------------------------------
    if (it > burnin && (it - burnin - 1) % thin == 0) {
      out.S++;
      out.alpha_draws.push_back(st.alpha);
      out.tau_draws.push_back(st.tau);
      out.sigb_draws.push_back(st.sigb2);
      out.b_draws.push_back(st.b);
      int nin = 0;
      for (int m = 0; m < p; m++) nin += st.delta[m];
      out.mean_included += nin;
      if (ntest > 0) {
        bk_kernel(Xt, ntest, st.Xk, M, p, st.r, Bt);
        for (int i = 0; i < ntest; i++) {
          double v = 0.0;
          for (int a = 0; a < M; a++) v += Bt[(size_t)a * ntest + i] * st.g[a];
          ht[i] = v;
        }
        for (int i = 0; i < ntest; i++) {
          const double bl = use_cluster ? st.b[clust[i] - 1] : 0.0;
          const double e2 = st.alpha + ht[i] + bl;
          out.pisum[i] += logit ? (1.0 / (1.0 + std::exp(-e2))) : norm_cdf(e2);
        }
      }
    }
  }
  if (out.S > 0) out.mean_included /= out.S;
  return out;
}


// ===========================================================================
// PART 4 -- THE FIT DRIVER
// ===========================================================================
// Simulates the data set exactly as the engine does (same data seed), fits the
// requested arm and writes the engine's summary CSVs (metrics 30 columns,
// params 20, calib 15, roc 13, runtime 13), so report/aggregate.sh and
// report/scenario_report.py read them unchanged.  The method stem is
// <model>_<link>_<weight>_<spatial>, e.g. bkmr_probit_none_iid or
// rfpool_probit_balanced_off: component off is encoded in the model name (as
// pbart is for BART) and the cluster setting (off | iid) in the spatial column.
// ---------------------------------------------------------------------------

struct CompCfg {
  std::string dgm = "graded", model = "bkmr", link = "probit",
              weight = "none", cluster = "none", component = "on", outdir;
  int K = 10, rep = 1, n = 1500, ntest = 4000;
  int niter = 6000, burnin = 3000, thin = 15, knots = 100, ntree = 200;
};

static void comp_run_fit(const CompCfg& cfg) {
  const bool pooled = (cfg.component == "off");
  const bool use_cluster = (cfg.cluster == "iid");
  const bool logit = (cfg.link == "logit");
  const bool balanced = (cfg.weight == "balanced");
  const bool is_rf = (cfg.model == "rf");
  if (is_rf && logit)
    die("rf has no link function; --link logit would duplicate the probit arm");

  set_dgm(cfg.dgm);
  const int K = cfg.K, n = cfg.n, ntest = cfg.ntest;
  RNG dgm_rng((uint64_t)data_seed_for(K, n, cfg.rep));
  SimData sim = simulate_study(dgm_rng, n, ntest, K);
  const int L = sim.L, p = P_EXPO + Q_CONF;

  std::vector<double> Xall((size_t)n * p), Xt((size_t)ntest * p);
  std::copy(sim.X.begin(), sim.X.end(), Xall.begin());
  std::copy(sim.C.begin(), sim.C.end(), Xall.begin() + (size_t)n * P_EXPO);
  std::copy(sim.Xt.begin(), sim.Xt.end(), Xt.begin());
  std::copy(sim.Ct.begin(), sim.Ct.end(), Xt.begin() + (size_t)ntest * P_EXPO);

  // ---- class weights, same rule as the engine's run_fit -------------------
  std::vector<double> w1(K, 1.0), w0(K, 1.0);
  double npos_all = 0.0;
  for (int k = 0; k < K; k++) {
    double n1 = 0;
    for (int i = 0; i < n; i++) n1 += sim.Y[(size_t)k * n + i];
    npos_all += n1;
    if (balanced && !pooled) {
      const double n0 = n - n1;
      if (n1 == 0 || n0 == 0) die("class_weights: every outcome needs both classes");
      w1[k] = n / (2.0 * n1); w0[k] = n / (2.0 * n0);
    }
  }
  if (pooled && balanced) {
    const double N = (double)n * K, n1 = npos_all, n0 = N - n1;
    if (n1 == 0 || n0 == 0) die("class_weights: the pooled outcome needs both classes");
    for (int k = 0; k < K; k++) { w1[k] = N / (2.0 * n1); w0[k] = N / (2.0 * n0); }
  }

  const std::string mstr = cfg.model + (pooled ? "pool" : "");
  const std::string sstr = use_cluster ? "iid" : "off";
  const std::string stem = mstr + "_" + cfg.link + "_" + cfg.weight + "_" + sstr;

  std::vector<double> pihat_t((size_t)K * ntest, 0.0), pihat_tr((size_t)K * n, 0.0);
  std::vector<double> alpha_m(K, NAN), b_mean((size_t)K * L, NAN);
  std::vector<std::vector<double>> alpha_dr(K), tau_dr(K), sig_dr(K);
  std::vector<std::vector<std::vector<double>>> b_dr(K);
  int S_draws = 0;
  double sps = 0.0;
  const auto t_start = std::chrono::steady_clock::now();

  // The pooled arms fit ONE model to the n*K stacked rows and broadcast it, so
  // both branches below loop over `nchain` units and then fan the result out.
  const int nchain = pooled ? 1 : K;
  const int nfit = pooled ? n * K : n;
  std::vector<double> Xf, bwt(nfit, 1.0), kap(nfit, 0.0);
  std::vector<int> areaf(nfit);
  std::vector<uint8_t> Yf(nfit);
  if (pooled) {
    Xf.assign((size_t)nfit * p, 0.0);
    for (int j = 0; j < p; j++)
      for (int k = 0; k < K; k++)
        std::copy(Xall.begin() + (size_t)j * n, Xall.begin() + (size_t)(j + 1) * n,
                  Xf.begin() + (size_t)j * nfit + (size_t)k * n);
    for (int k = 0; k < K; k++)
      for (int i = 0; i < n; i++) {
        areaf[(size_t)k * n + i] = sim.area[i];
        Yf[(size_t)k * n + i] = sim.Y[(size_t)k * n + i];
      }
  } else {
    Xf = Xall;
    areaf = sim.area;
  }

  for (int c = 0; c < nchain; c++) {
    if (!pooled) for (int i = 0; i < n; i++) Yf[i] = sim.Y[(size_t)c * n + i];
    for (int i = 0; i < nfit; i++) {
      const int k = pooled ? (i / n) : c;
      const double y = Yf[i];
      bwt[i] = w1[k] * y + w0[k] * (1.0 - y);
      kap[i] = 0.5 * (w1[k] * y - w0[k] * (1.0 - y));
    }
    // one RNG stream per (cell, method, chain)
    RNG rng((uint64_t)(data_seed_for(K, n, cfg.rep) * 1000003ULL
                       + std::hash<std::string>{}(stem) % 100003ULL + c));

    std::vector<double> pte(ntest, 0.0), ptr(nfit, 0.0);
    if (is_rf) {
      RFParams pr;
      pr.ntree = cfg.ntree; pr.min_node = 5; pr.use_cluster = use_cluster;
      std::vector<double> y(nfit), w(nfit);
      for (int i = 0; i < nfit; i++) { y[i] = Yf[i]; w[i] = balanced ? bwt[i] : 1.0; }
      RFModel mod;
      rf_fit(mod, Xf, nfit, p, areaf, L, y, w, pr, rng);
      rf_predict(mod, Xt, ntest, sim.areat, pte);
      rf_predict(mod, Xf, nfit, areaf, ptr);
    } else {
      BkmrOut bo = bkmr_run(Xf, nfit, p, areaf, L, Yf, bwt, kap, logit, balanced,
                            use_cluster, Xt, ntest, sim.areat,
                            cfg.knots, cfg.niter, cfg.burnin, cfg.thin, BkmrPrior(), rng);
      S_draws = bo.S;
      for (int i = 0; i < ntest; i++) pte[i] = bo.pisum[i] / bo.S;
      for (int k = 0; k < (pooled ? K : 1); k++) {
        const int kk = pooled ? k : c;
        alpha_dr[kk] = bo.alpha_draws;
        tau_dr[kk] = bo.tau_draws;
        sig_dr[kk] = bo.sigb_draws;
        b_dr[kk] = bo.b_draws;
      }
    }
    for (int k = 0; k < K; k++) {
      if (!pooled && k != c) continue;
      for (int i = 0; i < ntest; i++) pihat_t[(size_t)k * ntest + i] = pte[i];
      for (int i = 0; i < n; i++)
        pihat_tr[(size_t)k * n + i] = is_rf ? ptr[pooled ? (size_t)k * n + i : (size_t)i] : 0.0;
    }
  }
  const double runtime =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  if (!is_rf && S_draws > 0) sps = runtime / (double)(cfg.niter * nchain);

  // ---- write the summaries, in the engine's schema -----------------------
  char knbuf[64], repbuf[32];
  std::snprintf(knbuf, sizeof knbuf, "K%d_n%d", K, n);
  std::snprintf(repbuf, sizeof repbuf, "rep%02d", cfg.rep);
  std::error_code ec;
  std::filesystem::path sdir = std::filesystem::path(cfg.outdir) / "summary" / knbuf / repbuf;
  std::filesystem::path fdir = std::filesystem::path(cfg.outdir) / "fits" / knbuf / repbuf;
  std::filesystem::create_directories(sdir, ec);
  std::filesystem::create_directories(fdir, ec);

  const std::string pfx = std::to_string(cfg.rep) + "," + std::to_string(K) + "," +
                          std::to_string(n) + "," + mstr + "," + cfg.link + "," +
                          cfg.weight + "," + sstr + "," + stem;
  const std::string sfx = "," + DGM_NAME;

  std::ofstream fmet(sdir / (stem + ".metrics.csv"));
  std::ofstream fcal(sdir / (stem + ".calib.csv"));
  std::ofstream froc(sdir / (stem + ".roc.csv"));
  if (!fmet || !fcal || !froc) die("cannot open summary CSVs in " + sdir.string());
  fmet << "rep,K,n,model,link,weight,spatial,method,category,scope,outcome,county,"
          "npts,npos,prev,rmse,mae,bias,brier,logloss,cor_pi,auc,thr_youden,"
          "sens_y,spec_y,sens_05,spec_05,sens_prev,spec_prev,dgm\n";
  fcal << "rep,K,n,model,link,weight,spatial,method,category,outcome,bin,"
          "mean_pihat,obs_freq,count,dgm\n";
  froc << "rep,K,n,model,link,weight,spatial,method,category,outcome,fpr,tpr,dgm\n";

  std::vector<double> roc_grid;
  for (int g = 0; g <= 50; g++) roc_grid.push_back(g * 0.02);

  for (int k = 0; k < K; k++) {
    const std::string& cat = sim.category[k];
    std::vector<double> ph(ntest), pt(ntest);
    std::vector<uint8_t> yy(ntest);
    for (int i = 0; i < ntest; i++) {
      ph[i] = pihat_t[(size_t)k * ntest + i];
      pt[i] = sim.pit[(size_t)k * ntest + i];
      yy[i] = sim.Yt[(size_t)k * ntest + i];
    }
    auto emit = [&](const std::string& scope, int county,
                    const std::vector<double>& ph2, const std::vector<double>& pt2,
                    const std::vector<uint8_t>& yy2) -> RocRes {
      const int np = (int)ph2.size();
      int npos = 0;
      for (uint8_t v : yy2) npos += v;
      const double prv = np > 0 ? (double)npos / np : NAN;
      const double rm = rmse_of(ph2, pt2), ma = mae_of(ph2, pt2);
      double bi = 0.0;
      for (int i = 0; i < np; i++) bi += ph2[i] - pt2[i];
      bi = np > 0 ? bi / np : NAN;
      const double br = brier_of(ph2, yy2), ll = logloss_of(ph2, yy2);
      const double cpi = cor_or_na(ph2, pt2);
      RocRes rc = roc_stats(ph2, yy2);
      double s05, sp05, spv = NAN, spsp = NAN;
      sens_spec_at(ph2, yy2, 0.5, s05, sp05);
      if (std::isfinite(prv)) sens_spec_at(ph2, yy2, prv, spv, spsp);
      fmet << pfx << ',' << cat << ',' << scope << ',' << (k + 1) << ',' << county << ','
           << np << ',' << npos << ',' << g6(prv) << ',' << g6(rm) << ',' << g6(ma) << ','
           << g6(bi) << ',' << g6(br) << ',' << g6(ll) << ',' << g6(cpi) << ','
           << g6(rc.auc) << ',' << g17(rc.thr) << ',' << g6(rc.sens) << ',' << g6(rc.spec)
           << ',' << g6(s05) << ',' << g6(sp05) << ',' << g6(spv) << ',' << g6(spsp)
           << sfx << '\n';
      return rc;
    };
    RocRes rc = emit("outcome", 0, ph, pt, yy);
    if (!rc.fpr.empty()) {
      std::vector<double> ti = interp_roc(rc.fpr, rc.tpr, roc_grid);
      for (size_t g = 0; g < roc_grid.size(); g++)
        froc << pfx << ',' << cat << ',' << (k + 1) << ',' << g6(roc_grid[g]) << ','
             << g6(ti[g]) << sfx << '\n';
    }
    const int nb = 10;
    std::vector<double> binsum(nb, 0.0), biny(nb, 0.0);
    std::vector<int> binc(nb, 0);
    for (int i = 0; i < ntest; i++) {
      int b = (int)std::floor(ph[i] * nb) + 1;
      if (b < 1) b = 1;
      if (b > nb) b = nb;
      binsum[b - 1] += ph[i]; biny[b - 1] += yy[i]; binc[b - 1]++;
    }
    for (int b = 0; b < nb; b++)
      if (binc[b] > 0)
        fcal << pfx << ',' << cat << ',' << (k + 1) << ',' << (b + 1) << ','
             << g6(binsum[b] / binc[b]) << ',' << g6(biny[b] / binc[b]) << ','
             << binc[b] << sfx << '\n';
    for (int l = 1; l <= L; l++) {
      std::vector<double> ph2, pt2;
      std::vector<uint8_t> yy2;
      for (int i = 0; i < ntest; i++)
        if (sim.areat[i] == l) { ph2.push_back(ph[i]); pt2.push_back(pt[i]); yy2.push_back(yy[i]); }
      if (ph2.empty()) continue;
      emit("outcome_county", l, ph2, pt2, yy2);
    }
  }
  if (!fmet || !fcal || !froc) die("summary CSV write failed in " + sdir.string());

  // ---- params: BKMR only (RF has no posterior, so it emits NO params file)
  if (!is_rf) {
    std::ofstream fpar(sdir / (stem + ".params.csv"));
    if (!fpar) die("cannot open params CSV in " + sdir.string());
    fpar << "rep,K,n,model,link,weight,spatial,method,param,outcome,index,category,"
            "truth,mean,sd,q025,q975,covered,err,dgm\n";
    auto prow = [&](const char* param, int k1, int idx, double truth,
                    const std::vector<double>& dv) {
      PostSum ps = post_sum(dv);
      std::string cov = "NA", err = "NA";
      if (std::isfinite(truth) && std::isfinite(ps.q025)) {
        cov = (truth >= ps.q025 && truth <= ps.q975) ? "1" : "0";
        err = g6(ps.mean - truth);
      }
      fpar << pfx << ',' << param << ',' << k1 << ',' << idx << ','
           << sim.category[k1 - 1] << ',' << g6(truth) << ',' << g6(ps.mean) << ','
           << g6(ps.sd) << ',' << g6(ps.q025) << ',' << g6(ps.q975) << ','
           << cov << ',' << err << sfx << '\n';
    };
    for (int k = 0; k < K; k++) {
      if (alpha_dr[k].empty()) continue;
      prow("alpha", k + 1, 0, sim.alpha_true[k], alpha_dr[k]);
      prow("tau", k + 1, 0, NAN, tau_dr[k]);
      if (use_cluster) {
        prow("sigma_b2", k + 1, 0, NAN, sig_dr[k]);
        const int S = (int)b_dr[k].size();
        // Score the identified quantities, as the engine does for alpha and
        // phi: alpha_adj = alpha + mean_l(b_l) and phic_l = b_l - mean_l(b_l).
        // Raw b is not scored: its level is confounded with alpha.
        std::vector<double> aadj(S);
        for (int s = 0; s < S; s++) {
          double m = 0.0;
          for (int l = 0; l < L; l++) m += b_dr[k][s][l];
          aadj[s] = alpha_dr[k][s] + m / L;
        }
        prow("alpha_adj", k + 1, 0, sim.alpha_true[k], aadj);
        for (int l = 0; l < L; l++) {
          std::vector<double> dv(S);
          for (int s = 0; s < S; s++) {
            double m = 0.0;
            for (int l2 = 0; l2 < L; l2++) m += b_dr[k][s][l2];
            dv[s] = b_dr[k][s][l] - m / L;
          }
          prow("phic", k + 1, l + 1, sim.phi_true[(size_t)k * L + l], dv);
        }
      }
    }
    if (!fpar) die("params CSV write failed in " + sdir.string());
  }

  // ---- runtime -----------------------------------------------------------
  {
    double cor = NAN;
    if (is_rf) {
      std::vector<double> a, b;
      for (int k = 0; k < K; k++)
        for (int i = 0; i < n; i++) {
          a.push_back(pihat_tr[(size_t)k * n + i]);
          b.push_back(sim.pi[(size_t)k * n + i]);
        }
      cor = cor_or_na(a, b);
    }
    std::ofstream frt(sdir / (stem + ".runtime.csv"));
    if (!frt) die("cannot open runtime CSV in " + sdir.string());
    frt << "rep,K,n,model,link,weight,spatial,method,runtime_seconds,s_per_sweep,"
           "train_pi_cor,a_reject_exhausted,dgm\n";
    frt << pfx << ',' << g6(runtime) << ',' << g6(sps) << ',' << g6(cor) << ','
        << 0 << sfx << '\n';
    if (!frt) die("runtime CSV write failed in " + sdir.string());
  }

  // ---- .done sentinel, same record the engine writes ---------------------
  {
    std::ofstream dn(fdir / (stem + ".done"), std::ios::trunc);
    if (!dn) die("cannot write .done sentinel");
    dn << "study32 fit sentinel v1\n"
       << "niter " << (is_rf ? 0 : cfg.niter) << '\n'
       << "burnin " << (is_rf ? 0 : cfg.burnin) << '\n'
       << "thin " << (is_rf ? 0 : cfg.thin) << '\n'
       << "ntest " << cfg.ntest << '\n'
       << "S " << S_draws << '\n'
       << "K " << K << '\n'
       << "n " << n << '\n'
       << "rep " << cfg.rep << '\n'
       << "method " << stem << '\n'
       << "method_index -1\n"
       // RF runs no chain: it records niter/burnin/thin = 0 and `estimator
       // point`, which report/aggregate.sh leaves out of its chain check.
       << "estimator " << (is_rf ? "point" : "mcmc") << '\n'
       << "dgm " << DGM_NAME << '\n'
       << "data_seed " << data_seed_for(K, n, cfg.rep) << '\n'
       << "fit_seed -1\n"
       << "a_reject_exhausted 0\n";
  }
  std::printf("COMP %s dgm=%s K=%d n=%d rep=%d runtime=%.1fs S=%d\n",
              stem.c_str(), DGM_NAME.c_str(), K, n, cfg.rep, runtime, S_draws);
}

static void comp_usage() {
  std::fprintf(stderr,
    "usage: competitors fit --dgm D --K K --rep R --n N --model rf|bkmr\n"
    "         --link probit|logit --weight none|balanced --cluster none|iid\n"
    "         --component on|off --ntest T [--niter I --burnin B --thin T\n"
    "          --knots M --ntree B] --outdir DIR\n");
}

#ifndef COMPETITORS_NO_MAIN
int main(int argc, char** argv) {
  if (argc < 2) { comp_usage(); return 2; }
  const std::string cmd = argv[1];
  if (cmd != "fit") { comp_usage(); return 2; }
  CompCfg c;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--dgm") c.dgm = v;
    else if (k == "--model") c.model = v;
    else if (k == "--link") c.link = v;
    else if (k == "--weight") c.weight = v;
    else if (k == "--cluster") c.cluster = v;
    else if (k == "--component") c.component = v;
    else if (k == "--outdir") c.outdir = v;
    else if (k == "--K") c.K = std::stoi(v);
    else if (k == "--rep") c.rep = std::stoi(v);
    else if (k == "--n") c.n = std::stoi(v);
    else if (k == "--ntest") c.ntest = std::stoi(v);
    else if (k == "--niter") c.niter = std::stoi(v);
    else if (k == "--burnin") c.burnin = std::stoi(v);
    else if (k == "--thin") c.thin = std::stoi(v);
    else if (k == "--knots") c.knots = std::stoi(v);
    else if (k == "--ntree") c.ntree = std::stoi(v);
    else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  if (c.outdir.empty()) { std::fprintf(stderr, "--outdir is required\n"); return 2; }
  if (c.model != "rf" && c.model != "bkmr") { std::fprintf(stderr, "--model must be rf|bkmr\n"); return 2; }
  if (c.cluster != "none" && c.cluster != "iid") { std::fprintf(stderr, "--cluster must be none|iid\n"); return 2; }
  if (c.component != "on" && c.component != "off") { std::fprintf(stderr, "--component must be on|off\n"); return 2; }
  if (c.weight != "none" && c.weight != "balanced") { std::fprintf(stderr, "--weight must be none|balanced\n"); return 2; }
  if (c.link != "probit" && c.link != "logit") { std::fprintf(stderr, "--link must be probit|logit\n"); return 2; }
  comp_run_fit(c);
  return 0;
}

#endif  // COMPETITORS_NO_MAIN
#endif  // COMPETITORS_CPP_INCLUDED
