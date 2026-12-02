/* study32.cpp: self-contained C++17 simulation engine for SG-BART (standard library only).
 *
 * Fitted model for subject i in area s_i and binary outcome k = 1..K:
 *   eta_ik = alpha_k + f_k(x_i, c_i) + phi_{k,s_i},   P(Y_ik = 1) = g^{-1}(eta_ik),
 * with g probit (Albert-Chib) or logit (Polya-Gamma), f_k a sum of BART ensembles
 * (linear for glm), and phi = A phitilde with A lower triangular and the rows of
 * phitilde independent DAGAR(rho_k) fields over the L areas.
 *
 * Design: p exposures in G classes of 6 (p = 48, G = 8; highdim: 72, 12) plus
 * q = 2 confounders; K in {2, 10} rare outcomes; n in {500, 1500, 4000}; ntest =
 * 4000. DGMs (--dgm): graded (default), flat, prior, spatialheavy, highdim, sparse.
 * Models (--model): glm, ubart, sgbart, ibart, sgbarteq, pbart; crossing each with
 * link x class weights x spatial term gives 48 methods per data set.
 *
 * Usage:
 *   study32 fit --K 2 --rep 1 --n 500 --model sgbart --link probit --weight none
 *       --spatial on --niter 30000 --burnin 15000 --thin 50 --ntest 4000 --outdir OUT
 *       [--dgm graded]
 *   study32 predict --fit FILE --points pts.csv --county 3 --component g4 --out out.csv
 *   study32 summarize --fit FILE --out out.csv
 *   study32 pdp --fit FILE --out PREFIX [--nbg 150] [--stride 5]
 *
 * `fit` writes OUT/fits/K<K>_n<n>/rep<NN>/<method>.bin (draws) and .done, and the
 * per-fit metrics/params/calib/roc/runtime CSVs under OUT/summary/; see README.md.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ===== Small utilities =====

static void die(const std::string& msg) {
  std::fprintf(stderr, "study32: %s\n", msg.c_str());
  std::exit(1);
}

struct BW {  // byte writer (little-endian host assumed: x86-64 / arm64)
  std::vector<uint8_t> buf;
  void raw(const void* p, size_t nb) {
    const uint8_t* q = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), q, q + nb);
  }
  void u8v(uint8_t v) { raw(&v, 1); }
  void u32v(uint32_t v) { raw(&v, 4); }
  void i32v(int32_t v) { raw(&v, 4); }
  void i64v(int64_t v) { raw(&v, 8); }
  void f64v(double v) { raw(&v, 8); }
  void str(const std::string& s) { u32v(static_cast<uint32_t>(s.size())); raw(s.data(), s.size()); }
};

struct BR {  // byte reader
  const uint8_t* p;
  const uint8_t* end;
  BR(const uint8_t* data, size_t nb) : p(data), end(data + nb) {}
  void need(size_t nb) const { if (p + nb > end) die("fit file truncated / corrupt"); }
  uint8_t u8v() { need(1); uint8_t v = *p; p += 1; return v; }
  uint32_t u32v() { need(4); uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; }
  int32_t i32v() { need(4); int32_t v; std::memcpy(&v, p, 4); p += 4; return v; }
  int64_t i64v() { need(8); int64_t v; std::memcpy(&v, p, 8); p += 8; return v; }
  double f64v() { need(8); double v; std::memcpy(&v, p, 8); p += 8; return v; }
  std::string str() {
    uint32_t nb = u32v(); need(nb);
    std::string s(reinterpret_cast<const char*>(p), nb); p += nb; return s;
  }
};

// ===== Random numbers: mt19937_64 with hand-written distributions =====

struct RNG {
  std::mt19937_64 g;
  bool has_spare = false;
  double spare = 0.0;
  explicit RNG(uint64_t seed) : g(seed) {}
  // Uniform on the open interval (0,1) with 53-bit resolution.
  double unif() { return (static_cast<double>(g() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
  double norm() {  // Marsaglia polar
    if (has_spare) { has_spare = false; return spare; }
    double u, v, s;
    do { u = 2.0 * unif() - 1.0; v = 2.0 * unif() - 1.0; s = u * u + v * v; } while (s >= 1.0 || s == 0.0);
    double f = std::sqrt(-2.0 * std::log(s) / s);
    spare = v * f; has_spare = true;
    return u * f;
  }
  double expdraw() { return -std::log(unif()); }
  int unif_int(int n) {  // uniform on 0..n-1
    if (n <= 1) return 0;
    int v = static_cast<int>(unif() * n);
    return v >= n ? n - 1 : v;
  }
  // Gamma(a, 1) by Marsaglia-Tsang; a < 1 via Gamma(a + 1) * U^(1/a).
  double gamma(double a) {
    if (a <= 0.0) die("rgamma: shape must be > 0");
    if (a < 1.0) {
      double u = unif();
      return gamma(a + 1.0) * std::pow(u, 1.0 / a);
    }
    double d = a - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
      double x, v;
      do { x = norm(); v = 1.0 + c * x; } while (v <= 0.0);
      v = v * v * v;
      double u = unif();
      double x2 = x * x;
      if (u < 1.0 - 0.0331 * x2 * x2) return d * v;
      if (std::log(u) < 0.5 * x2 + d * (1.0 - v + std::log(v))) return d * v;
    }
  }
};

// ===== Scalar math helpers =====

static inline double norm_cdf(double x) { return 0.5 * std::erfc(-x * 0.7071067811865475244); }

static inline double expit_clamped(double eta) {  // logistic, eta clamped to +-30
  if (eta > 30.0) eta = 30.0;
  if (eta < -30.0) eta = -30.0;
  return 1.0 / (1.0 + std::exp(-eta));
}

// Inverse link: probit clamps eta to +-8, logit to +-30.
static inline double inv_link(double eta, bool logit) {
  if (logit) return expit_clamped(eta);
  if (eta > 8.0) eta = 8.0;
  if (eta < -8.0) eta = -8.0;
  return norm_cdf(eta);
}

// Acklam's inverse normal CDF (used only for the alpha initialisation).
static double qnorm_(double pp) {
  static const double a[6] = {-3.969683028665376e+01, 2.209460984245205e+02,
                              -2.759285104469687e+02, 1.383577518672690e+02,
                              -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[5] = {-5.447609879822406e+01, 1.615858368580409e+02,
                              -1.556989798598866e+02, 6.680131188771972e+01,
                              -1.328068155288572e+01};
  static const double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01,
                              -2.400758277161838e+00, -2.549732539343734e+00,
                              4.374664141464968e+00,  2.938163982698783e+00};
  static const double d[4] = {7.784695709041462e-03, 3.224671290700398e-01,
                              2.445134137142996e+00, 3.754408661907416e+00};
  if (pp <= 0.0 || pp >= 1.0) die("qnorm: p out of (0,1)");
  double q, r, x;
  if (pp < 0.02425) {
    q = std::sqrt(-2.0 * std::log(pp));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  } else if (pp <= 0.97575) {
    q = pp - 0.5; r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  } else {
    q = std::sqrt(-2.0 * std::log(1.0 - pp));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
         ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  return x;
}

static inline double logit_(double p) { return std::log(p) - std::log1p(-p); }

// trigamma via the asymptotic series (accurate for large x; used at x = 200.5)
static double trigamma_asym(double x) {
  double inv = 1.0 / x, inv2 = inv * inv;
  return inv + 0.5 * inv2 + inv2 * inv * (1.0 / 6.0) - inv2 * inv2 * inv * (1.0 / 30.0) +
         inv2 * inv2 * inv2 * inv * (1.0 / 42.0) - inv2 * inv2 * inv2 * inv2 * inv * (1.0 / 30.0);
}

static double pearson_cor(const std::vector<double>& x, const std::vector<double>& y) {
  size_t n = x.size();
  double mx = 0, my = 0;
  for (size_t i = 0; i < n; i++) { mx += x[i]; my += y[i]; }
  mx /= n; my /= n;
  double sxy = 0, sxx = 0, syy = 0;
  for (size_t i = 0; i < n; i++) {
    double dx = x[i] - mx, dy = y[i] - my;
    sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
  }
  if (sxx <= 0 || syy <= 0) return 0.0;
  return sxy / std::sqrt(sxx * syy);
}

// R type-7 quantile on an already-sorted vector.
static double quantile7(const std::vector<double>& sorted, double p) {
  size_t m = sorted.size();
  if (m == 0) return NAN;
  if (m == 1) return sorted[0];
  double h = (m - 1) * p;
  size_t lo = static_cast<size_t>(std::floor(h));
  if (lo >= m - 1) return sorted[m - 1];
  return sorted[lo] + (h - lo) * (sorted[lo + 1] - sorted[lo]);
}

// CSV numeric formatting: %.6g, non-finite values as "NA" (R-friendly).
static std::string g6(double v) {
  if (!std::isfinite(v)) return "NA";
  char b[40];
  std::snprintf(b, sizeof(b), "%.6g", v);
  return b;
}

// Round-trip (%.17g) formatting, used for thr_youden so that thresholding at the
// published value reproduces sens_y / spec_y exactly.
static std::string g17(double v) {
  if (!std::isfinite(v)) return "NA";
  char b[48];
  std::snprintf(b, sizeof(b), "%.17g", v);
  return b;
}

// ===== Dense linear algebra: Cholesky (row-major, lower factor in place) =====

static bool chol_lower(std::vector<double>& A, int d) {
  for (int j = 0; j < d; j++) {
    double s = A[(size_t)j * d + j];
    for (int t = 0; t < j; t++) s -= A[(size_t)j * d + t] * A[(size_t)j * d + t];
    if (s <= 0.0 || !std::isfinite(s)) return false;
    double Ljj = std::sqrt(s);
    A[(size_t)j * d + j] = Ljj;
    for (int i = j + 1; i < d; i++) {
      double v = A[(size_t)i * d + j];
      for (int t = 0; t < j; t++) v -= A[(size_t)i * d + t] * A[(size_t)j * d + t];
      A[(size_t)i * d + j] = v / Ljj;
    }
  }
  return true;
}

// solve L x = b   (L lower from chol_lower; x overwritten in place)
static void solve_lower(const std::vector<double>& L, int d, std::vector<double>& x) {
  for (int i = 0; i < d; i++) {
    double v = x[i];
    for (int j = 0; j < i; j++) v -= L[(size_t)i * d + j] * x[j];
    x[i] = v / L[(size_t)i * d + i];
  }
}

// solve L' x = b
static void solve_upperT(const std::vector<double>& L, int d, std::vector<double>& x) {
  for (int i = d - 1; i >= 0; i--) {
    double v = x[i];
    for (int j = i + 1; j < d; j++) v -= L[(size_t)j * d + i] * x[j];
    x[i] = v / L[(size_t)i * d + i];
  }
}

// ===== Truncated normal and the Albert-Chib latent draw (probit link) =====

// X ~ N(0,1) conditioned on X > a.
static double rtnorm_lb0(RNG& rng, double a) {
  if (a < 0.45) {  // plain rejection from the normal (accept prob >= ~0.33)
    for (;;) { double x = rng.norm(); if (x > a) return x; }
  }
  // Robert (1995) exponential rejection, stable deep in the tail.
  double lam = 0.5 * (a + std::sqrt(a * a + 4.0));
  for (;;) {
    double x = a + rng.expdraw() / lam;
    double dd = x - lam;
    if (std::log(rng.unif()) <= -0.5 * dd * dd) return x;
  }
}

// Albert-Chib latent: Z ~ N(eta, sd^2) truncated to (0,Inf) if y=1, (-Inf,0) if y=0.
static double rprobit_latent(RNG& rng, double eta, int y, double sd) {
  double mu = (y == 1) ? eta : -eta;
  double zpos = mu + sd * rtnorm_lb0(rng, -mu / sd);
  return (y == 1) ? zpos : -zpos;
}

// ===== Polya-Gamma draws (logit link) =====

// PG(b, c) = sum_j g_j / (2 pi^2 ((j - 1/2)^2 + c^2 / (4 pi^2))), g_j ~ Gamma(b, 1),
// truncated after PG_TRUNC terms; the remainder is replaced by its approximate mean.
static const int PG_TRUNC = 200;

static double rpg_draw(RNG& rng, double b, double c, double tail_trigamma) {
  double cc = c * c / (4.0 * M_PI * M_PI);
  double sum = 0.0;
  for (int j = 1; j <= PG_TRUNC; j++) {
    double denom = (j - 0.5) * (j - 0.5) + cc;
    sum += rng.gamma(b) / denom;
  }
  sum += b * tail_trigamma;  // deterministic tail mean b * trigamma(trunc + 0.5)
  return sum / (2.0 * M_PI * M_PI);
}

// ===== DAGAR spatial prior =====

struct DagarNB {
  int L = 0;
  std::vector<std::vector<int>> nbr;  // earlier neighbours (0-based ids)
  std::vector<int> n_lt;
};

// Earlier neighbours of each area under the given ordering.
static DagarNB dagar_neighbors(const std::vector<std::vector<int>>& adj) {
  DagarNB nb;
  nb.L = static_cast<int>(adj.size());
  nb.nbr.resize(nb.L);
  nb.n_lt.resize(nb.L);
  for (int l = 0; l < nb.L; l++) {
    for (int j = 0; j < l; j++)
      if (adj[l][j] != 0) nb.nbr[l].push_back(j);
    nb.n_lt[l] = static_cast<int>(nb.nbr[l].size());
  }
  return nb;
}

// DAGAR coefficients for area l with n_l earlier neighbours:
// b_l = rho / (1 + (n_l - 1) rho^2),  tau_l = (1 + (n_l - 1) rho^2) / (1 - rho^2).
static void dagar_coef(double rho, const std::vector<int>& n_lt,
                       std::vector<double>& b, std::vector<double>& tau) {
  size_t L = n_lt.size();
  b.resize(L); tau.resize(L);
  for (size_t l = 0; l < L; l++) {
    double denom = 1.0 + (n_lt[l] - 1) * rho * rho;
    b[l] = rho / denom;
    tau[l] = denom / (1.0 - rho * rho);
  }
}

// Dense Q(rho) = (I - B)' D (I - B), L x L row-major.
static void dagar_precision_dense(double rho, const DagarNB& nb, std::vector<double>& Q) {
  int L = nb.L;
  std::vector<double> b, tau;
  dagar_coef(rho, nb.n_lt, b, tau);
  Q.assign((size_t)L * L, 0.0);
  std::vector<int> idx;
  std::vector<double> val;
  for (int l = 0; l < L; l++) {
    idx.clear(); val.clear();
    idx.push_back(l); val.push_back(1.0);
    for (int j : nb.nbr[l]) { idx.push_back(j); val.push_back(-b[l]); }
    for (size_t a = 0; a < idx.size(); a++)
      for (size_t c = 0; c < idx.size(); c++)
        Q[(size_t)idx[a] * L + idx[c]] += tau[l] * val[a] * val[c];
  }
}

// phi ~ N(0, Q(rho)^{-1}) via the Cholesky factor of the precision.
static std::vector<double> rdagar(RNG& rng, double rho, const DagarNB& nb) {
  int L = nb.L;
  std::vector<double> Q;
  dagar_precision_dense(rho, nb, Q);
  if (!chol_lower(Q, L)) die("rdagar: DAGAR precision not SPD");
  std::vector<double> z(L);
  for (int l = 0; l < L; l++) z[l] = rng.norm();
  solve_upperT(Q, L, z);  // Q = LL', solve L' x = z  =>  Cov(x) = Q^{-1}
  return z;
}

// log p(phitilde_k | rho) up to a constant: the target of the rho_k MH update.
static double rho_log_cond(double rho, const double* phit_k, const DagarNB& nb) {
  std::vector<double> b, tau;
  dagar_coef(rho, nb.n_lt, b, tau);
  double out = 0.0;
  for (int l = 0; l < nb.L; l++) {
    double s = 0.0;
    for (int j : nb.nbr[l]) s += phit_k[j];
    double v = phit_k[l] - b[l] * s;
    out += 0.5 * std::log(tau[l]) - 0.5 * tau[l] * v * v;
  }
  return out;
}

// ===== Regression trees: flat node arrays, node 0 = root (1-based on disk) =====

struct Tree {
  std::vector<int> var;      // -1 at a leaf, else 0-based col of the forest design
  std::vector<double> cut;   // NaN at a leaf
  std::vector<int> left, right;  // -1 at a leaf
  std::vector<double> mu;    // leaf value; NaN at an internal node
  std::vector<int> depth;    // root = 0
  int size() const { return static_cast<int>(var.size()); }
};

static Tree tree_stump() {
  Tree t;
  t.var = {-1}; t.cut = {NAN}; t.left = {-1}; t.right = {-1}; t.mu = {0.0}; t.depth = {0};
  return t;
}

// Leaf reached by each row; X is col-major n x pf.
static void tree_assign(const Tree& t, const std::vector<double>& X, int n, std::vector<int>& node_of) {
  node_of.resize(n);
  for (int i = 0; i < n; i++) {
    int nd = 0;
    while (t.var[nd] >= 0)
      nd = (X[(size_t)t.var[nd] * n + i] < t.cut[nd]) ? t.left[nd] : t.right[nd];
    node_of[i] = nd;
  }
}

// Prunable nodes: internal nodes whose two children are both leaves.
static int tree_prunable_count(const Tree& t) {
  int cnt = 0;
  for (int b = 0; b < t.size(); b++)
    if (t.var[b] >= 0 && t.var[t.left[b]] < 0 && t.var[t.right[b]] < 0) cnt++;
  return cnt;
}

static void tree_prunable_ids(const Tree& t, std::vector<int>& out) {
  out.clear();
  for (int b = 0; b < t.size(); b++)
    if (t.var[b] >= 0 && t.var[t.left[b]] < 0 && t.var[t.right[b]] < 0) out.push_back(b);
}

// For every node, the set of variable groups split on by its strict ancestors (bitmask).
static void tree_path_groups(const Tree& t, const std::vector<int>& var_group,
                             std::vector<uint32_t>& pg) {
  pg.assign(t.size(), 0u);
  std::vector<int> stack;
  stack.push_back(0);
  while (!stack.empty()) {
    int b = stack.back(); stack.pop_back();
    if (t.var[b] >= 0) {
      uint32_t g = pg[b] | (1u << (var_group[t.var[b]] - 1));
      pg[t.left[b]] = g; pg[t.right[b]] = g;
      stack.push_back(t.left[b]); stack.push_back(t.right[b]);
    }
  }
}

static inline int popcount32(uint32_t x) {
  int c = 0;
  while (x) { c += (x & 1u); x >>= 1; }
  return c;
}

// Prior split probability gamma (1 + d)^-beta, with beta = beta_mix if the splits
// above the node already use >= 2 variable groups and beta_in otherwise.
static inline double psplit(int depth, int n_groups, double gamma_, double beta_in, double beta_mix) {
  double beta = (n_groups >= 2) ? beta_mix : beta_in;
  return gamma_ * std::pow(1.0 + depth, -beta);
}

// Log marginal likelihood of a leaf with mu ~ N(0, tau2), from Omega = sum omega_i
// and S = sum omega_i r_i (terms that cancel in MH ratios dropped).
static inline double leaf_score(double Omega, double S, double tau2) {
  double denom = 1.0 + tau2 * Omega;
  return -0.5 * std::log(denom) + 0.5 * tau2 * S * S / denom;
}

struct Suff { double Omega = 0.0, S = 0.0; };

static Suff suff_rows(const std::vector<int>& rows, const std::vector<double>& omega,
                      const std::vector<double>& r) {
  Suff s;
  for (int i : rows) { s.Omega += omega[i]; s.S += omega[i] * r[i]; }
  return s;
}

// Split leaf b on (v, cutval), appending two leaf children.
static void grow_apply(Tree& t, int b, int v, double cutval) {
  int L = t.size(), R = t.size() + 1;
  int d = t.depth[b];
  t.var[b] = v; t.cut[b] = cutval; t.left[b] = L; t.right[b] = R; t.mu[b] = NAN;
  for (int c = 0; c < 2; c++) {
    t.var.push_back(-1); t.cut.push_back(NAN);
    t.left.push_back(-1); t.right.push_back(-1);
    t.mu.push_back(0.0); t.depth.push_back(d + 1);
  }
}

// Collapse prunable node b back to a leaf, compacting node ids.
static Tree prune_apply(const Tree& t, int b) {
  Tree s = t;
  int Lc = t.left[b], Rc = t.right[b];
  s.var[b] = -1; s.cut[b] = NAN; s.left[b] = -1; s.right[b] = -1; s.mu[b] = 0.0;
  int nn = t.size();
  std::vector<int> remap(nn, -1);
  std::vector<int> keep;
  keep.reserve(nn - 2);
  for (int i = 0; i < nn; i++)
    if (i != Lc && i != Rc) { remap[i] = static_cast<int>(keep.size()); keep.push_back(i); }
  Tree out;
  out.var.reserve(keep.size()); out.cut.reserve(keep.size());
  out.left.reserve(keep.size()); out.right.reserve(keep.size());
  out.mu.reserve(keep.size()); out.depth.reserve(keep.size());
  for (int i : keep) {
    out.var.push_back(s.var[i]);
    out.cut.push_back(s.cut[i]);
    out.left.push_back(s.left[i] >= 0 ? remap[s.left[i]] : -1);
    out.right.push_back(s.right[i] >= 0 ? remap[s.right[i]] : -1);
    out.mu.push_back(s.mu[i]);
    out.depth.push_back(s.depth[i]);
  }
  return out;
}

// Eligible split columns: >= 2 distinct values among the given rows.
static void eligible_cols(const std::vector<double>& X, int n, int pf,
                          const std::vector<int>& rows, std::vector<int>& elig) {
  elig.clear();
  if (rows.empty()) return;
  for (int v = 0; v < pf; v++) {
    double first = X[(size_t)v * n + rows[0]];
    for (size_t j = 1; j < rows.size(); j++) {
      if (X[(size_t)v * n + rows[j]] != first) { elig.push_back(v); break; }
    }
  }
}

// Sorted unique values of column v over rows.
static void sorted_unique(const std::vector<double>& X, int n, int v,
                          const std::vector<int>& rows, std::vector<double>& uv) {
  uv.clear();
  uv.reserve(rows.size());
  for (int i : rows) uv.push_back(X[(size_t)v * n + i]);
  std::sort(uv.begin(), uv.end());
  uv.erase(std::unique(uv.begin(), uv.end()), uv.end());
}

// Gaussian leaf draw for the current structure; also outputs the final row->node map.
static void draw_leaves(Tree& t, const std::vector<double>& X, int n,
                        const std::vector<double>& r, const std::vector<double>& omega,
                        double tau2, RNG& rng, std::vector<int>& node_of) {
  tree_assign(t, X, n, node_of);
  int nn = t.size();
  std::vector<double> Oacc(nn, 0.0), Sacc(nn, 0.0);
  for (int i = 0; i < n; i++) {
    int nd = node_of[i];
    Oacc[nd] += omega[i];
    Sacc[nd] += omega[i] * r[i];
  }
  for (int j = 0; j < nn; j++) {
    if (t.var[j] >= 0) continue;
    double V = 1.0 / (Oacc[j] + 1.0 / tau2);
    t.mu[j] = V * Sacc[j] + std::sqrt(V) * rng.norm();
  }
}

// One Metropolis-Hastings structure move (grow .4, prune .4, change .2; a stump
// always grows) on partial residuals r with weights omega, then a leaf draw.
static void tree_update(Tree& tree, const std::vector<double>& X, int n, int pf,
                        const std::vector<int>& var_group,
                        const std::vector<double>& r, const std::vector<double>& omega,
                        double tau2, double gamma_, double beta_in, double beta_mix,
                        int min_node, RNG& rng, std::vector<int>& node_of_out) {
  std::vector<int> node_of;
  tree_assign(tree, X, n, node_of);

  std::vector<int> leaves;
  for (int b = 0; b < tree.size(); b++)
    if (tree.var[b] < 0) leaves.push_back(b);
  std::vector<uint32_t> pg;
  tree_path_groups(tree, var_group, pg);

  bool is_stump = (leaves.size() == 1);
  int move;  // 0 grow, 1 prune, 2 change
  if (is_stump) move = 0;
  else {
    double u = rng.unif();
    move = (u < 0.4) ? 0 : (u < 0.8 ? 1 : 2);
  }

  const double p_grow = 0.4, p_prune = 0.4;

  if (move == 0) {  // grow
    int b = leaves[rng.unif_int(static_cast<int>(leaves.size()))];
    std::vector<int> rows_b;
    for (int i = 0; i < n; i++) if (node_of[i] == b) rows_b.push_back(i);
    std::vector<int> elig;
    eligible_cols(X, n, pf, rows_b, elig);
    if (!elig.empty()) {
      int v = elig[rng.unif_int(static_cast<int>(elig.size()))];
      std::vector<double> uv;
      sorted_unique(X, n, v, rows_b, uv);
      int nu = static_cast<int>(uv.size());
      double cutval = uv[1 + rng.unif_int(nu - 1)];  // one of uv[1..nu-1] (drop first)
      std::vector<int> rowsL, rowsR;
      for (int i : rows_b) {
        if (X[(size_t)v * n + i] < cutval) rowsL.push_back(i);
        else rowsR.push_back(i);
      }
      if (static_cast<int>(rowsL.size()) >= min_node &&
          static_cast<int>(rowsR.size()) >= min_node) {
        int d = tree.depth[b];
        int ng_b = popcount32(pg[b]);
        int ng_child = popcount32(pg[b] | (1u << (var_group[v] - 1)));
        double psB = psplit(d, ng_b, gamma_, beta_in, beta_mix);
        double psC = psplit(d + 1, ng_child, gamma_, beta_in, beta_mix);
        double prior_ratio = (psB * (1.0 - psC) * (1.0 - psC)) / (1.0 - psB);

        Suff sB = suff_rows(rows_b, omega, r);
        Suff sL = suff_rows(rowsL, omega, r);
        Suff sR = suff_rows(rowsR, omega, r);
        double loglik_ratio = leaf_score(sL.Omega, sL.S, tau2) +
                              leaf_score(sR.Omega, sR.S, tau2) -
                              leaf_score(sB.Omega, sB.S, tau2);

        int nleaf = static_cast<int>(leaves.size());
        Tree grown = tree;
        grow_apply(grown, b, v, cutval);
        int w_star = tree_prunable_count(grown);
        double p_fwd_grow = is_stump ? 1.0 : p_grow;
        double p_rev_prune = p_prune;
        double trans_ratio = (p_rev_prune / p_fwd_grow) * (static_cast<double>(nleaf) / w_star);

        double logA = std::log(trans_ratio) + std::log(prior_ratio) + loglik_ratio;
        if (std::log(rng.unif()) < logA) tree = std::move(grown);
      }
    }

  } else if (move == 1) {  // prune
    std::vector<int> prn;
    tree_prunable_ids(tree, prn);
    if (!prn.empty()) {
      int b = prn[rng.unif_int(static_cast<int>(prn.size()))];
      int Lc = tree.left[b], Rc = tree.right[b];
      std::vector<int> rowsL, rowsR, rows_b;
      for (int i = 0; i < n; i++) {
        if (node_of[i] == Lc) rowsL.push_back(i);
        else if (node_of[i] == Rc) rowsR.push_back(i);
      }
      rows_b = rowsL;
      rows_b.insert(rows_b.end(), rowsR.begin(), rowsR.end());
      int d = tree.depth[b];
      int v = tree.var[b];
      int ng_b = popcount32(pg[b]);
      int ng_child = popcount32(pg[b] | (1u << (var_group[v] - 1)));
      double psB = psplit(d, ng_b, gamma_, beta_in, beta_mix);
      double psC = psplit(d + 1, ng_child, gamma_, beta_in, beta_mix);
      double prior_ratio = (1.0 - psB) / (psB * (1.0 - psC) * (1.0 - psC));

      Suff sB = suff_rows(rows_b, omega, r);
      Suff sL = suff_rows(rowsL, omega, r);
      Suff sR = suff_rows(rowsR, omega, r);
      double loglik_ratio = leaf_score(sB.Omega, sB.S, tau2) -
                            leaf_score(sL.Omega, sL.S, tau2) -
                            leaf_score(sR.Omega, sR.S, tau2);

      int w = static_cast<int>(prn.size());
      Tree pruned = prune_apply(tree, b);
      int nleaf_star = 0;
      for (int q2 = 0; q2 < pruned.size(); q2++) if (pruned.var[q2] < 0) nleaf_star++;
      double p_fwd_prune = p_prune;
      double p_rev_grow = (nleaf_star == 1) ? 1.0 : p_grow;
      double trans_ratio = (p_rev_grow / p_fwd_prune) * (static_cast<double>(w) / nleaf_star);

      double logA = std::log(trans_ratio) + std::log(prior_ratio) + loglik_ratio;
      if (std::log(rng.unif()) < logA) tree = std::move(pruned);
    }

  } else {  // change
    std::vector<int> prn;
    tree_prunable_ids(tree, prn);
    if (!prn.empty()) {
      int b = prn[rng.unif_int(static_cast<int>(prn.size()))];
      int Lc = tree.left[b], Rc = tree.right[b];
      std::vector<int> rows_b, rowsL_old, rowsR_old;
      for (int i = 0; i < n; i++) {
        if (node_of[i] == Lc) { rows_b.push_back(i); rowsL_old.push_back(i); }
        else if (node_of[i] == Rc) { rows_b.push_back(i); rowsR_old.push_back(i); }
      }
      std::vector<int> elig;
      eligible_cols(X, n, pf, rows_b, elig);
      if (!elig.empty()) {
        int v = elig[rng.unif_int(static_cast<int>(elig.size()))];
        std::vector<double> uv;
        sorted_unique(X, n, v, rows_b, uv);
        int nu = static_cast<int>(uv.size());
        double cutval = uv[1 + rng.unif_int(nu - 1)];
        std::vector<int> rowsL2, rowsR2;
        for (int i : rows_b) {
          if (X[(size_t)v * n + i] < cutval) rowsL2.push_back(i);
          else rowsR2.push_back(i);
        }
        if (static_cast<int>(rowsL2.size()) >= min_node &&
            static_cast<int>(rowsR2.size()) >= min_node) {
          int ng_old = popcount32(pg[b] | (1u << (var_group[tree.var[b]] - 1)));
          int ng_new = popcount32(pg[b] | (1u << (var_group[v] - 1)));
          int dchild = tree.depth[Lc];
          double psC_old = psplit(dchild, ng_old, gamma_, beta_in, beta_mix);
          double psC_new = psplit(dchild, ng_new, gamma_, beta_in, beta_mix);
          double prior_ratio = ((1.0 - psC_new) * (1.0 - psC_new)) /
                               ((1.0 - psC_old) * (1.0 - psC_old));

          Suff sLo = suff_rows(rowsL_old, omega, r);
          Suff sRo = suff_rows(rowsR_old, omega, r);
          Suff sLn = suff_rows(rowsL2, omega, r);
          Suff sRn = suff_rows(rowsR2, omega, r);
          double loglik_ratio = leaf_score(sLn.Omega, sLn.S, tau2) +
                                leaf_score(sRn.Omega, sRn.S, tau2) -
                                leaf_score(sLo.Omega, sLo.S, tau2) -
                                leaf_score(sRo.Omega, sRo.S, tau2);

          double logA = std::log(prior_ratio) + loglik_ratio;
          if (std::log(rng.unif()) < logA) {
            tree.var[b] = v;
            tree.cut[b] = cutval;
          }
        }
      }
    }
  }

  // Gaussian leaf draw for the (possibly updated) structure.
  draw_leaves(tree, X, n, r, omega, tau2, rng, node_of_out);
}

// ===== Forests: one sum-of-trees ensemble on a subset of the columns =====

struct Forest {
  std::string name;
  std::vector<int> cols;       // 1-based columns of Xall
  std::vector<int> var_group;  // per forest column, 1-based group ids
  int ntree = 0, n = 0, pf = 0;
  double tau2 = 1.0, gamma_ = 0.95, beta_in = 2.0, beta_mix = 4.0;
  std::vector<double> X;       // col-major n x pf (subset of Xall)
  std::vector<Tree> trees;
  std::vector<std::vector<double>> tree_fit;  // ntree x n
  std::vector<double> fit;                    // n
};

static void forest_init(Forest& f, const std::vector<double>& Xall, int n) {
  f.n = n;
  f.pf = static_cast<int>(f.cols.size());
  f.X.resize((size_t)n * f.pf);
  for (int j = 0; j < f.pf; j++) {
    int src = f.cols[j] - 1;  // 1-based -> 0-based column of Xall
    std::copy(Xall.begin() + (size_t)src * n, Xall.begin() + (size_t)(src + 1) * n,
              f.X.begin() + (size_t)j * n);
  }
  f.trees.assign(f.ntree, tree_stump());
  f.tree_fit.assign(f.ntree, std::vector<double>(n, 0.0));
  f.fit.assign(n, 0.0);
}

// One backfitting pass: each tree is updated against target minus the fit of all
// other trees.
static void forest_update(Forest& f, const std::vector<double>& target,
                          const std::vector<double>& omega, int min_node, RNG& rng) {
  int n = f.n;
  std::vector<double> r(n);
  std::vector<int> node_of;
  for (int t = 0; t < f.ntree; t++) {
    for (int i = 0; i < n; i++) r[i] = target[i] - (f.fit[i] - f.tree_fit[t][i]);
    tree_update(f.trees[t], f.X, n, f.pf, f.var_group, r, omega, f.tau2,
                f.gamma_, f.beta_in, f.beta_mix, min_node, rng, node_of);
    for (int i = 0; i < n; i++) {
      double nf = f.trees[t].mu[node_of[i]];
      f.fit[i] += nf - f.tree_fit[t][i];
      f.tree_fit[t][i] = nf;
    }
  }
}

// Evaluate one tree at a single row of [X C]; cols maps the tree's own column
// subset into that row (1-based).
static double tree_eval_point(const Tree& t, const double* xall, const std::vector<int>& cols) {
  int nd = 0;
  while (t.var[nd] >= 0) {
    double x = xall[cols[t.var[nd]] - 1];
    nd = (x < t.cut[nd]) ? t.left[nd] : t.right[nd];
  }
  return t.mu[nd];
}

// ===== Data-generating mechanisms (--dgm) =====
//   graded        G = 8 classes, each with its own functional form (class_f); true
//                 class sds span 6.7x; eta_k shares F with sign s_k = -1/+1.
//   flat          as graded with equal true class sds (sgbart prior stays graded).
//   prior         truth drawn from sgbarteq's own BART prior, one draw per outcome.
//   spatialheavy  graded mean; larger Lambda (~35% of signal variance spatial).
//   highdim       G = 12 classes (p = 72), equal true class sds.
//   sparse        6 x 8 lattice (L = 48), shared-factor Lambda, equal class sds.
// The design constants below are globals written only by set_dgm(), which every
// subcommand calls first (fit from --dgm, the others from the fit header).

enum DgmId {
  D_GRADED = 0, D_FLAT = 1, D_PRIOR = 2, D_SPATIALHEAVY = 3, D_HIGHDIM = 4, D_SPARSE = 5
};
static const int N_DGMS = 6;
static const int MAX_GROUPS = 16;   // upper bound on G over all DGMs (highdim = 12)

static DgmId DGM_ID = D_GRADED;
static std::string DGM_NAME = "graded";

static int P_EXPO = 48, Q_CONF = 2, NCOL_ALL = 50, G_GROUPS = 8, GROUP_SIZE = 6;
static int GROUP_OFF0[MAX_GROUPS] = {0, 6, 12, 18, 24, 30, 36, 42};  // 0-based first col per group
static int GROUP_SZ[MAX_GROUPS] = {6, 6, 6, 6, 6, 6, 6, 6};

// GAMP: class sds used by the sgbart PRIOR; GAMP_DGM: TRUE class sds in the DGM.
// They coincide under graded and differ under flat, highdim and sparse. Each class
// form has unit variance, so GAMP_DGM[g] is the sd of class g's term in eta.
static double GAMP[MAX_GROUPS]     = {1.873700, 1.498960, 1.124220, 0.843165,
                                      0.655795, 0.468425, 0.374740, 0.281055};
static double GAMP_DGM[MAX_GROUPS] = {1.873700, 1.498960, 1.124220, 0.843165,
                                      0.655795, 0.468425, 0.374740, 0.281055};
static double BASE_AMP = 0.41;
// sd of the unit-amplitude class function (exactly 1, see class_f) and of the
// confounder function 0.8 c1 - 0.5 (c2^2 - 1) (exact value sqrt(1.14) = 1.0677);
// both are used only to set the ensemble prior scales.
static double CLASS_UNIT_SD = 1.0;
static double BASE_UNIT_SD  = 1.0680;

// True coregionalization matrix Lambda (A_true), lower triangular. Default:
// Lambda_kk = A_DIAG_TRUE, Lambda_kj = A_OFF_TRUE (j < k). Shared-factor shape
// (sparse): Lambda_k0 = A_SHARE_TRUE for all k, Lambda_kk = A_OWN_TRUE (k >= 1),
// Lambda_kj = A_CROSS_TRUE (0 < j < k), giving strongly and nearly uniformly
// correlated true spatial rows with var(phi_k) nearly constant in k.
static double A_DIAG_TRUE = 0.8, A_OFF_TRUE = 0.35;
static bool   A_SHARED_FACTOR = false;
static double A_SHARE_TRUE = 0.0, A_OWN_TRUE = 0.0, A_CROSS_TRUE = 0.0;

// true: eta_k = alpha_k + s_k F(x) + phi (every DGM except prior).
static bool DGM_SIGN_FLIP = true;
// true: the mean is a draw from the BART prior (prior DGM) instead of class_f.
static bool DGM_PRIOR_TRUTH = false;

// Areal graph: false = the 10-county Panhandle graph; true = the 6 x 8 rook
// lattice (L = 48) used by sparse.
static bool DGM_LATTICE = false;

// ===== Eight class forms: class g uses form (g mod 8) of its z1..z5; z6 is inert =====
//   0  1.5 z1z2 + 1.2 z3z4 + 0.9 z5z1             (two-way products)
//   1  sum of c_j tanh(a_j z_j)                     (smooth monotone)
//   2  sum of c_j (z_j^2 - 1)                       (curvature)
//   3  sines and cosines of z1..z5                  (oscillatory)
//   4  steps in z1..z3, linear in z4, z5            (thresholds)
//   5  1.3 z1z2z3 + 0.9 z4z5                        (three-way + two-way)
//   6  1.5 z1/(1+z2^2) + 0.7|z3| + 0.8 z4/(1+z5^2)  (saturating + fold)
//   7  kinks at 0 in z1..z3, linear in z4, z5       (piecewise linear)
// Under Z ~ N(0, I) each form is centred by its exact mean (CLASS_FORM_MEAN) and
// scaled by its exact sd (CLASS_FORM_SD; closed form except the tanh moments,
// obtained by numerical quadrature), so class_f has mean 0 and sd GAMP_DGM[g].

// Population means of the raw forms.
static const double CLASS_FORM_MEAN[8] = {
    0.0,                 // form 0: products of independent zero-mean factors
    0.0,                 // form 1: tanh is odd
    0.0,                 // form 2: E[Z^2-1] = 0
    0.551773327463,      // form 3: 0.8 e^{-1.125} + 0.6 e^{-0.72}
    0.542561261618,      // form 4: 0.3 * Phi(-0.5) + 0.9 * 0.5
    0.0,                 // form 5: E[Z1 Z2 Z3] = E[Z4 Z5] = 0
    0.558519192562,      // form 6: 0.7 * sqrt(2/pi)
    1.117038385124       // form 7: (1.2 + 0.9 + 0.7) / sqrt(2 pi)
};
// Population sds of the raw forms (closed form except the tanh moments of form 1).
static const double CLASS_FORM_SD[8] = {
    2.1213203436,        // sqrt(4.50)
    1.5636428465,        // sqrt(2.444978951431), tanh moments by quadrature
    2.0346989949,        // sqrt(4.14)
    1.1962564490,        // sqrt(1.431029491709)
    1.2201616857,        // sqrt(1.488794539176)
    1.5811388301,        // sqrt(2.50)
    1.2739922730,        // sqrt(1.623056311540)
    1.1592736760         // sqrt(1.343915455928)
};
// E[1/(1+Z^2)] = sqrt(pi/2) e^{1/2} erfc(1/sqrt 2); used in form 6's 1-D marginals.
static const double INV1PZ2_MEAN = 0.655679542419;

// Raw (uncentred, unnormalised) value of form f at one class's z1..z5.
static inline double class_form_raw(int f, double z1, double z2, double z3,
                                    double z4, double z5) {
  switch (f) {
    case 0: return 1.5 * z1 * z2 + 1.2 * z3 * z4 + 0.9 * z5 * z1;
    case 1: return 1.4 * std::tanh(1.5 * z1) + 1.0 * std::tanh(1.2 * z2) +
                   0.9 * std::tanh(1.3 * z3) + 0.8 * std::tanh(1.1 * z4) +
                   0.7 * std::tanh(1.4 * z5);
    case 2: return 0.9 * (z1 * z1 - 1.0) + 0.7 * (z2 * z2 - 1.0) +
                   0.6 * (z3 * z3 - 1.0) + 0.5 * (z4 * z4 - 1.0) +
                   0.4 * (z5 * z5 - 1.0);
    case 3: return 1.2 * std::sin(2.0 * z1) + 0.8 * std::cos(1.5 * z2) +
                   0.7 * std::sin(1.5 * z3) + 0.6 * std::cos(1.2 * z4) +
                   0.5 * std::sin(z5);
    case 4: return 1.4 * (z1 > 0.5 ? 1.0 : 0.0) - 1.1 * (z2 < -0.5 ? 1.0 : 0.0) +
                   0.9 * (z3 > 0.0 ? 1.0 : 0.0) + 0.6 * z4 + 0.5 * z5;
    case 5: return 1.3 * z1 * z2 * z3 + 0.9 * z4 * z5;
    case 6: return 1.5 * z1 / (1.0 + z2 * z2) + 0.7 * std::fabs(z3) +
                   0.8 * z4 / (1.0 + z5 * z5);
    default: return 1.2 * std::max(z1, 0.0) - 0.9 * std::min(z2, 0.0) +
                    0.7 * std::max(z3, 0.0) + 0.5 * z4 + 0.4 * z5;
  }
}

// Class term f_g = GAMP_DGM[g] * (standardised form g mod 8): mean 0, sd GAMP_DGM[g].
static inline double class_f(int g, double z1, double z2, double z3, double z4, double z5) {
  const int f = g % 8;
  return GAMP_DGM[g] * (class_form_raw(f, z1, z2, z3, z4, z5) - CLASS_FORM_MEAN[f]) /
         CLASS_FORM_SD[f];
}
// Confounder term (population mean 0).
static inline double base_f(double c1, double c2) {
  return BASE_AMP * (0.8 * c1 - 0.5 * (c2 * c2 - 1.0));
}

// Default areal graph: 10 Panhandle counties in DAGAR order, and their adjacency.
static const char* COUNTY_NAMES[10] = {
    "Escambia", "SantaRosa", "Okaloosa", "Walton", "Holmes",
    "Washington", "Bay", "Jackson", "Calhoun", "Gulf"};

static std::vector<std::vector<int>> panhandle_adjacency() {
  const int E[15][2] = {{1, 2}, {2, 3}, {3, 4}, {4, 5}, {4, 6}, {4, 7}, {5, 6}, {5, 8},
                        {6, 7}, {6, 8}, {6, 9}, {7, 9}, {7, 10}, {8, 9}, {9, 10}};
  std::vector<std::vector<int>> A(10, std::vector<int>(10, 0));
  for (auto& e : E) { A[e[0] - 1][e[1] - 1] = 1; A[e[1] - 1][e[0] - 1] = 1; }
  return A;
}

// Rook lattice of nr x nc areas (sparse DGM). Areas are numbered row-major, which
// is also the DAGAR order: every area after the first has a left or upper neighbour.
static const int LATTICE_ROWS = 6, LATTICE_COLS = 8;   // L = 48

static std::vector<std::vector<int>> lattice_adjacency(int nr, int nc) {
  const int L = nr * nc;
  std::vector<std::vector<int>> A((size_t)L, std::vector<int>((size_t)L, 0));
  for (int r = 0; r < nr; r++)
    for (int c = 0; c < nc; c++) {
      const int l = r * nc + c;
      if (c + 1 < nc) { const int m = r * nc + (c + 1);       A[l][m] = 1; A[m][l] = 1; }
      if (r + 1 < nr) { const int m = (r + 1) * nc + c;       A[l][m] = 1; A[m][l] = 1; }
    }
  return A;
}

// Area labels for the lattice, in DAGAR (row-major) order: r1c1, r1c2, ...
static std::vector<std::string> lattice_names(int nr, int nc) {
  std::vector<std::string> out;
  char buf[24];
  for (int r = 0; r < nr; r++)
    for (int c = 0; c < nc; c++) {
      std::snprintf(buf, sizeof(buf), "r%dc%d", r + 1, c + 1);
      out.push_back(buf);
    }
  return out;
}

// prior DGM: for each outcome k the mean f_k is an actual draw of trees from
// sgbarteq's ensemble prior (same ensembles, tree counts and leaf variances),
// rescaled over a reference design to population mean 0 and sd TOTAL_PRIOR_SD
// so that prevalences stay comparable with the other DGMs.
struct PriorTruth {
  int K = 0;
  std::vector<std::vector<int>> cols;                // [ensemble] 1-based cols of [X C]
  std::vector<std::vector<std::vector<Tree>>> ens;   // [k][ensemble][tree]
  std::vector<double> scale, offset;                 // [k]
};

// Defined after ensemble_specs, which it needs.
static void draw_prior_truth(RNG& rng, int K, PriorTruth& out);

// f_k(x) at one row of [X C] (NCOL_ALL values).
static double prior_truth_eval(const PriorTruth& pt, int k, const double* xrow) {
  double v = 0.0;
  for (size_t e = 0; e < pt.cols.size(); e++)
    for (const auto& t : pt.ens[k][e]) v += tree_eval_point(t, xrow, pt.cols[e]);
  return pt.scale[k] * (v - pt.offset[k]);
}

// One simulated data set: the truth, a training set and a test set.
struct SimData {
  int n = 0, ntest = 0, K = 0, L = 10;
  PriorTruth truth;                              // used only when DGM_PRIOR_TRUTH
  DagarNB nb;
  std::vector<std::string> county;
  std::vector<std::string> category;             // K imbalance labels
  std::vector<double> alpha_true, rho_true;      // K
  std::vector<double> A_true;                    // K x K row-major
  std::vector<double> phitilde_true, phi_true;   // K x L row-major
  // train (col-major)
  std::vector<double> X, C, eta, pi;             // n x p, n x q, n x K, n x K
  std::vector<int> area;                         // 1-based
  std::vector<uint8_t> Y;                        // n x K
  // test (col-major)
  std::vector<double> Xt, Ct, etat, pit;
  std::vector<int> areat;
  std::vector<uint8_t> Yt;
};

// Outcome sign s_k: -1 for odd k, +1 for even k (1-based).
static inline double sign_k(int k1) { return (k1 % 2 == 1) ? -1.0 : 1.0; }

// Intercepts alpha_k and imbalance labels; every outcome is rare (designed
// prevalences about 21% moderate, 13% high, 7% extreme). spatialheavy and sparse
// add spatial variance, which raises prevalences, so their intercepts were
// calibrated numerically (per category, resp. per component) to reproduce the
// graded prevalences.
static void imbalance_design(int K, std::vector<double>& a, std::vector<std::string>& lab) {
  a.resize(K); lab.resize(K);
  const bool sh = (DGM_ID == D_SPATIALHEAVY);
  const bool sp = (DGM_ID == D_SPARSE);
  if (K == 2) {
    a[0] = sh ? -5.019740 : (sp ? -5.553945 : -4.6);   // extreme
    a[1] = sh ? -2.869320 : (sp ? -3.224116 : -2.6);   // moderate
    lab[0] = "extreme"; lab[1] = "moderate";
    return;
  }
  static const double a10[10] = {-2.6, -2.6, -2.6, -3.6, -3.6, -3.6, -4.8, -4.8, -4.8, -4.8};
  static const double a10_sh[10] = {-2.899795, -2.899795, -2.899795,
                                    -4.474596, -4.474596, -4.474596,
                                    -6.319881, -6.319881, -6.319881, -6.319881};
  static const double a10_sp[10] = {-3.090177, -3.146434, -3.149502,
                                    -4.307110, -4.334826, -4.309634,
                                    -5.711669, -5.641176, -5.721038, -5.661590};
  static const char* l10[10] = {"moderate", "moderate", "moderate", "high", "high", "high",
                                "extreme", "extreme", "extreme", "extreme"};
  const double* av = sh ? a10_sh : (sp ? a10_sp : a10);
  for (int k = 0; k < K; k++) { a[k] = av[k % 10]; lab[k] = l10[k % 10]; }
}

// Generate one set of m subjects: X, C ~ N(0, 1), areas uniform on 1..L, eta,
// pi = Phi(eta) (probit truth for every fitted link) and Y ~ Bernoulli(pi). With
// ensure_both_classes the Bernoulli layer is redrawn (at most 1000 tries) until
// every outcome has both classes; this is used for training sets only.
static void dgm_make_set(RNG& rng, int m, int K, const std::vector<double>& alpha_true,
                         const std::vector<double>& phi /*K x L row-major*/, int L,
                         bool ensure_both_classes, const PriorTruth* ptruth,
                         std::vector<double>& X, std::vector<double>& C,
                         std::vector<int>& area, std::vector<double>& eta,
                         std::vector<double>& pi, std::vector<uint8_t>& Y) {
  const int p = P_EXPO, q = Q_CONF;
  X.resize((size_t)m * p);
  for (size_t t = 0; t < X.size(); t++) X[t] = rng.norm();  // column-major fill
  C.resize((size_t)m * q);
  for (size_t t = 0; t < C.size(); t++) C[t] = rng.norm();
  area.resize(m);
  for (int i = 0; i < m; i++) area[i] = 1 + rng.unif_int(L);

  eta.assign((size_t)m * K, 0.0);
  auto xc = [&](int col0, int i) { return X[(size_t)col0 * m + i]; };

  // prior DGM: each outcome has its own truth f_k (no shared F, no sign flip).
  if (DGM_PRIOR_TRUTH) {
    if (!ptruth) die("DGM prior: truth forest missing");
    std::vector<double> row(NCOL_ALL);
    for (int i = 0; i < m; i++) {
      for (int j = 0; j < p; j++) row[j] = X[(size_t)j * m + i];
      for (int j = 0; j < q; j++) row[p + j] = C[(size_t)j * m + i];
      for (int k = 0; k < K; k++)
        eta[(size_t)k * m + i] = alpha_true[k] + prior_truth_eval(*ptruth, k, row.data()) +
                                 phi[(size_t)k * L + (area[i] - 1)];
    }
    pi.resize((size_t)m * K);
    for (size_t t = 0; t < pi.size(); t++) pi[t] = inv_link(eta[t], /*logit=*/false);
    Y.resize((size_t)m * K);
    const int max_tries_p = ensure_both_classes ? 1000 : 1;
    for (int tries = 0; ; tries++) {
      for (size_t t = 0; t < Y.size(); t++) Y[t] = (rng.unif() < pi[t]) ? 1 : 0;
      if (!ensure_both_classes) break;
      bool ok = true;
      for (int k = 0; k < K && ok; k++) {
        int n1 = 0;
        for (int i = 0; i < m; i++) n1 += Y[(size_t)k * m + i];
        if (n1 == 0 || n1 == m) ok = false;
      }
      if (ok) break;
      if (tries + 1 >= max_tries_p)
        die("DGM: could not realise both classes for every outcome after 1000 tries");
    }
    return;
  }

  for (int k = 0; k < K; k++) {
    for (int i = 0; i < m; i++) eta[(size_t)k * m + i] = alpha_true[k];
    int k1 = k + 1;
    double s_k = DGM_SIGN_FLIP ? sign_k(k1) : 1.0;
    // Class terms s_k * f_g(z1..z5); every term has population mean 0, so nothing
    // is centred empirically and train and test share the same target.
    for (int g = 0; g < G_GROUPS; g++) {
      int off = GROUP_OFF0[g];
      for (int i = 0; i < m; i++) {
        double z1 = xc(off + 0, i), z2 = xc(off + 1, i), z3 = xc(off + 2, i),
               z4 = xc(off + 3, i), z5 = xc(off + 4, i);
        eta[(size_t)k * m + i] += s_k * class_f(g, z1, z2, z3, z4, z5);
      }
    }
    // confounders
    for (int i = 0; i < m; i++) {
      double c1 = C[i], c2 = C[(size_t)m + i];
      eta[(size_t)k * m + i] += s_k * base_f(c1, c2);
    }
    // spatial
    for (int i = 0; i < m; i++)
      eta[(size_t)k * m + i] += phi[(size_t)k * L + (area[i] - 1)];
  }

  pi.resize((size_t)m * K);
  for (size_t t = 0; t < pi.size(); t++) pi[t] = inv_link(eta[t], /*logit=*/false);
  Y.resize((size_t)m * K);
  const int max_tries = ensure_both_classes ? 1000 : 1;
  for (int tries = 0; ; tries++) {
    for (size_t t = 0; t < Y.size(); t++) Y[t] = (rng.unif() < pi[t]) ? 1 : 0;
    if (!ensure_both_classes) break;
    bool ok = true;
    for (int k = 0; k < K && ok; k++) {
      int n1 = 0;
      for (int i = 0; i < m; i++) n1 += Y[(size_t)k * m + i];
      if (n1 == 0 || n1 == m) ok = false;
    }
    if (ok) break;
    if (tries + 1 >= max_tries)
      die("DGM: could not realise both classes for every outcome after 1000 tries");
  }
}

static SimData simulate_study(RNG& rng, int n, int ntest, int K) {
  SimData S;
  S.n = n; S.ntest = ntest; S.K = K;
  // Areal graph: the 10-county Panhandle graph, or the 6 x 8 rook lattice (sparse).
  std::vector<std::vector<int>> adj;
  if (DGM_LATTICE) {
    adj = lattice_adjacency(LATTICE_ROWS, LATTICE_COLS);
    S.county = lattice_names(LATTICE_ROWS, LATTICE_COLS);
  } else {
    adj = panhandle_adjacency();
    for (int l = 0; l < 10; l++) S.county.push_back(COUNTY_NAMES[l]);
  }
  S.L = static_cast<int>(adj.size());
  S.nb = dagar_neighbors(adj);
  // DAGAR needs every area except the first to have an earlier neighbour.
  for (int l = 1; l < S.L; l++)
    if (S.nb.n_lt[l] == 0)
      die("areal graph: area " + std::to_string(l + 1) + " has no earlier neighbour");

  // The prior-truth forests are drawn first from the DGM stream, so pdp can
  // rebuild them from data_seed alone (rebuild_prior_truth).
  if (DGM_PRIOR_TRUTH) draw_prior_truth(rng, K, S.truth);

  imbalance_design(K, S.alpha_true, S.category);
  // True rho_k equally spaced on [0.3, 0.8]; true Lambda (A_true) as set by set_dgm.
  S.rho_true.resize(K);
  for (int k = 0; k < K; k++)
    S.rho_true[k] = (K == 1) ? 0.3 : 0.3 + (0.8 - 0.3) * k / (K - 1);
  S.A_true.assign((size_t)K * K, 0.0);
  if (A_SHARED_FACTOR) {
    // sparse: one dominant common factor (column 0) in every row, a small
    // component-specific diagonal, and a small cross term for the rest.
    for (int k = 0; k < K; k++) {
      S.A_true[(size_t)k * K + 0] = A_SHARE_TRUE;
      for (int j = 1; j < k; j++) S.A_true[(size_t)k * K + j] = A_CROSS_TRUE;
      if (k > 0) S.A_true[(size_t)k * K + k] = A_OWN_TRUE;
    }
  } else {
    for (int k = 0; k < K; k++) {
      S.A_true[(size_t)k * K + k] = A_DIAG_TRUE;
      for (int j = 0; j < k; j++) S.A_true[(size_t)k * K + j] = A_OFF_TRUE;
    }
  }

  // true spatial fields: independent DAGAR(rho_k) mixed by A, row-centred
  int L = S.L;
  S.phitilde_true.assign((size_t)K * L, 0.0);
  for (int k = 0; k < K; k++) {
    std::vector<double> ph = rdagar(rng, S.rho_true[k], S.nb);
    for (int l = 0; l < L; l++) S.phitilde_true[(size_t)k * L + l] = ph[l];
  }
  S.phi_true.assign((size_t)K * L, 0.0);
  for (int k = 0; k < K; k++)
    for (int l = 0; l < L; l++) {
      double v = 0.0;
      for (int j = 0; j <= k; j++)
        v += S.A_true[(size_t)k * K + j] * S.phitilde_true[(size_t)j * L + l];
      S.phi_true[(size_t)k * L + l] = v;
    }
  for (int k = 0; k < K; k++) {
    double rm = 0.0;
    for (int l = 0; l < L; l++) rm += S.phi_true[(size_t)k * L + l];
    rm /= L;
    for (int l = 0; l < L; l++) S.phi_true[(size_t)k * L + l] -= rm;
  }

  const PriorTruth* pt = DGM_PRIOR_TRUTH ? &S.truth : nullptr;
  dgm_make_set(rng, n, K, S.alpha_true, S.phi_true, L, /*ensure_both=*/true, pt,
               S.X, S.C, S.area, S.eta, S.pi, S.Y);
  dgm_make_set(rng, ntest, K, S.alpha_true, S.phi_true, L, /*ensure_both=*/false, pt,
               S.Xt, S.Ct, S.areat, S.etat, S.pit, S.Yt);
  return S;
}

// ===== Fit configuration, priors and the method grid =====

// Models. glm: linear predictor in [X C]. ubart: one 200-tree ensemble on all
// columns per outcome, joint spatial block. sgbart / sgbarteq: class-blocked
// ensembles with graded / equal per-class prior scales. ibart: the ubart mean
// fitted to each outcome separately (K chains), each with its own univariate
// DAGAR field, rho_k and loading (A diagonal). pbart: the K outcomes stacked into
// one outcome of n*K rows with a single ensemble and a single spatial field.
enum ModelId {
  M_GLM = 0, M_UBART = 1, M_SGBART = 2, M_IBART = 3, M_SGBART_EQ = 4, M_PBART = 5
};

struct FitCfg {
  int K = 2, rep = 1;
  ModelId model = M_SGBART;
  bool logit = false;      // link
  bool balanced = false;   // weight
  bool spatial = true;
  int niter = 30000, burnin = 15000, thin = 50;
  int n = 1500, ntest = 4000;
  std::string outdir = ".";
};

// Tree prior (gamma, beta_in, beta_mix) and minimum leaf size; prior sds of
// alpha, the entries of A and the glm coefficients; RW step for logit(rho).
static const double GAMMA_ = 0.95, BETA_IN = 2.0, BETA_MIX = 4.0;
static const int MIN_NODE = 5;
static const double SIGMA_ALPHA = 2.0, SIGMA_A = 1.0, SIGMA_BETA = 2.0;
static const double RHO_STEP = 0.8;
static int NBETA_GLM = NCOL_ALL;  // one linear coefficient per design column (set_dgm)

static std::string model_name(ModelId m) {
  switch (m) {
    case M_GLM: return "glm";
    case M_UBART: return "ubart";
    case M_SGBART: return "sgbart";
    case M_IBART: return "ibart";
    case M_SGBART_EQ: return "sgbarteq";
    case M_PBART: return "pbart";
  }
  return "?";
}

// Method index 1..48: model x link (probit, logit) x weight (none, balanced) x
// spatial (on, off), with spatial varying fastest.
static const int N_MODELS = 6;
static const int N_METHODS = N_MODELS * 2 * 2 * 2;   // 48

static int method_index(const FitCfg& c) {
  int mi = static_cast<int>(c.model);
  int li = c.logit ? 1 : 0;
  int wi = c.balanced ? 1 : 0;
  int si = c.spatial ? 0 : 1;
  return ((mi * 2 + li) * 2 + wi) * 2 + si + 1;
}

// n_idx for the seed: standard sample sizes 500/1500/4000 -> 1/2/3, else 0.
static int n_index(int n) { return n == 500 ? 1 : (n == 1500 ? 2 : (n == 4000 ? 3 : 0)); }

// ===== Seeds: injective maps to the data and MCMC random-number streams =====

// data_seed: one data set per (dgm, K, n, rep), shared by all 48 methods. For
// n in {500, 1500, 4000} it is DGM_STRIDE * dgm + SEED_BASE + 10000 K + 1000 n_idx
// + rep; any other n uses a disjoint high block that encodes (K, n, rep)
// positionally. Each DGM has its own block, so all seeds are distinct.
static const int64_t SEED_BASE = 20270000LL;   // arbitrary offset
static const int64_t NONSTD_BLOCK = 1000000000000LL;  // >> any standard-n seed
static const int64_t NONSTD_N_STRIDE = 1024LL;        // rep < 1024
static const int64_t NONSTD_K_STRIDE = 4194304LL;     // n   < 2^22

static const int64_t DGM_STRIDE = 20000000000000LL;   // 2e13 > any within-block seed

static int64_t data_seed_for(int K, int n, int rep) {
  const int nidx = n_index(n);
  const int64_t dgm_off = DGM_STRIDE * (int64_t)DGM_ID;
  if (nidx != 0) return dgm_off + SEED_BASE + 10000LL * K + 1000LL * nidx + rep;
  return dgm_off + NONSTD_BLOCK +
         ((int64_t)K * NONSTD_K_STRIDE + (int64_t)n) * NONSTD_N_STRIDE + (int64_t)rep;
}

// fit_seed = 64 * data_seed + method_index: one MCMC stream per (data set,
// method), injective because 64 exceeds the number of methods.
static const int64_t FIT_SEED_STRIDE = 64;   // > 48 = number of methods
static_assert(N_METHODS < 64, "FIT_SEED_STRIDE must exceed the number of methods");

static int64_t fit_seed_for(int64_t data_seed, int method_index_) {
  return data_seed * FIT_SEED_STRIDE + (int64_t)method_index_;
}

struct EnsSpec {
  std::string name;
  std::vector<int> cols;      // 1-based into Xall
  std::vector<int> var_group; // 1-based
  int ntree;
  double tau2;
};

// Ensemble prior scales. Every BART model has 200 trees and the same total prior
// sd TOTAL_PRIOR_SD for its mean function; models differ only in how this budget
// is split across column blocks. Leaf variance tau2 = (target sd)^2 / ntree.
static double TOTAL_PRIOR_SD = 2.9655;   // = sd of the true non-spatial signal
static int NTREE_TOTAL = 200;
static int NTREE_CLASS = 22;   // x 8 = 176
static int NTREE_INT   = 12;
static int NTREE_BASE  = 12;   // 176 + 12 + 12 = 200 for every BART model
// highdim (G = 12) splits the 200 trees as 12 x 15 + 10 + 10 (set_dgm).

static std::vector<EnsSpec> ensemble_specs(ModelId model) {
  std::vector<EnsSpec> specs;
  auto leaf_var = [](double target, int m) { double s = target / std::sqrt((double)m); return s * s; };
  // 1-based class id of each column of [X C]; the confounders form group G + 1
  auto colgrp = [](int j1) {
    return (j1 <= P_EXPO) ? ((j1 - 1) / GROUP_SIZE + 1) : (G_GROUPS + 1);
  };

  if (model == M_SGBART || model == M_SGBART_EQ) {
    // Class target sds: sgbart uses the graded prior profile GAMP (relative class
    // importance assumed known, even when the DGM's true sds GAMP_DGM differ);
    // sgbarteq gives every class the RMS of that profile. All block sds are then
    // rescaled so the total prior sd equals TOTAL_PRIOR_SD.
    double csd[MAX_GROUPS], eq = 0.0;
    for (int g = 0; g < G_GROUPS; g++) { csd[g] = GAMP[g] * CLASS_UNIT_SD; eq += csd[g] * csd[g]; }
    eq = std::sqrt(eq / G_GROUPS);
    if (model == M_SGBART_EQ) for (int g = 0; g < G_GROUPS; g++) csd[g] = eq;
    double bsd = BASE_AMP * BASE_UNIT_SD;
    double isd = 0.25 * TOTAL_PRIOR_SD;          // modest allowance for cross-class terms
    double ss = bsd * bsd + isd * isd;
    for (int g = 0; g < G_GROUPS; g++) ss += csd[g] * csd[g];
    double sc = TOTAL_PRIOR_SD / std::sqrt(ss);  // enforce the shared total prior sd
    for (int g = 0; g < G_GROUPS; g++) {
      EnsSpec e;
      e.name = "group" + std::to_string(g + 1);
      for (int j = 0; j < GROUP_SZ[g]; j++) {
        e.cols.push_back(GROUP_OFF0[g] + j + 1);
        e.var_group.push_back(g + 1);
      }
      e.ntree = NTREE_CLASS;
      e.tau2 = leaf_var(csd[g] * sc, NTREE_CLASS);
      specs.push_back(e);
    }
    {  // int: all columns of [X C], so between-class terms remain representable
      EnsSpec e;
      e.name = "int";
      for (int j = 1; j <= NCOL_ALL; j++) { e.cols.push_back(j); e.var_group.push_back(colgrp(j)); }
      e.ntree = NTREE_INT;
      e.tau2 = leaf_var(isd * sc, NTREE_INT);
      specs.push_back(e);
    }
    {
      EnsSpec e;
      e.name = "base";
      e.cols = {P_EXPO + 1, P_EXPO + 2};
      e.var_group = {G_GROUPS + 1, G_GROUPS + 1};
      e.ntree = NTREE_BASE;
      e.tau2 = leaf_var(bsd * sc, NTREE_BASE);
      specs.push_back(e);
    }
  } else if (model == M_UBART || model == M_IBART || model == M_PBART) {
    // ubart, ibart and pbart: one 200-tree ensemble on all columns with the full
    // TOTAL_PRIOR_SD; they differ only in the data it is fitted to (see ModelId).
    EnsSpec e;
    e.name = "all";
    for (int j = 1; j <= NCOL_ALL; j++) { e.cols.push_back(j); e.var_group.push_back(1); }  // one nominal group
    e.ntree = NTREE_TOTAL;
    e.tau2 = leaf_var(TOTAL_PRIOR_SD, NTREE_TOTAL);
    specs.push_back(e);
  }
  return specs;  // empty for glm
}

// ===== set_dgm: the only writer of the DGM globals =====

// Converts the relative class profile into absolute class sds; with it the total
// non-spatial signal sd under graded is about 2.965, i.e. TOTAL_PRIOR_SD.
static const double CLASS_AMP_SCALE = 2.2850;

// flat: equal true class sds with the same sum of squares as the graded profile.
static const double GAMP_DGM_FLAT8 = 0.45379 * CLASS_AMP_SCALE;    // = 1.03690982
// Twelve equal amplitudes preserving the same total: a = sqrt((TOTAL^2 -
// (BASE_AMP*BASE_UNIT_SD)^2) / 12), expressed on the same relative scale.
static const double GAMP_DGM_FLAT12 = 0.370524 * CLASS_AMP_SCALE;  // = 0.84664734

static int dgm_index(const std::string& name) {
  if (name == "graded") return D_GRADED;
  if (name == "flat") return D_FLAT;
  if (name == "prior") return D_PRIOR;
  if (name == "spatialheavy") return D_SPATIALHEAVY;
  if (name == "highdim") return D_HIGHDIM;
  if (name == "sparse") return D_SPARSE;
  return -1;
}

static void set_dgm(const std::string& name) {
  int d = dgm_index(name);
  if (d < 0 || d >= N_DGMS)
    die("--dgm must be graded|flat|prior|spatialheavy|highdim|sparse (got '" + name + "')");
  DGM_ID = static_cast<DgmId>(d);
  DGM_NAME = name;

  // --- shared defaults (the graded design); GAMP_GRADED8 is the relative profile ---
  static const double GAMP_GRADED8[8] = {0.820, 0.656, 0.492, 0.369, 0.287, 0.205, 0.164, 0.123};
  G_GROUPS = 8; GROUP_SIZE = 6; Q_CONF = 2;
  for (int g = 0; g < 8; g++) {
    GAMP[g] = GAMP_GRADED8[g] * CLASS_AMP_SCALE;
    GAMP_DGM[g] = GAMP[g];
  }
  BASE_AMP = 0.41;
  // Each class form is normalised to unit variance in class_f.
  CLASS_UNIT_SD = 1.0; BASE_UNIT_SD = 1.0680;
  A_DIAG_TRUE = 0.8; A_OFF_TRUE = 0.35;
  A_SHARED_FACTOR = false; A_SHARE_TRUE = 0.0; A_OWN_TRUE = 0.0; A_CROSS_TRUE = 0.0;
  DGM_LATTICE = false;
  DGM_SIGN_FLIP = true; DGM_PRIOR_TRUTH = false;
  TOTAL_PRIOR_SD = 2.9655;
  NTREE_TOTAL = 200; NTREE_CLASS = 22; NTREE_INT = 12; NTREE_BASE = 12;

  // --- per-DGM deltas ---
  switch (DGM_ID) {
    case D_GRADED:
      break;
    case D_FLAT:
      // equal true class sds; the sgbart prior profile stays graded.
      for (int g = 0; g < 8; g++) GAMP_DGM[g] = GAMP_DGM_FLAT8;
      break;
    case D_PRIOR:
      // truth drawn from sgbarteq's prior (draw_prior_truth); the sgbart prior
      // profile stays graded. No shared F, no sign flip.
      DGM_PRIOR_TRUTH = true;
      DGM_SIGN_FLIP = false;
      break;
    case D_SPATIALHEAVY:
      // Graded mean; larger Lambda, so the spatial share of signal variance is ~35%
      // (vs ~8%) and true spatial rows correlate more (~0.66 at K = 10). Intercepts
      // are recalibrated to keep the graded prevalences (imbalance_design).
      A_DIAG_TRUE = 1.60; A_OFF_TRUE = 1.30;
      break;
    case D_HIGHDIM:
      // G = 12 classes of 6 (p = 72); forms recycled as g mod 8; equal true class sds.
      G_GROUPS = 12;
      for (int g = 0; g < 12; g++) {
        GAMP[g] = GAMP_GRADED8[g % 8] * CLASS_AMP_SCALE;
        GAMP_DGM[g] = GAMP_DGM_FLAT12;
      }
      // The sgbart prior profile recycles the graded 8-vector.
      NTREE_CLASS = 15; NTREE_INT = 10; NTREE_BASE = 10;   // 12*15 + 10 + 10 = 200
      break;
    case D_SPARSE:
      // Many small clusters with strongly shared spatial structure: the 6 x 8 lattice
      // (about 10 subjects per area at n = 500), a shared-factor Lambda and equal true
      // class sds. Intercepts are calibrated per component (imbalance_design).
      DGM_LATTICE = true;
      for (int g = 0; g < 8; g++) GAMP_DGM[g] = GAMP_DGM_FLAT8;
      A_SHARED_FACTOR = true;
      // Spatial share of signal variance ~0.35 (as in spatialheavy); mean pairwise
      // correlation of the true spatial rows ~0.95 at K = 10.
      A_SHARE_TRUE = 2.20; A_OWN_TRUE = 0.64; A_CROSS_TRUE = 0.21;
      break;
  }

  // --- derived layout ---
  P_EXPO = G_GROUPS * GROUP_SIZE;
  NCOL_ALL = P_EXPO + Q_CONF;
  NBETA_GLM = NCOL_ALL;
  for (int g = 0; g < G_GROUPS; g++) { GROUP_OFF0[g] = g * GROUP_SIZE; GROUP_SZ[g] = GROUP_SIZE; }
  if (G_GROUPS > MAX_GROUPS) die("set_dgm: G exceeds MAX_GROUPS");
  if (G_GROUPS * NTREE_CLASS + NTREE_INT + NTREE_BASE != NTREE_TOTAL)
    die("set_dgm: class/int/base tree counts do not sum to NTREE_TOTAL");
}

// ===== prior DGM: draw the truth from sgbarteq's own prior =====
// A node at depth d splits with probability psplit(d, ...); the split column and
// cut are drawn as in the sampler's grow move on a fixed N(0, 1) reference design
// of NREF_PRIOR rows, and no split is made if a child would have < MIN_NODE rows.
// Leaf values are N(0, tau2) with the ensemble's own tau2.

static const int NREF_PRIOR = 4000;

static void draw_prior_tree(Tree& t, const std::vector<double>& Xr, int nref, int pf,
                            const std::vector<int>& var_group, double tau2, RNG& rng) {
  t = tree_stump();
  std::vector<std::vector<int>> rows_of;                 // rows per node id
  std::vector<int> all(nref);
  for (int i = 0; i < nref; i++) all[i] = i;
  rows_of.push_back(all);
  std::vector<uint32_t> pg(1, 0u);                       // group mask on the path
  std::vector<int> queue(1, 0);
  std::vector<int> elig;
  std::vector<double> uv;
  while (!queue.empty()) {
    int b = queue.back(); queue.pop_back();
    int d = t.depth[b];
    int ng = popcount32(pg[b]);
    if (rng.unif() >= psplit(d, ng, GAMMA_, BETA_IN, BETA_MIX)) continue;   // stays a leaf
    const std::vector<int> rows_b = rows_of[b];
    eligible_cols(Xr, nref, pf, rows_b, elig);
    if (elig.empty()) continue;
    int v = elig[rng.unif_int(static_cast<int>(elig.size()))];
    sorted_unique(Xr, nref, v, rows_b, uv);
    int nu = static_cast<int>(uv.size());
    if (nu < 2) continue;
    double cutval = uv[1 + rng.unif_int(nu - 1)];
    std::vector<int> rowsL, rowsR;
    for (int i : rows_b) {
      if (Xr[(size_t)v * nref + i] < cutval) rowsL.push_back(i);
      else rowsR.push_back(i);
    }
    // A split the prior requests but the constraints forbid leaves the node a leaf
    // (no retry), so this is the prior conditioned on admissible splits.
    if ((int)rowsL.size() < MIN_NODE || (int)rowsR.size() < MIN_NODE) continue;
    int Lc = t.size(), Rc = t.size() + 1;
    grow_apply(t, b, v, cutval);
    uint32_t gm = pg[b] | (1u << (var_group[v] - 1));
    rows_of.resize(t.size());
    pg.resize(t.size(), 0u);
    rows_of[Lc] = std::move(rowsL); rows_of[Rc] = std::move(rowsR);
    pg[Lc] = gm; pg[Rc] = gm;
    queue.push_back(Lc); queue.push_back(Rc);
  }
  const double sd = std::sqrt(tau2);
  for (int b = 0; b < t.size(); b++)
    if (t.var[b] < 0) t.mu[b] = sd * rng.norm();
}

static void draw_prior_truth(RNG& rng, int K, PriorTruth& out) {
  std::vector<EnsSpec> specs = ensemble_specs(M_SGBART_EQ);
  const int ne = static_cast<int>(specs.size());
  out.K = K;
  out.cols.clear();
  for (const auto& es : specs) out.cols.push_back(es.cols);

  // reference design, col-major NREF_PRIOR x NCOL_ALL (all N(0,1), as the DGM)
  std::vector<double> Xref((size_t)NREF_PRIOR * NCOL_ALL);
  for (size_t t = 0; t < Xref.size(); t++) Xref[t] = rng.norm();

  out.ens.assign(K, std::vector<std::vector<Tree>>(ne));
  for (int k = 0; k < K; k++) {
    for (int e = 0; e < ne; e++) {
      const EnsSpec& es = specs[e];
      const int pf = static_cast<int>(es.cols.size());
      std::vector<double> Xe((size_t)NREF_PRIOR * pf);        // the ensemble's columns
      for (int j = 0; j < pf; j++)
        std::copy(Xref.begin() + (size_t)(es.cols[j] - 1) * NREF_PRIOR,
                  Xref.begin() + (size_t)es.cols[j] * NREF_PRIOR,
                  Xe.begin() + (size_t)j * NREF_PRIOR);
      out.ens[k][e].resize(es.ntree);
      for (int t = 0; t < es.ntree; t++)
        draw_prior_tree(out.ens[k][e][t], Xe, NREF_PRIOR, pf, es.var_group, es.tau2, rng);
    }
  }

  // affine renormalisation over the reference design: mean 0, sd TOTAL_PRIOR_SD
  out.scale.assign(K, 1.0);
  out.offset.assign(K, 0.0);
  std::vector<double> row(NCOL_ALL), fv(NREF_PRIOR);
  for (int k = 0; k < K; k++) {
    for (int i = 0; i < NREF_PRIOR; i++) {
      for (int j = 0; j < NCOL_ALL; j++) row[j] = Xref[(size_t)j * NREF_PRIOR + i];
      double v = 0.0;
      for (int e = 0; e < ne; e++)
        for (const auto& t : out.ens[k][e]) v += tree_eval_point(t, row.data(), out.cols[e]);
      fv[i] = v;
    }
    double mu = 0.0;
    for (double v : fv) mu += v;
    mu /= NREF_PRIOR;
    double ss = 0.0;
    for (double v : fv) ss += (v - mu) * (v - mu);
    double s = std::sqrt(ss / (NREF_PRIOR - 1));
    out.offset[k] = mu;
    out.scale[k] = (s > 0.0) ? TOTAL_PRIOR_SD / s : 1.0;
  }
}

// Rebuild the prior truth from data_seed alone (draw_prior_truth consumes the
// DGM stream first), so pdp can compute the true curves without the data.
static PriorTruth rebuild_prior_truth(int64_t data_seed, int K) {
  RNG rng(static_cast<uint64_t>(data_seed));
  PriorTruth pt;
  draw_prior_truth(rng, K, pt);
  return pt;
}

// ===== Multivariate spatial block: full conditionals of phitilde, A and rho =====
// With residual e = z - alpha - f, the data enter through the per-area sums
// Om_lk = sum_{i in l} omega_ik and G_lk = sum_{i in l} omega_ik e_ik.

struct SpatialState {
  std::vector<double> phitilde;  // K x L row-major
  std::vector<double> A;         // K x K row-major, lower-triangular
  std::vector<double> rho;       // K
  std::vector<double> phi;       // K x L row-major
};

static void per_area_sums(const std::vector<double>& omega, const std::vector<double>& e,
                          const std::vector<int>& area, int n, int K, int L,
                          std::vector<double>& Om, std::vector<double>& Gl) {
  Om.assign((size_t)L * K, 0.0);
  Gl.assign((size_t)L * K, 0.0);
  for (int k = 0; k < K; k++)
    for (int i = 0; i < n; i++) {
      int l = area[i] - 1;
      double w = omega[(size_t)k * n + i];
      Om[(size_t)l * K + k] += w;
      Gl[(size_t)l * K + k] += w * e[(size_t)k * n + i];
    }
}

// Joint Gaussian draw of vec(phitilde) (index j*L + l). Precision: blockdiag of
// Q(rho_j) plus H'WH, whose area-l block is A' diag(Om_l) A; linear term A' G_l.
static void update_latent_fields(SpatialState& sp, const std::vector<double>& Om,
                                 const std::vector<double>& Gl, const DagarNB& nb,
                                 int K, RNG& rng) {
  int L = nb.L, LK = L * K;
  std::vector<double> P((size_t)LK * LK, 0.0), bvec(LK, 0.0);
  std::vector<double> Qj;
  for (int j = 0; j < K; j++) {
    dagar_precision_dense(sp.rho[j], nb, Qj);
    for (int l = 0; l < L; l++)
      for (int l2 = 0; l2 < L; l2++)
        P[(size_t)(j * L + l) * LK + (j * L + l2)] = Qj[(size_t)l * L + l2];
  }
  for (int l = 0; l < L; l++) {
    for (int j = 0; j < K; j++) {
      for (int j2 = 0; j2 < K; j2++) {
        double s = 0.0;
        for (int k = std::max(j, j2); k < K; k++)
          s += sp.A[(size_t)k * K + j] * sp.A[(size_t)k * K + j2] * Om[(size_t)l * K + k];
        P[(size_t)(j * L + l) * LK + (j2 * L + l)] += s;
      }
      double bv = 0.0;
      for (int k = j; k < K; k++) bv += sp.A[(size_t)k * K + j] * Gl[(size_t)l * K + k];
      bvec[(size_t)j * L + l] += bv;
    }
  }
  if (!chol_lower(P, LK)) die("update_latent_fields: (Qcal + H'WH) not SPD");
  std::vector<double> mu = bvec;
  solve_lower(P, LK, mu);
  solve_upperT(P, LK, mu);
  std::vector<double> z(LK);
  for (int t = 0; t < LK; t++) z[t] = rng.norm();
  solve_upperT(P, LK, z);  // Cov = P^{-1}
  for (int j = 0; j < K; j++)
    for (int l = 0; l < L; l++)
      sp.phitilde[(size_t)j * L + l] = mu[(size_t)j * L + l] + z[(size_t)j * L + l];
}

// Row-wise conjugate Gaussian draw of A (entries a priori N(0, SIGMA_A^2)), with
// A_kk > 0 by rejection (at most 50 tries). If all tries fail the row keeps its
// previous value and n_exhaust is incremented (reported as a_reject_exhausted).
static void update_A(SpatialState& sp, const std::vector<double>& Om,
                     const std::vector<double>& Gl, int K, int L, RNG& rng,
                     int64_t& n_exhaust) {
  for (int k = 0; k < K; k++) {
    int kk = k + 1;
    std::vector<double> prec((size_t)kk * kk, 0.0), rhs(kk, 0.0);
    for (int a = 0; a < kk; a++) prec[(size_t)a * kk + a] = 1.0 / (SIGMA_A * SIGMA_A);
    for (int l = 0; l < L; l++) {
      double w = Om[(size_t)l * K + k];
      double gv = Gl[(size_t)l * K + k];
      for (int a = 0; a < kk; a++) {
        double pa = sp.phitilde[(size_t)a * L + l];
        rhs[a] += gv * pa;
        for (int b2 = 0; b2 <= a; b2++) {
          double val = w * pa * sp.phitilde[(size_t)b2 * L + l];
          prec[(size_t)a * kk + b2] += val;
          if (b2 != a) prec[(size_t)b2 * kk + a] += val;
        }
      }
    }
    if (!chol_lower(prec, kk)) continue;  // keep previous row
    std::vector<double> mu = rhs;
    solve_lower(prec, kk, mu);
    solve_upperT(prec, kk, mu);
    bool ok = false;
    std::vector<double> cand(kk);
    for (int tries = 0; tries < 50; tries++) {
      std::vector<double> z(kk);
      for (int a = 0; a < kk; a++) z[a] = rng.norm();
      solve_upperT(prec, kk, z);  // Cov = prec^{-1}
      for (int a = 0; a < kk; a++) cand[a] = mu[a] + z[a];
      if (cand[kk - 1] > 0.0) { ok = true; break; }
    }
    if (ok)
      for (int a = 0; a < kk; a++) sp.A[(size_t)k * K + a] = cand[a];
    else
      n_exhaust++;   // row keeps its previous value
  }
}

// Random-walk MH for each rho_k on the logit scale (step RHO_STEP); uniform prior
// on (0, 1), with log(rho (1 - rho)) as the Jacobian term.
static void update_rho(SpatialState& sp, const DagarNB& nb, int K, RNG& rng) {
  int L = nb.L;
  for (int k = 0; k < K; k++) {
    double cur = sp.rho[k];
    double theta = logit_(cur);
    double theta_star = theta + RHO_STEP * rng.norm();
    double star = 1.0 / (1.0 + std::exp(-theta_star));
    if (star <= 0.0 || star >= 1.0) continue;
    const double* phit_k = &sp.phitilde[(size_t)k * L];
    double la = rho_log_cond(star, phit_k, nb) - rho_log_cond(cur, phit_k, nb) +
                std::log(star * (1.0 - star)) - std::log(cur * (1.0 - cur));
    if (std::log(rng.unif()) < la) sp.rho[k] = star;
  }
}

// phi = A phitilde (row k mixes fields 0..k).
static void recompute_phi(SpatialState& sp, int K, int L) {
  for (int k = 0; k < K; k++)
    for (int l = 0; l < L; l++) {
      double v = 0.0;
      for (int j = 0; j <= k; j++)
        v += sp.A[(size_t)k * K + j] * sp.phitilde[(size_t)j * L + l];
      sp.phi[(size_t)k * L + l] = v;
    }
}

// ===== Univariate spatial block (ibart, pbart) =====
// eta_i = alpha + f(x_i) + a phitilde_{s_i}, a > 0, phitilde ~ DAGAR(rho): one field,
// one rho and one scalar loading; only outcome slot k is read or written.

// Per-area weight / weighted-residual sums for ONE outcome (length L each).
static void per_area_sums_one(const std::vector<double>& omega, const std::vector<double>& e,
                              const std::vector<int>& area, int n, int k, int L,
                              std::vector<double>& Om, std::vector<double>& Gl) {
  Om.assign(L, 0.0);
  Gl.assign(L, 0.0);
  for (int i = 0; i < n; i++) {
    int l = area[i] - 1;
    double w = omega[(size_t)k * n + i];
    Om[l] += w;
    Gl[l] += w * e[(size_t)k * n + i];
  }
}

// phitilde | . ~ N(P^{-1} b, P^{-1}) with P = Q(rho) + a^2 diag(Om), b = a * Gl.
static void update_field_uni(double* phit, double a, double rho,
                             const std::vector<double>& Om, const std::vector<double>& Gl,
                             const DagarNB& nb, RNG& rng) {
  const int L = nb.L;
  std::vector<double> P;
  dagar_precision_dense(rho, nb, P);
  std::vector<double> bvec(L);
  for (int l = 0; l < L; l++) {
    P[(size_t)l * L + l] += a * a * Om[l];
    bvec[l] = a * Gl[l];
  }
  if (!chol_lower(P, L)) die("update_field_uni: (Q + a^2 Om) not SPD");
  std::vector<double> mu = bvec;
  solve_lower(P, L, mu);
  solve_upperT(P, L, mu);
  std::vector<double> z(L);
  for (int l = 0; l < L; l++) z[l] = rng.norm();
  solve_upperT(P, L, z);  // Cov = P^{-1}
  for (int l = 0; l < L; l++) phit[l] = mu[l] + z[l];
}

// a | . ~ N(rhs/prec, 1/prec) truncated to a > 0 (same 50-try rejection and
// exhaustion count as update_A).
static void update_loading_uni(double& a, const double* phit, const std::vector<double>& Om,
                               const std::vector<double>& Gl, int L, RNG& rng,
                               int64_t& n_exhaust) {
  double prec = 1.0 / (SIGMA_A * SIGMA_A), rhs = 0.0;
  for (int l = 0; l < L; l++) {
    double p = phit[l];
    prec += Om[l] * p * p;
    rhs += Gl[l] * p;
  }
  double mu = rhs / prec, sd = 1.0 / std::sqrt(prec);
  bool ok = false;
  for (int tries = 0; tries < 50; tries++) {
    double cand = mu + sd * rng.norm();
    if (cand > 0.0) { a = cand; ok = true; break; }
  }
  if (!ok) n_exhaust++;   // previous a kept
}

// Logit-scale RW-MH for the single rho of this outcome (step RHO_STEP).
static void update_rho_uni(double& rho, const double* phit, const DagarNB& nb, RNG& rng) {
  double cur = rho;
  double theta_star = logit_(cur) + RHO_STEP * rng.norm();
  double star = 1.0 / (1.0 + std::exp(-theta_star));
  if (star <= 0.0 || star >= 1.0) return;
  double la = rho_log_cond(star, phit, nb) - rho_log_cond(cur, phit, nb) +
              std::log(star * (1.0 - star)) - std::log(cur * (1.0 - cur));
  if (std::log(rng.unif()) < la) rho = star;
}

// ===== Test-set metrics =====

static double vmean(const std::vector<double>& v) {
  if (v.empty()) return NAN;
  double s = 0.0;
  for (double x : v) s += x;
  return s / v.size();
}

static double rmse_of(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.empty()) return NAN;
  double s = 0.0;
  for (size_t i = 0; i < a.size(); i++) { double d = a[i] - b[i]; s += d * d; }
  return std::sqrt(s / a.size());
}

static double mae_of(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.empty()) return NAN;
  double s = 0.0;
  for (size_t i = 0; i < a.size(); i++) s += std::fabs(a[i] - b[i]);
  return s / a.size();
}

static double brier_of(const std::vector<double>& p, const std::vector<uint8_t>& y) {
  if (p.empty()) return NAN;
  double s = 0.0;
  for (size_t i = 0; i < p.size(); i++) { double d = p[i] - y[i]; s += d * d; }
  return s / p.size();
}

static const double CLAMP_EPS = 1e-12;

static double logloss_of(const std::vector<double>& p, const std::vector<uint8_t>& y) {
  if (p.empty()) return NAN;
  double s = 0.0;
  for (size_t i = 0; i < p.size(); i++) {
    double pc = std::min(std::max(p[i], CLAMP_EPS), 1.0 - CLAMP_EPS);
    s += (y[i] == 1) ? -std::log(pc) : -std::log(1.0 - pc);
  }
  return s / p.size();
}

static double sd_of(const std::vector<double>& v) {
  size_t n = v.size();
  if (n < 2) return NAN;
  double m = vmean(v), s = 0.0;
  for (double x : v) s += (x - m) * (x - m);
  return std::sqrt(s / (n - 1));
}

static double cor_or_na(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() <= 2) return NAN;
  double sa = sd_of(a), sb = sd_of(b);
  if (!(sa > 0.0) || !(sb > 0.0)) return NAN;
  return pearson_cor(a, b);
}

struct RocRes {
  double auc = NAN, thr = NAN, sens = NAN, spec = NAN;
  std::vector<double> fpr, tpr;  // step curve (starts at 0,0)
};

// ROC curve from one sweep over the sorted scores (ties processed together),
// trapezoid AUC, and the Youden-optimal threshold.
static RocRes roc_stats(const std::vector<double>& score, const std::vector<uint8_t>& y) {
  RocRes R;
  int n = static_cast<int>(score.size());
  int P = 0;
  for (uint8_t v : y) P += v;
  int N = n - P;
  if (P == 0 || N == 0) return R;
  std::vector<int> ord(n);
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](int a, int b) { return score[a] > score[b]; });
  R.fpr.push_back(0.0);
  R.tpr.push_back(0.0);
  int tp = 0, fp = 0, prev_fp = 0, prev_tp = 0;
  double auc = 0.0, best_j = -INFINITY;
  R.thr = score[ord[0]] + 1.0; R.sens = 0.0; R.spec = 1.0;
  int i = 0;
  while (i < n) {
    double sc = score[ord[i]];
    while (i < n && score[ord[i]] == sc) {
      if (y[ord[i]] == 1) tp++; else fp++;
      i++;
    }
    auc += (fp - prev_fp) * (tp + prev_tp) / 2.0;
    prev_fp = fp; prev_tp = tp;
    double f = static_cast<double>(fp) / N, t = static_cast<double>(tp) / P;
    R.fpr.push_back(f); R.tpr.push_back(t);
    double j = t - f;
    if (j > best_j) { best_j = j; R.thr = sc; R.sens = t; R.spec = 1.0 - f; }
  }
  R.auc = auc / (static_cast<double>(P) * N);
  return R;
}

// sensitivity / specificity at a fixed probability threshold (pos if score >= thr).
static void sens_spec_at(const std::vector<double>& score, const std::vector<uint8_t>& y,
                         double thr, double& sens, double& spec) {
  int tp = 0, fn = 0, tn = 0, fp = 0;
  for (size_t i = 0; i < score.size(); i++) {
    bool pred = score[i] >= thr;
    if (y[i] == 1) { if (pred) tp++; else fn++; }
    else { if (pred) fp++; else tn++; }
  }
  sens = (tp + fn) > 0 ? static_cast<double>(tp) / (tp + fn) : NAN;
  spec = (tn + fp) > 0 ? static_cast<double>(tn) / (tn + fp) : NAN;
}

// Interpolate the ROC polyline onto a common FPR grid: at an FPR shared by several
// points (a vertical segment from tied scores) the top value is used, and between
// points the curve is interpolated linearly.
static std::vector<double> interp_roc(const std::vector<double>& fpr,
                                      const std::vector<double>& tpr,
                                      const std::vector<double>& grid) {
  std::vector<double> out(grid.size(), NAN);
  if (fpr.empty()) return out;
  for (size_t gi = 0; gi < grid.size(); gi++) {
    const double g = grid[gi];
    if (g < fpr.front()) { out[gi] = tpr.front(); continue; }
    if (g >= fpr.back()) { out[gi] = tpr.back(); continue; }
    // last index with fpr[j] <= g  (top of the vertical segment at that fpr)
    const size_t j = (size_t)(std::upper_bound(fpr.begin(), fpr.end(), g) - fpr.begin()) - 1;
    if (fpr[j] == g) { out[gi] = tpr[j]; continue; }   // upper envelope
    const double x0 = fpr[j], x1 = fpr[j + 1], y0 = tpr[j], y1 = tpr[j + 1];
    out[gi] = (x1 == x0) ? y1 : y0 + (y1 - y0) * (g - x0) / (x1 - x0);
  }
  return out;
}

// posterior summary of a draw vector: mean, sd, q025, q975 (type-7)
struct PostSum { double mean = NAN, sd = NAN, q025 = NAN, q975 = NAN; };

static PostSum post_sum(std::vector<double> v) {
  PostSum s;
  if (v.empty()) return s;
  s.mean = vmean(v);
  s.sd = sd_of(v);
  std::sort(v.begin(), v.end());
  s.q025 = quantile7(v, 0.025);
  s.q975 = quantile7(v, 0.975);
  return s;
}

// ===== fit: simulate one data set, run the MCMC, write draws and summaries =====

// Serialize one tree: node ids 1-based, 0 = none / leaf.
static void serialize_tree(BW& w, const Tree& t) {
  int nn = t.size();
  w.u32v(static_cast<uint32_t>(nn));
  for (int i = 0; i < nn; i++) w.i32v(t.var[i] >= 0 ? t.var[i] + 1 : 0);
  for (int i = 0; i < nn; i++) w.f64v(t.cut[i]);
  for (int i = 0; i < nn; i++) w.i32v(t.left[i] >= 0 ? t.left[i] + 1 : 0);
  for (int i = 0; i < nn; i++) w.i32v(t.right[i] >= 0 ? t.right[i] + 1 : 0);
  for (int i = 0; i < nn; i++) w.f64v(t.mu[i]);
  for (int i = 0; i < nn; i++) w.i32v(t.depth[i]);
}

static void run_fit(const FitCfg& cfg) {
  const int K = cfg.K;
  // The nonstandard-n seed block is injective only inside these bounds.
  if (n_index(cfg.n) == 0 &&
      (K >= 1024 || cfg.n >= (int)NONSTD_K_STRIDE || cfg.rep >= (int)NONSTD_N_STRIDE))
    die("nonstandard n needs K < 1024, n < 4194304 and rep < 1024 for a distinct seed");
  const int64_t data_seed = data_seed_for(K, cfg.n, cfg.rep);
  const int midx = method_index(cfg);
  const int64_t fit_seed = fit_seed_for(data_seed, midx);

  // ---- data ----
  RNG dgm_rng(static_cast<uint64_t>(data_seed));
  SimData sim = simulate_study(dgm_rng, cfg.n, cfg.ntest, K);
  const int n = sim.n, ntest = sim.ntest;
  // Number of areas, from the graph the data were generated on.
  const int L = sim.L;
  if (L != (int)sim.county.size() || L != sim.nb.L) die("run_fit: area count inconsistent");

  // ---- pbart: stacked (pooled) data ----
  // Stacked row (k, i) has flat index k*n + i, the col-major layout of the n x K
  // work arrays, so pbart reuses them as one outcome of nfit = n*K rows; only the
  // design and area vectors are copied into stacked order.
  const bool pooled = (cfg.model == M_PBART);
  const int nfit = pooled ? n * K : n;       // rows in the ONE working data set
  const int Kchain = pooled ? 1 : K;         // outcome coordinates in a chain

  // ---- class weights: balanced gives w1 = n / (2 n1), w0 = n / (2 n0) ----
  std::vector<double> prev(K), w1(K), w0(K);
  double npos_all = 0.0;
  for (int k = 0; k < K; k++) {
    double n1 = 0;
    for (int i = 0; i < n; i++) n1 += sim.Y[(size_t)k * n + i];
    prev[k] = n1 / n;
    npos_all += n1;
    if (cfg.balanced && !pooled) {
      double n0 = n - n1;
      if (n1 == 0 || n0 == 0) die("class_weights: every outcome needs both classes");
      w1[k] = n / (2.0 * n1);
      w0[k] = n / (2.0 * n0);
    } else {
      w1[k] = 1.0; w0[k] = 1.0;
    }
  }
  // pbart: balanced weights use the pooled 0/1 split, stored in every w1[k] / w0[k].
  const double prev_pool = npos_all / ((double)n * K);
  if (pooled && cfg.balanced) {
    const double N = (double)n * K, n1 = npos_all, n0 = N - n1;
    if (n1 == 0 || n0 == 0) die("class_weights: the pooled outcome needs both classes");
    for (int k = 0; k < K; k++) { w1[k] = N / (2.0 * n1); w0[k] = N / (2.0 * n0); }
  }
  // Per-observation weight b = w1 y + w0 (1 - y). Probit: omega = b and z is the
  // latent normal with variance 1/b. Logit: omega ~ PG(b, eta) and z = kappa / omega
  // with kappa = (w1 y - w0 (1 - y)) / 2.
  std::vector<double> bmat((size_t)n * K), kappamat((size_t)n * K);
  for (int k = 0; k < K; k++)
    for (int i = 0; i < n; i++) {
      double y = sim.Y[(size_t)k * n + i];
      bmat[(size_t)k * n + i] = w1[k] * y + w0[k] * (1.0 - y);
      kappamat[(size_t)k * n + i] = 0.5 * (w1[k] * y - w0[k] * (1.0 - y));
    }
  const double pg_tail = trigamma_asym(PG_TRUNC + 0.5);

  // ---- design: Xall = [X C], NCOL_ALL columns, col-major ----
  std::vector<double> Xall((size_t)n * NCOL_ALL);
  std::copy(sim.X.begin(), sim.X.end(), Xall.begin());
  std::copy(sim.C.begin(), sim.C.end(), Xall.begin() + (size_t)n * P_EXPO);

  // pbart's stacked design and area vector (row k*n + i holds subject i); for the
  // other models Xfit and areafit alias Xall and sim.area.
  std::vector<double> Xpool;
  std::vector<int> areapool;
  if (pooled) {
    Xpool.resize((size_t)nfit * NCOL_ALL);
    for (int j = 0; j < NCOL_ALL; j++)
      for (int k = 0; k < K; k++)
        std::copy(Xall.begin() + (size_t)j * n, Xall.begin() + (size_t)(j + 1) * n,
                  Xpool.begin() + (size_t)j * nfit + (size_t)k * n);
    areapool.resize(nfit);
    for (int k = 0; k < K; k++)
      std::copy(sim.area.begin(), sim.area.end(), areapool.begin() + (size_t)k * n);
  }
  const std::vector<double>& Xfit = pooled ? Xpool : Xall;
  const std::vector<int>& areafit = pooled ? areapool : sim.area;

  // row-major test design for per-draw prediction: XtR[i * NCOL_ALL + j]
  std::vector<double> XtR((size_t)ntest * NCOL_ALL);
  for (int i = 0; i < ntest; i++) {
    for (int j = 0; j < P_EXPO; j++) XtR[(size_t)i * NCOL_ALL + j] = sim.Xt[(size_t)j * ntest + i];
    for (int j = 0; j < Q_CONF; j++) XtR[(size_t)i * NCOL_ALL + P_EXPO + j] = sim.Ct[(size_t)j * ntest + i];
  }

  // ---- initial values ----
  // alpha_k = g(training prevalence clamped to [0.02, 0.98]), g the link (pbart:
  // the pooled prevalence); trees start as stumps.
  std::vector<double> alpha(K);
  for (int k = 0; k < K; k++) {
    double pcl = std::min(std::max(pooled ? prev_pool : prev[k], 0.02), 0.98);
    alpha[k] = cfg.logit ? logit_(pcl) : qnorm_(pcl);
  }
  std::vector<EnsSpec> specs = ensemble_specs(cfg.model);
  std::vector<std::vector<Forest>> forests;  // [Kchain][ensemble]
  std::vector<std::vector<double>> beta;     // glm: [K][NBETA_GLM]
  std::vector<std::vector<double>> linfit;   // glm: cached W beta per outcome
  if (cfg.model == M_GLM) {
    beta.assign(K, std::vector<double>(NBETA_GLM, 0.0));
    linfit.assign(K, std::vector<double>(n, 0.0));
  } else {
    forests.resize(Kchain);   // pbart fits ONE forest in total, on nfit rows
    for (int k = 0; k < Kchain; k++) {
      for (const auto& es : specs) {
        Forest f;
        f.name = es.name; f.cols = es.cols; f.var_group = es.var_group;
        f.ntree = es.ntree; f.tau2 = es.tau2;
        f.gamma_ = GAMMA_; f.beta_in = BETA_IN; f.beta_mix = BETA_MIX;
        forest_init(f, Xfit, nfit);
        forests[k].push_back(std::move(f));
      }
    }
  }
  // spatial start: phitilde = 0, A = I, rho_k = 0.5
  SpatialState sp;
  sp.phitilde.assign((size_t)K * L, 0.0);
  sp.A.assign((size_t)K * K, 0.0);
  for (int k = 0; k < K; k++) sp.A[(size_t)k * K + k] = 1.0;
  sp.rho.assign(K, 0.5);
  sp.phi.assign((size_t)K * L, 0.0);

  std::vector<double> eta((size_t)n * K);
  for (int k = 0; k < K; k++)
    for (int i = 0; i < n; i++) eta[(size_t)k * n + i] = alpha[k];

  // ---- storage: kept draws are stored per outcome and assembled into the file
  // layout after all chains finish (pbart fills slot 0; copied to the others later).
  int S = (cfg.niter >= cfg.burnin + 1) ? ((cfg.niter - cfg.burnin - 1) / cfg.thin + 1) : 0;
  std::vector<double> pi_hat_sum((size_t)n * K, 0.0);
  std::vector<double> pisum_t((size_t)ntest * K, 0.0);   // test-set posterior mean prob
  const int nlow = K * (K + 1) / 2;
  // [k * S + draw]; pbart keeps S blobs and writes each one K times.
  std::vector<std::vector<uint8_t>> mean_blob((size_t)Kchain * S);
  std::vector<double> alpha_tr((size_t)S * K, 0.0);             // S x K
  std::vector<double> rho_tr, A_tr, phit_tr;                    // spatial traces
  if (cfg.spatial) {
    rho_tr.assign((size_t)S * K, 0.0);
    A_tr.assign((size_t)S * nlow, 0.0);   // ibart/pbart leave the off-diagonals at 0
    phit_tr.assign((size_t)S * K * L, 0.0);
  }

  // n*K == nfit*Kchain, so these work arrays fit both layouts.
  std::vector<double> z((size_t)n * K), omega((size_t)n * K);
  std::vector<double> fsum((size_t)n * K, 0.0);
  std::vector<double> phik(nfit), target(nfit), e((size_t)n * K);
  std::vector<double> Om, Gl;
  std::vector<double> acc_t(ntest);

  double sweep_time_sum = 0.0;
  int sweep_time_count = 0;
  // A-row / loading updates whose positivity rejection loop was exhausted
  int64_t a_reject_exhausted = 0;
  auto fit_t0 = std::chrono::steady_clock::now();

  // ---- one MCMC chain over outcomes [k_lo, k_hi) ----
  // Called once with [0, K) for glm/ubart/sgbart/sgbarteq, once per outcome for
  // ibart (independent: univariate spatial block), and once with [0, 1) over the
  // nfit = n*K stacked rows for pbart. Sweep: (1) augmentation, (2) alpha and mean
  // function, (3) spatial block, (4) refresh eta, (5) store kept draws.
  auto run_chain = [&](int k_lo, int k_hi, bool independent, bool time_sweeps, RNG& rng) {
    int nkept = 0;
    for (int s = 1; s <= cfg.niter; s++) {
      auto t0 = std::chrono::steady_clock::now();

      // (1) augmentation
      if (!cfg.logit) {  // probit: (weighted) Albert-Chib
        for (int k = k_lo; k < k_hi; k++)
          for (int i = 0; i < nfit; i++) {
            size_t idx = (size_t)k * nfit + i;
            double om = cfg.balanced ? bmat[idx] : 1.0;
            omega[idx] = om;
            z[idx] = rprobit_latent(rng, eta[idx], sim.Y[idx], 1.0 / std::sqrt(om));
          }
      } else {  // logit: Polya-Gamma
        for (int k = k_lo; k < k_hi; k++)
          for (int i = 0; i < nfit; i++) {
            size_t idx = (size_t)k * nfit + i;
            double ec = eta[idx];
            if (ec > 30.0) ec = 30.0;
            if (ec < -30.0) ec = -30.0;
            double om = rpg_draw(rng, bmat[idx], ec, pg_tail);
            omega[idx] = om;
            z[idx] = kappamat[idx] / om;
          }
      }

      // (2) intercept + mean block per outcome
      for (int k = k_lo; k < k_hi; k++) {
        const double* zk = &z[(size_t)k * nfit];
        const double* ok = &omega[(size_t)k * nfit];
        for (int i = 0; i < nfit; i++)
          phik[i] = cfg.spatial ? sp.phi[(size_t)k * L + (areafit[i] - 1)] : 0.0;

        // current mean-block fit
        std::vector<double> fs(nfit, 0.0);
        if (cfg.model == M_GLM) {
          fs = linfit[k];
        } else {
          for (const auto& f : forests[k])
            for (int i = 0; i < nfit; i++) fs[i] += f.fit[i];
        }

        // alpha_k | . : conjugate normal, prior N(0, SIGMA_ALPHA^2)
        double sw = 0.0, sr = 0.0;
        for (int i = 0; i < nfit; i++) {
          sw += ok[i];
          sr += ok[i] * (zk[i] - fs[i] - phik[i]);
        }
        double va = 1.0 / (1.0 / (SIGMA_ALPHA * SIGMA_ALPHA) + sw);
        alpha[k] = va * sr + std::sqrt(va) * rng.norm();

        if (cfg.model == M_GLM) {
          // conjugate Gaussian beta | . on W = [X C] (no intercept column)
          for (int i = 0; i < nfit; i++) target[i] = zk[i] - alpha[k] - phik[i];
          const int d = NBETA_GLM;
          std::vector<double> P((size_t)d * d, 0.0), rhs(d, 0.0);
          for (int a = 0; a < d; a++) P[(size_t)a * d + a] = 1.0 / (SIGMA_BETA * SIGMA_BETA);
          for (int i = 0; i < nfit; i++) {
            double w = ok[i];
            double wt = w * target[i];
            for (int a = 0; a < d; a++) {
              double xa = Xfit[(size_t)a * nfit + i];
              rhs[a] += wt * xa;
              double wxa = w * xa;
              for (int b2 = 0; b2 <= a; b2++)
                P[(size_t)a * d + b2] += wxa * Xfit[(size_t)b2 * nfit + i];
            }
          }
          for (int a = 0; a < d; a++)
            for (int b2 = a + 1; b2 < d; b2++) P[(size_t)a * d + b2] = P[(size_t)b2 * d + a];
          if (!chol_lower(P, d)) die("glm: posterior precision not SPD");
          std::vector<double> mu = rhs;
          solve_lower(P, d, mu);
          solve_upperT(P, d, mu);
          std::vector<double> zn(d);
          for (int a = 0; a < d; a++) zn[a] = rng.norm();
          solve_upperT(P, d, zn);
          for (int a = 0; a < d; a++) beta[k][a] = mu[a] + zn[a];
          for (int i = 0; i < nfit; i++) {
            double v = 0.0;
            for (int a = 0; a < d; a++) v += Xfit[(size_t)a * nfit + i] * beta[k][a];
            linfit[k][i] = v;
          }
          fs = linfit[k];
        } else {
          // Bayesian backfitting across ensembles, in header order (classes, int, base)
          std::vector<double> omk(ok, ok + nfit);
          for (auto& f : forests[k]) {
            for (int i = 0; i < nfit; i++) {
              double others = fs[i] - f.fit[i];
              target[i] = zk[i] - alpha[k] - phik[i] - others;
            }
            std::vector<double> others_fit(nfit);
            for (int i = 0; i < nfit; i++) others_fit[i] = fs[i] - f.fit[i];
            forest_update(f, target, omk, MIN_NODE, rng);
            for (int i = 0; i < nfit; i++) fs[i] = others_fit[i] + f.fit[i];
          }
        }
        for (int i = 0; i < nfit; i++) fsum[(size_t)k * nfit + i] = fs[i];
      }

      // (3) spatial block, given the residual e = z - alpha - f
      if (cfg.spatial) {
        for (int k = k_lo; k < k_hi; k++)
          for (int i = 0; i < nfit; i++) {
            size_t idx = (size_t)k * nfit + i;
            e[idx] = z[idx] - alpha[k] - fsum[idx];
          }
        if (independent) {
          // K = 1: one DAGAR field, one rho, one positive scalar loading.  Only
          // column k_lo of omega/e and row k_lo of the state are ever touched.
          const int k = k_lo;
          double* phit_k = &sp.phitilde[(size_t)k * L];
          double& a_k = sp.A[(size_t)k * K + k];
          per_area_sums_one(omega, e, areafit, nfit, k, L, Om, Gl);
          update_field_uni(phit_k, a_k, sp.rho[k], Om, Gl, sim.nb, rng);
          update_loading_uni(a_k, phit_k, Om, Gl, L, rng, a_reject_exhausted);
          for (int l = 0; l < L; l++) sp.phi[(size_t)k * L + l] = a_k * phit_k[l];
          update_rho_uni(sp.rho[k], phit_k, sim.nb, rng);
        } else {
          per_area_sums(omega, e, areafit, nfit, K, L, Om, Gl);
          update_latent_fields(sp, Om, Gl, sim.nb, K, rng);
          update_A(sp, Om, Gl, K, L, rng, a_reject_exhausted);
          recompute_phi(sp, K, L);
          update_rho(sp, sim.nb, K, rng);
        }
      }

      // (4) refresh eta
      for (int k = k_lo; k < k_hi; k++)
        for (int i = 0; i < nfit; i++) {
          double ph = cfg.spatial ? sp.phi[(size_t)k * L + (areafit[i] - 1)] : 0.0;
          eta[(size_t)k * nfit + i] = alpha[k] + fsum[(size_t)k * nfit + i] + ph;
        }

      auto t1 = std::chrono::steady_clock::now();
      if (s > cfg.burnin) {
        // every chain adds its time but only one counts sweeps, so s_per_sweep is
        // the time to advance all K outcomes by one sweep.
        sweep_time_sum += std::chrono::duration<double>(t1 - t0).count();
        if (time_sweeps) sweep_time_count++;
      }

      // (5) store kept draws
      if (s > cfg.burnin && (s - cfg.burnin - 1) % cfg.thin == 0) {
        const int di = (s - cfg.burnin - 1) / cfg.thin;   // kept-draw index, 0-based
        nkept++;
        // mean-structure bytes of this draw, one buffer per outcome
        for (int k = k_lo; k < k_hi; k++) {
          BW mb;
          if (cfg.model == M_GLM) {
            for (int a = 0; a < NBETA_GLM; a++) mb.f64v(beta[k][a]);
          } else {
            for (const auto& f : forests[k])
              for (const auto& t : f.trees) serialize_tree(mb, t);
          }
          mean_blob[(size_t)k * S + di] = std::move(mb.buf);
        }
        for (int k = k_lo; k < k_hi; k++)
          for (int i = 0; i < nfit; i++) {
            size_t t = (size_t)k * nfit + i;
            pi_hat_sum[t] += inv_link(eta[t], cfg.logit);
          }

        // parameter traces (also the source of the on-disk scalar draws)
        for (int k = k_lo; k < k_hi; k++) alpha_tr[(size_t)di * K + k] = alpha[k];
        if (cfg.spatial) {
          for (int k = k_lo; k < k_hi; k++)
            for (int l = 0; l < L; l++)
              phit_tr[(size_t)di * K * L + (size_t)k * L + l] = sp.phitilde[(size_t)k * L + l];
          for (int k = k_lo; k < k_hi; k++)
            for (int j = 0; j <= k; j++)
              A_tr[(size_t)di * nlow + k * (k + 1) / 2 + j] = sp.A[(size_t)k * K + j];
          for (int k = k_lo; k < k_hi; k++) rho_tr[(size_t)di * K + k] = sp.rho[k];
        }

        // test-set predicted probability for this kept draw
        for (int k = k_lo; k < k_hi; k++) {
          std::fill(acc_t.begin(), acc_t.end(), alpha[k]);
          if (cfg.model == M_GLM) {
            for (int i = 0; i < ntest; i++) {
              double v = 0.0;
              const double* xr = &XtR[(size_t)i * NCOL_ALL];
              for (int a = 0; a < NBETA_GLM; a++) v += beta[k][a] * xr[a];
              acc_t[i] += v;
            }
          } else {
            for (const auto& f : forests[k])
              for (const auto& t : f.trees)
                for (int i = 0; i < ntest; i++)
                  acc_t[i] += tree_eval_point(t, &XtR[(size_t)i * NCOL_ALL], f.cols);
          }
          if (cfg.spatial)
            for (int i = 0; i < ntest; i++)
              acc_t[i] += sp.phi[(size_t)k * L + (sim.areat[i] - 1)];
          for (int i = 0; i < ntest; i++)
            pisum_t[(size_t)k * ntest + i] += inv_link(acc_t[i], cfg.logit);
        }
      }
    }
    if (nkept != S) die("internal: kept-draw count mismatch");
  };  // run_chain

  // ---- run the chain(s): ibart runs K separate chains, outcome k seeded with
  // fit_seed + 1000003 (k + 1); every other model runs one chain seeded with fit_seed.
  if (cfg.model == M_IBART) {
    for (int k = 0; k < K; k++) {
      RNG rng_k(static_cast<uint64_t>(fit_seed + 1000003LL * (k + 1)));
      run_chain(k, k + 1, /*independent=*/true, /*time_sweeps=*/k == 0, rng_k);
    }
  } else {
    RNG rng(static_cast<uint64_t>(fit_seed));
    run_chain(0, Kchain, /*independent=*/pooled, /*time_sweeps=*/true, rng);
  }

  // ---- pbart: copy the pooled fit into all K outcome slots, so the file and the
  // CSVs use the ordinary K-outcome layout. A's off-diagonals stay 0; the mean
  // blobs are written K times during assembly rather than copied here.
  if (pooled) {
    for (int s = 0; s < S; s++) {
      for (int k = 1; k < K; k++) alpha_tr[(size_t)s * K + k] = alpha_tr[(size_t)s * K];
      if (cfg.spatial) {
        for (int k = 1; k < K; k++) {
          rho_tr[(size_t)s * K + k] = rho_tr[(size_t)s * K];
          A_tr[(size_t)s * nlow + k * (k + 1) / 2 + k] = A_tr[(size_t)s * nlow];
          for (int l = 0; l < L; l++)
            phit_tr[(size_t)s * K * L + (size_t)k * L + l] =
                phit_tr[(size_t)s * K * L + l];
        }
      }
    }
    // test-set predictions: one pooled pi per test subject, repeated across j.
    for (int k = 1; k < K; k++)
      std::copy(pisum_t.begin(), pisum_t.begin() + ntest,
                pisum_t.begin() + (size_t)k * ntest);
    // pi_hat_sum already covers all n*K stacked rows.
  }

  auto fit_t1 = std::chrono::steady_clock::now();
  double runtime = std::chrono::duration<double>(fit_t1 - fit_t0).count();

  // ---- assemble the draw stream (same layout for every model) ----
  BW draws;
  {
    size_t nb = 0;
    for (const auto& mb : mean_blob) nb += mb.size();
    if (pooled) nb *= (size_t)K;   // pbart's one blob is written K times
    nb += (size_t)S * 8 * (K + (cfg.spatial ? (size_t)K * L + nlow + K : 0));
    draws.buf.reserve(nb);
  }
  for (int s = 0; s < S; s++) {
    for (int k = 0; k < K; k++) draws.f64v(alpha_tr[(size_t)s * K + k]);
    for (int k = 0; k < K; k++) {
      // pbart's single blob goes into every outcome slot; released after the last copy.
      std::vector<uint8_t>& mb = mean_blob[(size_t)(pooled ? 0 : k) * S + s];
      if (!mb.empty()) draws.raw(mb.data(), mb.size());
      if (!pooled || k == K - 1)
        std::vector<uint8_t>().swap(mb);   // release this draw's bytes
    }
    if (cfg.spatial) {
      for (int k = 0; k < K; k++)
        for (int l = 0; l < L; l++)
          draws.f64v(phit_tr[(size_t)s * K * L + (size_t)k * L + l]);
      for (int k = 0; k < K; k++)
        for (int j = 0; j <= k; j++)
          draws.f64v(A_tr[(size_t)s * nlow + k * (k + 1) / 2 + j]);
      for (int k = 0; k < K; k++) draws.f64v(rho_tr[(size_t)s * K + k]);
    }
  }

  // ---- train_pi_cor: correlation of posterior-mean and true training pi ----
  std::vector<double> pi_hat(pi_hat_sum);
  for (auto& v : pi_hat) v /= std::max(1, S);   // every chain kept exactly S draws
  double cor = pearson_cor(sim.pi, pi_hat);

  // ---- fit-file header. Layout (little-endian; strings are u32 length + bytes;
  // ids 1-based): magic "S32B", version 2; model, link, weight, spatial, dgm; K, L,
  // n, ntest, p, q, G; niter, burnin, thin, S; data_seed, fit_seed; method_index,
  // rep; prior and sampler constants; ensemble specs (name, ntree, tau2, cols, groups); nbeta;
  // area and category labels; prevalence, w1, w0; runtime; DGM truth (alpha, rho,
  // A, phitilde, phi); test set (area, Y, pi, X, C; col-major). Then S draws, each:
  // alpha[K]; per outcome the glm beta or every tree (nnode, then var, cut, left,
  // right, mu, depth); if spatial, phitilde[K x L], lower triangle of A, rho[K].
  const std::string mstr = model_name(cfg.model);
  const std::string lstr = cfg.logit ? "logit" : "probit";
  const std::string wstr = cfg.balanced ? "balanced" : "none";
  const std::string sstr = cfg.spatial ? "on" : "off";

  BW hdr;
  hdr.raw("S32B", 4);
  hdr.u32v(2);   // file version
  hdr.str(mstr); hdr.str(lstr); hdr.str(wstr); hdr.str(sstr); hdr.str(DGM_NAME);
  hdr.u32v(K); hdr.u32v(L); hdr.u32v(n); hdr.u32v(ntest);
  hdr.u32v(P_EXPO); hdr.u32v(Q_CONF); hdr.u32v(G_GROUPS);
  hdr.u32v(cfg.niter); hdr.u32v(cfg.burnin); hdr.u32v(cfg.thin); hdr.u32v(S);
  hdr.i64v(data_seed); hdr.i64v(fit_seed);
  hdr.u32v(midx);
  hdr.u32v(static_cast<uint32_t>(cfg.rep));
  hdr.f64v(SIGMA_ALPHA); hdr.f64v(SIGMA_A); hdr.f64v(SIGMA_BETA); hdr.f64v(RHO_STEP);
  hdr.f64v(GAMMA_); hdr.f64v(BETA_IN); hdr.f64v(BETA_MIX);
  hdr.u32v(MIN_NODE); hdr.u32v(PG_TRUNC);
  hdr.u32v(static_cast<uint32_t>(specs.size()));
  for (const auto& es : specs) {
    hdr.str(es.name);
    hdr.u32v(es.ntree);
    hdr.f64v(es.tau2);
    hdr.u32v(static_cast<uint32_t>(es.cols.size()));
    for (int cix : es.cols) hdr.i32v(cix);
    for (int vg : es.var_group) hdr.i32v(vg);
  }
  hdr.u32v(cfg.model == M_GLM ? NBETA_GLM : 0);
  for (int l = 0; l < L; l++) hdr.str(sim.county[l]);
  for (int k = 0; k < K; k++) hdr.str(sim.category[k]);
  for (int k = 0; k < K; k++) hdr.f64v(prev[k]);
  for (int k = 0; k < K; k++) hdr.f64v(w1[k]);
  for (int k = 0; k < K; k++) hdr.f64v(w0[k]);
  hdr.f64v(runtime);
  for (int k = 0; k < K; k++) hdr.f64v(sim.alpha_true[k]);
  for (int k = 0; k < K; k++) hdr.f64v(sim.rho_true[k]);
  for (size_t t = 0; t < sim.A_true.size(); t++) hdr.f64v(sim.A_true[t]);
  for (size_t t = 0; t < sim.phitilde_true.size(); t++) hdr.f64v(sim.phitilde_true[t]);
  for (size_t t = 0; t < sim.phi_true.size(); t++) hdr.f64v(sim.phi_true[t]);
  for (int i = 0; i < ntest; i++) hdr.i32v(sim.areat[i]);
  for (size_t t = 0; t < sim.Yt.size(); t++) hdr.u8v(sim.Yt[t]);
  for (size_t t = 0; t < sim.pit.size(); t++) hdr.f64v(sim.pit[t]);
  for (size_t t = 0; t < sim.Xt.size(); t++) hdr.f64v(sim.Xt[t]);
  for (size_t t = 0; t < sim.Ct.size(); t++) hdr.f64v(sim.Ct[t]);

  // ---- write file ----
  char repbuf[16], knbuf[32];
  std::snprintf(repbuf, sizeof(repbuf), "rep%02d", cfg.rep);
  std::snprintf(knbuf, sizeof(knbuf), "K%d_n%d", K, cfg.n);
  std::filesystem::path dir = std::filesystem::path(cfg.outdir) / "fits" / knbuf / repbuf;
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) die("cannot create output directory: " + dir.string());
  const std::string stem = mstr + "_" + lstr + "_" + wstr + "_" + sstr;
  std::filesystem::path fpath = dir / (stem + ".bin");
  {
    std::ofstream out(fpath, std::ios::binary | std::ios::trunc);
    if (!out) die("cannot open output file: " + fpath.string());
    out.write(reinterpret_cast<const char*>(hdr.buf.data()), hdr.buf.size());
    out.write(reinterpret_cast<const char*>(draws.buf.data()), draws.buf.size());
    if (!out) die("write failed: " + fpath.string());
  }
  uint64_t file_bytes = hdr.buf.size() + draws.buf.size();

  // ---- in-run test-set summaries: metrics, calib, roc, params and runtime CSVs ----
  if (S > 0) {
    std::vector<double> pihat_t(pisum_t);
    for (auto& v : pihat_t) v /= S;

    std::filesystem::path sdir = std::filesystem::path(cfg.outdir) / "summary" / knbuf / repbuf;
    std::filesystem::create_directories(sdir, ec);
    if (ec) die("cannot create summary directory: " + sdir.string());

    const std::string method = stem;
    // shared row prefix: rep,K,n,model,link,weight,spatial,method
    std::string pfx = std::to_string(cfg.rep) + "," + std::to_string(K) + "," +
                      std::to_string(cfg.n) + "," + mstr + "," + lstr + "," + wstr + "," +
                      sstr + "," + method;
    // every summary row ends with the dgm name
    const std::string sfx = "," + DGM_NAME;

    // ---- metrics + calib + roc ----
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
      // full per-outcome vectors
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
        int np = static_cast<int>(ph2.size());
        int npos = 0;
        for (uint8_t v : yy2) npos += v;
        double prv = np > 0 ? static_cast<double>(npos) / np : NAN;
        double rm = rmse_of(ph2, pt2), ma = mae_of(ph2, pt2);
        double bi = 0.0;
        for (int i = 0; i < np; i++) bi += ph2[i] - pt2[i];
        bi = np > 0 ? bi / np : NAN;
        double br = brier_of(ph2, yy2), ll = logloss_of(ph2, yy2);
        double cpi = cor_or_na(ph2, pt2);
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
      // calibration bins (10 bins over predicted probability)
      const int nb = 10;
      std::vector<double> binsum(nb, 0.0), biny(nb, 0.0);
      std::vector<int> binc(nb, 0);
      for (int i = 0; i < ntest; i++) {
        int b = static_cast<int>(std::floor(ph[i] * nb)) + 1;
        if (b < 1) b = 1;
        if (b > nb) b = nb;
        binsum[b - 1] += ph[i];
        biny[b - 1] += yy[i];
        binc[b - 1]++;
      }
      for (int b = 0; b < nb; b++)
        if (binc[b] > 0)
          fcal << pfx << ',' << cat << ',' << (k + 1) << ',' << (b + 1) << ','
               << g6(binsum[b] / binc[b]) << ',' << g6(biny[b] / binc[b]) << ','
               << binc[b] << sfx << '\n';
      // per outcome x county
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

    // ---- params (recovery of alpha / rho / A / phi) ----
    std::ofstream fpar(sdir / (stem + ".params.csv"));
    if (!fpar) die("cannot open params CSV in " + sdir.string());
    fpar << "rep,K,n,model,link,weight,spatial,method,param,outcome,index,category,"
            "truth,mean,sd,q025,q975,covered,err,dgm\n";
    auto prow = [&](const char* param, int k1, int idx, double truth,
                    const std::vector<double>& dv) {
      PostSum s = post_sum(dv);
      std::string cov = "NA", err = "NA";
      if (std::isfinite(truth) && std::isfinite(s.q025)) {
        cov = (truth >= s.q025 && truth <= s.q975) ? "1" : "0";
        err = g6(s.mean - truth);
      }
      fpar << pfx << ',' << param << ',' << k1 << ',' << idx << ','
           << sim.category[k1 - 1] << ',' << g6(truth) << ',' << g6(s.mean) << ','
           << g6(s.sd) << ',' << g6(s.q025) << ',' << g6(s.q975) << ','
           << cov << ',' << err << sfx << '\n';
    };
    for (int k = 0; k < K; k++) {
      std::vector<double> dv(S);
      for (int s = 0; s < S; s++) dv[s] = alpha_tr[(size_t)s * K + k];
      prow("alpha", k + 1, 0, sim.alpha_true[k], dv);
    }
    if (cfg.spatial) {
      for (int k = 0; k < K; k++) {
        std::vector<double> dv(S);
        for (int s = 0; s < S; s++) dv[s] = rho_tr[(size_t)s * K + k];
        prow("rho", k + 1, 0, sim.rho_true[k], dv);
      }
      {
        // ibart and pbart have no off-diagonal A parameters (fixed at 0), so those
        // rows are reported with truth / covered / err = NA; the diagonal is scored.
        const bool a_offdiag_na = (cfg.model == M_IBART || cfg.model == M_PBART);
        int pos = 0;
        for (int k = 0; k < K; k++)
          for (int j = 0; j <= k; j++, pos++) {
            std::vector<double> dv(S);
            for (int s = 0; s < S; s++) dv[s] = A_tr[(size_t)s * nlow + pos];
            const double atruth = (a_offdiag_na && j != k)
                                      ? NAN
                                      : sim.A_true[(size_t)k * K + j];
            prow("A", k + 1, j + 1, atruth, dv);
          }
      }
      // per-draw phi = A phitilde, its row mean, alpha_adj, and phic
      std::vector<double> Afull((size_t)K * K, 0.0);
      std::vector<std::vector<double>> phi_raw((size_t)K * L), phi_c((size_t)K * L);
      std::vector<std::vector<double>> alpha_adj(K);
      for (auto& v : phi_raw) v.reserve(S);
      for (auto& v : phi_c) v.reserve(S);
      for (auto& v : alpha_adj) v.reserve(S);
      for (int s = 0; s < S; s++) {
        std::fill(Afull.begin(), Afull.end(), 0.0);
        int pos = 0;
        for (int k = 0; k < K; k++)
          for (int j = 0; j <= k; j++, pos++) Afull[(size_t)k * K + j] = A_tr[(size_t)s * nlow + pos];
        for (int k = 0; k < K; k++) {
          double rm = 0.0;
          std::vector<double> row(L);
          for (int l = 0; l < L; l++) {
            double v = 0.0;
            for (int j = 0; j <= k; j++)
              v += Afull[(size_t)k * K + j] * phit_tr[(size_t)s * K * L + (size_t)j * L + l];
            row[l] = v;
            rm += v;
          }
          rm /= L;
          alpha_adj[k].push_back(alpha_tr[(size_t)s * K + k] + rm);
          for (int l = 0; l < L; l++) {
            phi_raw[(size_t)k * L + l].push_back(row[l]);
            phi_c[(size_t)k * L + l].push_back(row[l] - rm);
          }
        }
      }
      // Only the row-centred field enters eta in the DGM, and the level of phi is
      // confounded with alpha, so phi rows carry no truth (NA). The identified
      // alpha_adj = alpha + rowmean(phi) and phic = phi - rowmean(phi) are scored
      // against alpha_true and the centred true field.
      for (int k = 0; k < K; k++) {
        prow("alpha_adj", k + 1, 0, sim.alpha_true[k], alpha_adj[k]);
        for (int l = 0; l < L; l++) {
          prow("phi", k + 1, l + 1, NAN, phi_raw[(size_t)k * L + l]);
          prow("phic", k + 1, l + 1, sim.phi_true[(size_t)k * L + l], phi_c[(size_t)k * L + l]);
        }
      }
    }
    if (!fpar) die("params CSV write failed in " + sdir.string());

    // ---- runtime ----
    double sps = sweep_time_count > 0 ? sweep_time_sum / sweep_time_count : 0.0;
    std::ofstream frt(sdir / (stem + ".runtime.csv"));
    if (!frt) die("cannot open runtime CSV in " + sdir.string());
    // a_reject_exhausted: exhausted A-row / loading rejections (0 in a healthy fit).
    frt << "rep,K,n,model,link,weight,spatial,method,runtime_seconds,s_per_sweep,"
           "train_pi_cor,a_reject_exhausted,dgm\n";
    frt << pfx << ',' << g6(runtime) << ',' << g6(sps) << ',' << g6(cor) << ','
        << a_reject_exhausted << sfx << '\n';
    if (!frt) die("runtime CSV write failed in " + sdir.string());
  }

  // ---- .done sentinel, written last: it records the run settings so that a
  // resumed grid can detect fits made with different settings.
  {
    std::filesystem::path dpath = dir / (stem + ".done");
    std::ofstream dn(dpath, std::ios::trunc);
    if (!dn) die("cannot write .done sentinel: " + dpath.string());
    dn << "study32 fit sentinel v1\n"
       << "niter " << cfg.niter << '\n'
       << "burnin " << cfg.burnin << '\n'
       << "thin " << cfg.thin << '\n'
       << "ntest " << cfg.ntest << '\n'
       << "S " << S << '\n'
       << "K " << K << '\n'
       << "n " << cfg.n << '\n'
       << "rep " << cfg.rep << '\n'
       << "method " << stem << '\n'
       << "method_index " << midx << '\n'
       << "dgm " << DGM_NAME << '\n'
       << "data_seed " << data_seed << '\n'
       << "fit_seed " << fit_seed << '\n'
       << "a_reject_exhausted " << a_reject_exhausted << '\n';
    if (!dn) die(".done sentinel write failed: " + dpath.string());
  }

  // ---- report ----
  std::printf("WROTE %s\n", fpath.string().c_str());
  std::printf("PREVALENCE");
  for (int k = 0; k < K; k++) std::printf(" k%d=%.4f", k + 1, prev[k]);
  std::printf("\n");
  double sps = sweep_time_count > 0 ? sweep_time_sum / sweep_time_count : 0.0;
  std::printf("PILOT s_per_sweep=%.6f peak_note=na file_bytes=%llu train_pi_cor=%.4f\n",
              sps, static_cast<unsigned long long>(file_bytes), cor);
  // Warn if any A-row / loading update exhausted its rejection loop.
  if (a_reject_exhausted > 0)
    std::fprintf(stderr,
                 "study32: WARNING a_reject_exhausted=%lld - %lld A-row/loading "
                 "update(s) exhausted the 50-try A_kk>0 rejection and kept the "
                 "previous value (%s K=%d n=%d rep=%d; see runtime.csv)\n",
                 (long long)a_reject_exhausted, (long long)a_reject_exhausted,
                 stem.c_str(), K, cfg.n, cfg.rep);
}

// ===== Reading fit files (predict / summarize / pdp) =====

struct FitHeader {
  std::string model, link, weight, spatial, dgm;
  uint32_t K = 0, L = 0, n = 0, ntest = 0, p = 0, q = 0, G = 0;
  uint32_t niter = 0, burnin = 0, thin = 0, S = 0;
  int64_t data_seed = 0, fit_seed = 0;
  uint32_t method_index = 0, rep = 0;
  double sigma_alpha = 0, sigma_A = 0, sigma_beta = 0, rho_step = 0;
  double gamma_ = 0, beta_in = 0, beta_mix = 0;
  uint32_t min_node = 0, pg_trunc = 0;
  std::vector<EnsSpec> ensembles;
  uint32_t nbeta = 0;
  std::vector<std::string> county, category;
  std::vector<double> prevalence, w1, w0;
  double runtime = 0;
};

// DGM truth + test data stored after the scalar header (optional capture).
struct FitTail {
  std::vector<double> alpha_true, rho_true, A_true, phitilde_true, phi_true;
  std::vector<int> area_test;
  std::vector<uint8_t> Ytest;
  std::vector<double> pi_test, Xtest, Ctest;
};

// Parse the fit-file header; optionally capture the stored truth and test set.
static FitHeader parse_header(BR& r, FitTail* tail = nullptr) {
  FitHeader h;
  char magic[4];
  r.need(4);
  std::memcpy(magic, r.p, 4); r.p += 4;
  if (std::memcmp(magic, "S32B", 4) != 0) die("not a study32 fit file (bad magic)");
  uint32_t ver = r.u32v();
  if (ver != 1 && ver != 2) die("unsupported fit-file version");
  h.model = r.str(); h.link = r.str(); h.weight = r.str(); h.spatial = r.str();
  // A version-1 header has no dgm field; it is read as graded.
  h.dgm = (ver >= 2) ? r.str() : std::string("graded");
  // Install the fit's DGM before anything reads the design globals.
  set_dgm(h.dgm);
  h.K = r.u32v(); h.L = r.u32v(); h.n = r.u32v(); h.ntest = r.u32v();
  h.p = r.u32v(); h.q = r.u32v(); h.G = r.u32v();
  if ((int)h.p != P_EXPO || (int)h.q != Q_CONF || (int)h.G != G_GROUPS)
    die("fit file's p/q/G disagree with its dgm '" + h.dgm + "'");
  h.niter = r.u32v(); h.burnin = r.u32v(); h.thin = r.u32v(); h.S = r.u32v();
  h.data_seed = r.i64v(); h.fit_seed = r.i64v();
  h.method_index = r.u32v();
  h.rep = r.u32v();
  h.sigma_alpha = r.f64v(); h.sigma_A = r.f64v(); h.sigma_beta = r.f64v(); h.rho_step = r.f64v();
  h.gamma_ = r.f64v(); h.beta_in = r.f64v(); h.beta_mix = r.f64v();
  h.min_node = r.u32v(); h.pg_trunc = r.u32v();
  uint32_t nens = r.u32v();
  for (uint32_t e2 = 0; e2 < nens; e2++) {
    EnsSpec es;
    es.name = r.str();
    es.ntree = static_cast<int>(r.u32v());
    es.tau2 = r.f64v();
    uint32_t nc = r.u32v();
    es.cols.resize(nc); es.var_group.resize(nc);
    for (uint32_t j = 0; j < nc; j++) es.cols[j] = r.i32v();
    for (uint32_t j = 0; j < nc; j++) es.var_group[j] = r.i32v();
    h.ensembles.push_back(std::move(es));
  }
  h.nbeta = r.u32v();
  for (uint32_t l = 0; l < h.L; l++) h.county.push_back(r.str());
  for (uint32_t k = 0; k < h.K; k++) h.category.push_back(r.str());
  h.prevalence.resize(h.K); h.w1.resize(h.K); h.w0.resize(h.K);
  for (uint32_t k = 0; k < h.K; k++) h.prevalence[k] = r.f64v();
  for (uint32_t k = 0; k < h.K; k++) h.w1[k] = r.f64v();
  for (uint32_t k = 0; k < h.K; k++) h.w0[k] = r.f64v();
  h.runtime = r.f64v();
  const size_t K = h.K, L = h.L, ntest = h.ntest;
  if (tail) {
    tail->alpha_true.resize(K);
    for (size_t k = 0; k < K; k++) tail->alpha_true[k] = r.f64v();
    tail->rho_true.resize(K);
    for (size_t k = 0; k < K; k++) tail->rho_true[k] = r.f64v();
    tail->A_true.resize(K * K);
    for (size_t t = 0; t < K * K; t++) tail->A_true[t] = r.f64v();
    tail->phitilde_true.resize(K * L);
    for (size_t t = 0; t < K * L; t++) tail->phitilde_true[t] = r.f64v();
    tail->phi_true.resize(K * L);
    for (size_t t = 0; t < K * L; t++) tail->phi_true[t] = r.f64v();
    tail->area_test.resize(ntest);
    for (size_t i = 0; i < ntest; i++) tail->area_test[i] = r.i32v();
    tail->Ytest.resize(ntest * K);
    for (size_t t = 0; t < ntest * K; t++) tail->Ytest[t] = r.u8v();
    tail->pi_test.resize(ntest * K);
    for (size_t t = 0; t < ntest * K; t++) tail->pi_test[t] = r.f64v();
    tail->Xtest.resize(ntest * h.p);
    for (size_t t = 0; t < ntest * h.p; t++) tail->Xtest[t] = r.f64v();
    tail->Ctest.resize(ntest * h.q);
    for (size_t t = 0; t < ntest * h.q; t++) tail->Ctest[t] = r.f64v();
  } else {
    size_t skip_f64 = K + K + K * K + 2 * K * L;
    r.need(skip_f64 * 8); r.p += skip_f64 * 8;
    r.need(ntest * 4); r.p += ntest * 4;                 // area_test
    r.need(ntest * K); r.p += ntest * K;                 // Ytest
    size_t f64_tail = ntest * K + ntest * h.p + ntest * h.q;
    r.need(f64_tail * 8); r.p += f64_tail * 8;
  }
  return h;
}

// Read one serialized tree (inverse of serialize_tree).
static Tree parse_tree(BR& r) {
  Tree t;
  uint32_t nn = r.u32v();
  if (nn == 0 || nn > 100000u) die("fit file: implausible tree size");
  t.var.resize(nn); t.cut.resize(nn); t.left.resize(nn); t.right.resize(nn);
  t.mu.resize(nn); t.depth.resize(nn);
  for (uint32_t i = 0; i < nn; i++) { int v = r.i32v(); t.var[i] = v == 0 ? -1 : v - 1; }
  for (uint32_t i = 0; i < nn; i++) t.cut[i] = r.f64v();
  for (uint32_t i = 0; i < nn; i++) { int v = r.i32v(); t.left[i] = v == 0 ? -1 : v - 1; }
  for (uint32_t i = 0; i < nn; i++) { int v = r.i32v(); t.right[i] = v == 0 ? -1 : v - 1; }
  for (uint32_t i = 0; i < nn; i++) t.mu[i] = r.f64v();
  for (uint32_t i = 0; i < nn; i++) t.depth[i] = r.i32v();
  return t;
}

// Advance past one serialized tree without materialising it.
static void skip_tree(BR& r) {
  uint32_t nn = r.u32v();
  if (nn == 0 || nn > 100000u) die("fit file: implausible tree size");
  size_t nb = (size_t)nn * (4 + 8 + 4 + 4 + 8 + 4);  // var,cut,left,right,mu,depth
  r.need(nb);
  r.p += nb;
}

static std::vector<uint8_t> read_whole_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) die("cannot open fit file: " + path);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
}

// ===== predict: posterior mean and 95% interval of one component at given points =====

// Points CSV: NCOL_ALL numeric columns (x1..xP, c1, c2), optional header row.
static std::vector<std::vector<double>> read_points_csv(const std::string& path) {
  std::ifstream in(path);
  if (!in) die("cannot open points file: " + path);
  std::vector<std::vector<double>> pts;
  std::string line;
  bool first = true;
  while (std::getline(in, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty()) continue;
    std::vector<std::string> toks;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) toks.push_back(tok);
    std::vector<double> row;
    bool numeric = true;
    for (auto& s : toks) {
      char* endp = nullptr;
      const char* cs = s.c_str();
      double v = std::strtod(cs, &endp);
      while (endp && *endp == ' ') endp++;
      if (endp == cs || (endp && *endp != '\0')) { numeric = false; break; }
      row.push_back(v);
    }
    if (!numeric) {
      if (first) { first = false; continue; }  // header row
      die("points CSV: non-numeric row");
    }
    first = false;
    if ((int)row.size() != NCOL_ALL)
      die("points CSV: expected " + std::to_string(NCOL_ALL) + " columns (x1..x" +
          std::to_string(P_EXPO) + ",c1,c2) for this fit's dgm");
    pts.push_back(row);
  }
  if (pts.empty()) die("points CSV: no data rows");
  return pts;
}

static void run_predict(const std::string& fitfile, const std::string& ptsfile,
                        int county, const std::string& component, const std::string& outfile) {
  std::vector<uint8_t> data = read_whole_file(fitfile);
  BR r(data.data(), data.size());
  FitHeader h = parse_header(r);

  const int K = h.K, L = h.L;
  const bool spatial_on = (h.spatial == "on");
  const bool logit = (h.link == "logit");
  if (county < 1 || county > L) die("--county must be in 1.." + std::to_string(L));

  // component: an ensemble (g1..gG, int, base, all), linear (glm), spatial, eta or pi
  enum CompKind { C_ENSEMBLE, C_LINEAR, C_SPATIAL, C_ETA, C_PI };
  CompKind kind;
  int ens_idx = -1;
  auto find_ens = [&](const std::string& nm) {
    for (size_t e2 = 0; e2 < h.ensembles.size(); e2++)
      if (h.ensembles[e2].name == nm) return static_cast<int>(e2);
    return -1;
  };
  std::string ens_name;
  // g1..gG (G = 12 under highdim, so accept two digits)
  if (component.size() >= 2 && component[0] == 'g' &&
      component.find_first_not_of("0123456789", 1) == std::string::npos) {
    int gi = std::atoi(component.c_str() + 1);
    if (gi >= 1 && gi <= G_GROUPS) ens_name = "group" + std::to_string(gi);
  }
  if (ens_name.empty() &&
      (component == "int" || component == "base" || component == "all"))
    ens_name = component;

  if (!ens_name.empty()) {
    if (h.model == "glm") die("component '" + component + "' not applicable to glm fits");
    if ((h.model == "ubart" || h.model == "ibart" || h.model == "pbart") &&
        component != "all")
      die(h.model + " fits support components {all,spatial,eta,pi} only");
    if ((h.model == "sgbart" || h.model == "sgbarteq") && component == "all")
      die(h.model + " fits support components {g1..g" + std::to_string(G_GROUPS) +
          ",int,base,spatial,eta,pi}");
    ens_idx = find_ens(ens_name);
    if (ens_idx < 0) die("ensemble '" + ens_name + "' not found in fit file");
    kind = C_ENSEMBLE;
  } else if (component == "linear") {
    if (h.model != "glm") die("component 'linear' applies to glm fits only");
    kind = C_LINEAR;
  } else if (component == "spatial") {
    if (!spatial_on) die("fit has spatial=off; no spatial component");
    kind = C_SPATIAL;
  } else if (component == "eta") kind = C_ETA;
  else if (component == "pi") kind = C_PI;
  else die("unknown component '" + component + "'");

  std::vector<std::vector<double>> pts = read_points_csv(ptsfile);
  int m = static_cast<int>(pts.size());

  // values[s][pt*K + k]
  std::vector<std::vector<double>> vals(h.S, std::vector<double>((size_t)m * K, 0.0));

  for (uint32_t s = 0; s < h.S; s++) {
    std::vector<double> alpha(K);
    for (int k = 0; k < K; k++) alpha[k] = r.f64v();
    std::vector<std::vector<double>> beta;                     // glm
    std::vector<std::vector<std::vector<Tree>>> trees;         // [k][ens][tree]
    if (h.model == "glm") {
      beta.assign(K, std::vector<double>(h.nbeta));
      for (int k = 0; k < K; k++)
        for (uint32_t a = 0; a < h.nbeta; a++) beta[k][a] = r.f64v();
    } else {
      trees.resize(K);
      for (int k = 0; k < K; k++) {
        trees[k].resize(h.ensembles.size());
        for (size_t e2 = 0; e2 < h.ensembles.size(); e2++) {
          trees[k][e2].reserve(h.ensembles[e2].ntree);
          for (int t = 0; t < h.ensembles[e2].ntree; t++)
            trees[k][e2].push_back(parse_tree(r));
        }
      }
    }
    std::vector<double> phitilde, Alow, rho;
    if (spatial_on) {
      phitilde.resize((size_t)K * L);
      for (size_t t = 0; t < phitilde.size(); t++) phitilde[t] = r.f64v();
      Alow.resize((size_t)K * (K + 1) / 2);
      for (size_t t = 0; t < Alow.size(); t++) Alow[t] = r.f64v();
      rho.resize(K);
      for (int k = 0; k < K; k++) rho[k] = r.f64v();
    }
    // spatial term phi[k, county] = sum_{j<=k} A[k,j] phitilde[j, county]
    std::vector<double> phi_c(K, 0.0);
    if (spatial_on) {
      size_t pos = 0;
      for (int k = 0; k < K; k++)
        for (int j = 0; j <= k; j++, pos++)
          phi_c[k] += Alow[pos] * phitilde[(size_t)j * L + (county - 1)];
    }

    for (int ptt = 0; ptt < m; ptt++) {
      const double* xall = pts[ptt].data();
      for (int k = 0; k < K; k++) {
        double v = 0.0;
        switch (kind) {
          case C_ENSEMBLE: {
            const auto& es = h.ensembles[ens_idx];
            for (const auto& t : trees[k][ens_idx]) v += tree_eval_point(t, xall, es.cols);
            break;
          }
          case C_LINEAR: {
            for (uint32_t a = 0; a < h.nbeta; a++) v += beta[k][a] * xall[a];
            break;
          }
          case C_SPATIAL:
            v = phi_c[k];
            break;
          case C_ETA:
          case C_PI: {
            v = alpha[k];
            if (h.model == "glm") {
              for (uint32_t a = 0; a < h.nbeta; a++) v += beta[k][a] * xall[a];
            } else {
              for (size_t e2 = 0; e2 < h.ensembles.size(); e2++)
                for (const auto& t : trees[k][e2])
                  v += tree_eval_point(t, xall, h.ensembles[e2].cols);
            }
            if (spatial_on) v += phi_c[k];
            if (kind == C_PI) v = inv_link(v, logit);
            break;
          }
        }
        vals[s][(size_t)ptt * K + k] = v;
      }
    }
  }

  // posterior mean and central 95% interval per point x outcome
  std::ofstream out(outfile);
  if (!out) die("cannot open output file: " + outfile);
  out << "point,outcome,mean,lo95,hi95\n";
  std::vector<double> dv(h.S);
  char buf[160];
  for (int ptt = 0; ptt < m; ptt++) {
    for (int k = 0; k < K; k++) {
      double mean = 0.0;
      for (uint32_t s = 0; s < h.S; s++) {
        dv[s] = vals[s][(size_t)ptt * K + k];
        mean += dv[s];
      }
      mean /= h.S;
      std::sort(dv.begin(), dv.end());
      double lo = quantile7(dv, 0.025), hi = quantile7(dv, 0.975);
      std::snprintf(buf, sizeof(buf), "%d,%d,%.8g,%.8g,%.8g\n", ptt + 1, k + 1, mean, lo, hi);
      out << buf;
    }
  }
  if (!out) die("write failed: " + outfile);
}

// ===== summarize: posterior summaries of alpha, rho, A, A A' and phi =====

// One CSV row: mean, sd and 2.5% / 97.5% quantiles of a draw vector.
static void write_stat_row(std::ofstream& out, const char* param, int outcome, int index,
                           std::vector<double>& v) {
  size_t S = v.size();
  double mean = 0.0;
  for (double x : v) mean += x;
  mean /= S;
  double sd = 0.0;
  if (S > 1) {
    for (double x : v) sd += (x - mean) * (x - mean);
    sd = std::sqrt(sd / (S - 1));
  }
  std::sort(v.begin(), v.end());
  double q025 = quantile7(v, 0.025), q975 = quantile7(v, 0.975);
  char buf[200];
  std::snprintf(buf, sizeof(buf), "%s,%d,%d,%.8g,%.8g,%.8g,%.8g\n",
                param, outcome, index, mean, sd, q025, q975);
  out << buf;
}

static void run_summarize(const std::string& fitfile, const std::string& outfile) {
  std::vector<uint8_t> data = read_whole_file(fitfile);
  BR r(data.data(), data.size());
  FitHeader h = parse_header(r);

  const int K = h.K, L = h.L;
  const bool spatial_on = (h.spatial == "on");
  const int nlow = K * (K + 1) / 2;

  // per-parameter draw traces
  std::vector<std::vector<double>> alpha_d(K), rho_d(K);
  std::vector<std::vector<double>> A_d(nlow), AAt_d(nlow);
  std::vector<std::vector<double>> phi_d((size_t)K * L);

  std::vector<double> A((size_t)K * K, 0.0);
  for (uint32_t s = 0; s < h.S; s++) {
    for (int k = 0; k < K; k++) alpha_d[k].push_back(r.f64v());
    if (h.model == "glm") {
      size_t nb = (size_t)K * h.nbeta * 8;
      r.need(nb);
      r.p += nb;
    } else {
      for (int k = 0; k < K; k++)
        for (const auto& es : h.ensembles)
          for (int t = 0; t < es.ntree; t++) skip_tree(r);
    }
    if (spatial_on) {
      std::vector<double> phitilde((size_t)K * L);
      for (size_t t = 0; t < phitilde.size(); t++) phitilde[t] = r.f64v();
      std::fill(A.begin(), A.end(), 0.0);
      {
        size_t pos = 0;
        for (int k = 0; k < K; k++)
          for (int j = 0; j <= k; j++, pos++) {
            double v = r.f64v();
            A[(size_t)k * K + j] = v;
            A_d[pos].push_back(v);
          }
      }
      for (int k = 0; k < K; k++) rho_d[k].push_back(r.f64v());
      // AAt = A A' (lower triangle) and phi = A phitilde, per draw
      {
        size_t pos = 0;
        for (int k = 0; k < K; k++)
          for (int j = 0; j <= k; j++, pos++) {
            double v = 0.0;
            for (int t = 0; t <= std::min(k, j); t++)
              v += A[(size_t)k * K + t] * A[(size_t)j * K + t];
            AAt_d[pos].push_back(v);
          }
      }
      for (int k = 0; k < K; k++)
        for (int l = 0; l < L; l++) {
          double v = 0.0;
          for (int j = 0; j <= k; j++)
            v += A[(size_t)k * K + j] * phitilde[(size_t)j * L + l];
          phi_d[(size_t)k * L + l].push_back(v);
        }
    }
  }

  std::ofstream out(outfile);
  if (!out) die("cannot open output file: " + outfile);
  out << "param,outcome,index,mean,sd,q025,q975\n";
  for (int k = 0; k < K; k++) write_stat_row(out, "alpha", k + 1, 0, alpha_d[k]);
  if (spatial_on) {
    for (int k = 0; k < K; k++) write_stat_row(out, "rho", k + 1, 0, rho_d[k]);
    {
      size_t pos = 0;
      for (int k = 0; k < K; k++)
        for (int j = 0; j <= k; j++, pos++) write_stat_row(out, "A", k + 1, j + 1, A_d[pos]);
    }
    {
      size_t pos = 0;
      for (int k = 0; k < K; k++)
        for (int j = 0; j <= k; j++, pos++) write_stat_row(out, "AAt", k + 1, j + 1, AAt_d[pos]);
    }
    for (int k = 0; k < K; k++)
      for (int l = 0; l < L; l++) write_stat_row(out, "phi", k + 1, l + 1, phi_d[(size_t)k * L + l]);
  }
  if (!out) die("write failed: " + outfile);
}

// ===== pdp: partial dependence from a saved fit, with the DGM truth =====
// Background = first --nbg stored test points (column-centred); posterior draws
// are thinned by --stride. 1-D curves and their truth are centred over the grid;
// the 2-D x1 x x2 surface is double-centred (additive marginals removed).

// True centred 1-D marginal E[f(Z) | Z_col = v] under Z ~ N(0, I) for the class_f
// DGMs (col1 is 1-based into [X C]); closed form for every form. Forms 0 and 5
// (pure interactions), z6, and z2 / z5 of form 6 have zero marginals. For forms 5
// and 6 the finite background adds O(nbg^-1/2) error to the estimate. The prior
// DGM has no closed form; run_pdp computes its truth numerically.
static double pdp_truth_1d(int col1, int k1, double v) {
  double s_k = DGM_SIGN_FLIP ? sign_k(k1) : 1.0;
  if (col1 <= P_EXPO) {
    const int g = (col1 - 1) / GROUP_SIZE, slot = (col1 - 1) % GROUP_SIZE;
    const int f = g % 8;
    // conditional mean of the RAW form, already centred
    double r = 0.0;
    switch (f) {
      case 0:
        r = 0.0;                                            // pure interaction: no marginal
        break;
      case 1:
        if (slot == 0) r = 1.4 * std::tanh(1.5 * v);
        else if (slot == 1) r = 1.0 * std::tanh(1.2 * v);
        else if (slot == 2) r = 0.9 * std::tanh(1.3 * v);
        else if (slot == 3) r = 0.8 * std::tanh(1.1 * v);
        else if (slot == 4) r = 0.7 * std::tanh(1.4 * v);
        break;
      case 2: {
        static const double CQ[5] = {0.9, 0.7, 0.6, 0.5, 0.4};
        if (slot < 5) r = CQ[slot] * (v * v - 1.0);
        break;
      }
      case 3:
        if (slot == 0) r = 1.2 * std::sin(2.0 * v);
        else if (slot == 1) r = 0.8 * (std::cos(1.5 * v) - std::exp(-1.125));
        else if (slot == 2) r = 0.7 * std::sin(1.5 * v);
        else if (slot == 3) r = 0.6 * (std::cos(1.2 * v) - std::exp(-0.72));
        else if (slot == 4) r = 0.5 * std::sin(v);
        break;
      case 4: {
        // M4 = 0.3 Phi(-0.5) + 0.45  ->  Phi(-0.5) = (M4 - 0.45) / 0.3
        const double p = (CLASS_FORM_MEAN[4] - 0.45) / 0.3;   // Phi(-0.5)
        if (slot == 0) r = 1.4 * ((v > 0.5 ? 1.0 : 0.0) - p);
        else if (slot == 1) r = -1.1 * ((v < -0.5 ? 1.0 : 0.0) - p);
        else if (slot == 2) r = 0.9 * ((v > 0.0 ? 1.0 : 0.0) - 0.5);
        else if (slot == 3) r = 0.6 * v;
        else if (slot == 4) r = 0.5 * v;
        break;
      }
      case 5:
        r = 0.0;                                            // three-way + two-way: no marginal
        break;
      case 6:
        if (slot == 0) r = 1.5 * INV1PZ2_MEAN * v;
        else if (slot == 2) r = 0.7 * (std::fabs(v) - CLASS_FORM_MEAN[6] / 0.7);
        else if (slot == 3) r = 0.8 * INV1PZ2_MEAN * v;
        // slots 1 and 4 are EXACTLY zero: E[Z1] = E[Z4] = 0 in the numerators
        break;
      default: {
        const double m0 = CLASS_FORM_MEAN[7] / 2.8;         // 1/sqrt(2 pi)
        if (slot == 0) r = 1.2 * (std::max(v, 0.0) - m0);
        else if (slot == 1) r = -0.9 * (std::min(v, 0.0) + m0);
        else if (slot == 2) r = 0.7 * (std::max(v, 0.0) - m0);
        else if (slot == 3) r = 0.5 * v;
        else if (slot == 4) r = 0.4 * v;
        break;
      }
    }
    return s_k * GAMP_DGM[g] * r / CLASS_FORM_SD[f];
  }
  int c = col1 - P_EXPO;                                    // 1 = c1, 2 = c2
  if (c == 1) return s_k * BASE_AMP * 0.8 * v;
  return -s_k * BASE_AMP * 0.5 * (v * v - 1.0);
}

static void run_pdp(const std::string& fitfile, const std::string& outprefix,
                    int nbg, int stride) {
  if (nbg < 1 || stride < 1) die("pdp: --nbg and --stride must be >= 1");
  std::vector<uint8_t> data = read_whole_file(fitfile);
  BR r(data.data(), data.size());
  FitTail tail;
  FitHeader h = parse_header(r, &tail);
  const int K = h.K, L = h.L;
  const bool spatial_on = (h.spatial == "on");
  const bool is_glm = (h.model == "glm");
  const int ne = static_cast<int>(h.ensembles.size());
  const int ntest = h.ntest;
  if (nbg > ntest) nbg = ntest;

  // background design, row-major nbg x NCOL_ALL from the stored test set
  std::vector<double> bg((size_t)nbg * NCOL_ALL);
  for (int i = 0; i < nbg; i++) {
    for (uint32_t j = 0; j < h.p; j++) bg[(size_t)i * NCOL_ALL + j] = tail.Xtest[(size_t)j * ntest + i];
    for (uint32_t j = 0; j < h.q; j++) bg[(size_t)i * NCOL_ALL + h.p + j] = tail.Ctest[(size_t)j * ntest + i];
  }
  // Column-centre the background so that bilinear interaction terms add no
  // finite-sample tilt to the 1-D curves.
  for (int j = 0; j < NCOL_ALL; j++) {
    double mm = 0.0;
    for (int i = 0; i < nbg; i++) mm += bg[(size_t)i * NCOL_ALL + j];
    mm /= nbg;
    for (int i = 0; i < nbg; i++) bg[(size_t)i * NCOL_ALL + j] -= mm;
  }

  // load the selected (strided) draws: trees or beta, per outcome
  std::vector<std::vector<std::vector<std::vector<Tree>>>> trees_s;  // [d][k][ens][tree]
  std::vector<std::vector<std::vector<double>>> beta_s;              // [d][k][nbeta]
  for (uint32_t s = 0; s < h.S; s++) {
    bool selected = (s % static_cast<uint32_t>(stride) == 0);
    for (int k = 0; k < K; k++) r.f64v();  // alpha (not part of the mean block)
    if (is_glm) {
      if (selected) {
        std::vector<std::vector<double>> bk(K, std::vector<double>(h.nbeta));
        for (int k = 0; k < K; k++)
          for (uint32_t a = 0; a < h.nbeta; a++) bk[k][a] = r.f64v();
        beta_s.push_back(std::move(bk));
      } else {
        size_t nb = (size_t)K * h.nbeta * 8;
        r.need(nb);
        r.p += nb;
      }
    } else {
      if (selected) {
        std::vector<std::vector<std::vector<Tree>>> tk(K);
        for (int k = 0; k < K; k++) {
          tk[k].resize(ne);
          for (int e2 = 0; e2 < ne; e2++) {
            tk[k][e2].reserve(h.ensembles[e2].ntree);
            for (int t = 0; t < h.ensembles[e2].ntree; t++)
              tk[k][e2].push_back(parse_tree(r));
          }
        }
        trees_s.push_back(std::move(tk));
      } else {
        for (int k = 0; k < K; k++)
          for (const auto& es : h.ensembles)
            for (int t = 0; t < es.ntree; t++) skip_tree(r);
      }
    }
    if (spatial_on) {
      size_t nb = ((size_t)K * L + (size_t)K * (K + 1) / 2 + K) * 8;
      r.need(nb);
      r.p += nb;
    }
  }
  const int nsel = is_glm ? static_cast<int>(beta_s.size()) : static_cast<int>(trees_s.size());
  if (nsel == 0) die("pdp: no draws selected");

  // Mean function (no intercept, no spatial term) averaged over the selected draws
  // and the rows of a modified background Xb (nbg x NCOL_ALL, row-major).
  auto fmean_avg = [&](const std::vector<double>& Xb, int k) -> double {
    double tot = 0.0;
    if (is_glm) {
      for (int d = 0; d < nsel; d++) {
        const auto& bk = beta_s[d][k];
        for (int i = 0; i < nbg; i++) {
          double lin = 0.0;
          const double* xr = &Xb[(size_t)i * NCOL_ALL];
          for (uint32_t a = 0; a < h.nbeta; a++) lin += bk[a] * xr[a];
          tot += lin;
        }
      }
    } else {
      for (int d = 0; d < nsel; d++)
        for (int e2 = 0; e2 < ne; e2++)
          for (const auto& t : trees_s[d][k][e2])
            for (int i = 0; i < nbg; i++)
              tot += tree_eval_point(t, &Xb[(size_t)i * NCOL_ALL], h.ensembles[e2].cols);
    }
    return tot / (static_cast<double>(nsel) * nbg);
  };

  // True mean function averaged over the same background, for the prior DGM
  // (rebuilt exactly from the header's data_seed).
  PriorTruth ptruth;
  if (DGM_ID == D_PRIOR) ptruth = rebuild_prior_truth(h.data_seed, K);
  auto ftrue_avg = [&](const std::vector<double>& Xb, int k) -> double {
    double tot = 0.0;
    for (int i = 0; i < nbg; i++) tot += prior_truth_eval(ptruth, k, &Xb[(size_t)i * NCOL_ALL]);
    return tot / nbg;
  };

  // shared row prefix: rep,K,n,model,link,weight,spatial,method
  const std::string method = h.model + "_" + h.link + "_" + h.weight + "_" + h.spatial;
  std::string pfx = std::to_string(h.rep) + "," + std::to_string(h.K) + "," +
                    std::to_string(h.n) + "," + h.model + "," + h.link + "," + h.weight +
                    "," + h.spatial + "," + method;
  const std::string sfx = "," + h.dgm;   // trailing `dgm` column, as in the fit CSVs

  // ---- 1-D marginals ----
  struct PdpCov { int col; std::string name; };
  std::vector<PdpCov> PDP_COVS;
  for (int j = 1; j <= P_EXPO; j++) PDP_COVS.push_back({j, "x" + std::to_string(j)});
  for (int j = 1; j <= Q_CONF; j++) PDP_COVS.push_back({P_EXPO + j, "c" + std::to_string(j)});
  const int ngrid = 25;
  std::vector<double> grid(ngrid);
  for (int g = 0; g < ngrid; g++) grid[g] = -2.5 + 5.0 * g / (ngrid - 1);

  std::ofstream f1(outprefix + ".pdp1d.csv");
  if (!f1) die("cannot open " + outprefix + ".pdp1d.csv");
  f1 << "rep,K,n,model,link,weight,spatial,method,outcome,category,cov,col,grid,est,truth,dgm\n";
  std::vector<double> Xb;
  for (int k = 0; k < K; k++) {
    for (const auto& pc : PDP_COVS) {
      std::vector<double> pd(ngrid), tru(ngrid);
      for (int g = 0; g < ngrid; g++) {
        Xb = bg;
        for (int i = 0; i < nbg; i++) Xb[(size_t)i * NCOL_ALL + (pc.col - 1)] = grid[g];
        pd[g] = fmean_avg(Xb, k);
        tru[g] = (DGM_ID == D_PRIOR) ? ftrue_avg(Xb, k)
                                     : pdp_truth_1d(pc.col, k + 1, grid[g]);
      }
      double pm = vmean(pd), tm = vmean(tru);
      for (int g = 0; g < ngrid; g++)
        f1 << pfx << ',' << (k + 1) << ',' << h.category[k] << ',' << pc.name << ','
           << pc.col << ',' << g6(grid[g]) << ',' << g6(pd[g] - pm) << ','
           << g6(tru[g] - tm) << sfx << '\n';
    }
  }
  if (!f1) die("pdp1d write failed");

  // ---- 2-D interaction: x1 x x2, the within-class pair of class 1 (form 0) ----
  // After double-centring over the column-centred background the truth is
  // s_k GAMP_DGM[0] (1.5 / CLASS_FORM_SD[0]) x1 x2; the other form-0 terms vanish.
  const int ng2 = 15;
  std::vector<double> grid2(ng2);
  for (int g = 0; g < ng2; g++) grid2[g] = -2.2 + 4.4 * g / (ng2 - 1);

  std::ofstream f2(outprefix + ".pdp2d.csv");
  if (!f2) die("cannot open " + outprefix + ".pdp2d.csv");
  f2 << "rep,K,n,model,link,weight,spatial,method,outcome,category,x1,x2,est,truth,dgm\n";
  // Double-centring helper: strip the additive marginals from a ng2 x ng2
  // surface, leaving the pure interaction component.
  auto dbl_centre = [&](std::vector<double>& M) {
    double gm = 0.0;
    std::vector<double> rowm(ng2, 0.0), colm(ng2, 0.0);
    for (int i1 = 0; i1 < ng2; i1++)
      for (int i2 = 0; i2 < ng2; i2++) {
        double v = M[(size_t)i1 * ng2 + i2];
        gm += v; rowm[i1] += v; colm[i2] += v;
      }
    gm /= (double)ng2 * ng2;
    for (int g = 0; g < ng2; g++) { rowm[g] /= ng2; colm[g] /= ng2; }
    for (int i1 = 0; i1 < ng2; i1++)
      for (int i2 = 0; i2 < ng2; i2++)
        M[(size_t)i1 * ng2 + i2] += gm - rowm[i1] - colm[i2];
  };

  for (int k = 0; k < K; k++) {
    double s_k = DGM_SIGN_FLIP ? sign_k(k + 1) : 1.0;
    std::vector<double> M((size_t)ng2 * ng2), T((size_t)ng2 * ng2);
    for (int i1 = 0; i1 < ng2; i1++)
      for (int i2 = 0; i2 < ng2; i2++) {
        Xb = bg;
        for (int i = 0; i < nbg; i++) {
          Xb[(size_t)i * NCOL_ALL + 0] = grid2[i1];  // x1 = z1 of class 1
          Xb[(size_t)i * NCOL_ALL + 1] = grid2[i2];  // x2 = z2 of class 1
        }
        M[(size_t)i1 * ng2 + i2] = fmean_avg(Xb, k);
        // Truth: the analytic bilinear term for the class_f DGMs; for prior, the true
        // surface, evaluated and double-centred exactly as the estimate.
        T[(size_t)i1 * ng2 + i2] = (DGM_ID == D_PRIOR)
            ? ftrue_avg(Xb, k)
            : GAMP_DGM[0] * (1.5 / CLASS_FORM_SD[0]) * s_k * grid2[i1] * grid2[i2];
      }
    dbl_centre(M);
    if (DGM_ID == D_PRIOR) dbl_centre(T);
    for (int i1 = 0; i1 < ng2; i1++)
      for (int i2 = 0; i2 < ng2; i2++) {
        f2 << pfx << ',' << (k + 1) << ',' << h.category[k] << ',' << g6(grid2[i1]) << ','
           << g6(grid2[i2]) << ',' << g6(M[(size_t)i1 * ng2 + i2]) << ','
           << g6(T[(size_t)i1 * ng2 + i2]) << sfx << '\n';
      }
  }
  if (!f2) die("pdp2d write failed");
  std::printf("PDP wrote %s.pdp1d.csv and %s.pdp2d.csv (%d draws, %d background points)\n",
              outprefix.c_str(), outprefix.c_str(), nsel, nbg);
}

// ===== Command line =====

static void usage() {
  std::fprintf(stderr,
    "usage:\n"
    "  study32 fit --K 2 --rep 1 --n 1500 --link probit\n"
    "          --model glm|ubart|sgbart|ibart|sgbarteq|pbart\n"
    "          --dgm graded|flat|prior|spatialheavy|highdim|sparse (default graded)\n"
    "          --weight none --spatial on --niter 30000 --burnin 15000\n"
    "          --thin 50 --ntest 4000 --outdir OUT [--pilot]\n"
    "  study32 predict --fit FILE --points pts.csv --county 3\n"
    "          --component g4 --out out.csv   (pts: x1..xP,c1,c2 per the fit's dgm)\n"
    "  study32 summarize --fit FILE --out out.csv\n"
    "  study32 pdp --fit FILE --out PREFIX [--nbg 150] [--stride 5]\n");
  std::exit(1);
}

int main(int argc, char** argv) {
  if (argc < 2) usage();
  std::string cmd = argv[1];

  std::vector<std::pair<std::string, std::string>> args;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a.rfind("--", 0) != 0) die("unexpected argument: " + a);
    if (a == "--pilot") { args.push_back({a, ""}); continue; }
    if (i + 1 >= argc) die("missing value for " + a);
    args.push_back({a, argv[++i]});
  }
  auto get = [&](const std::string& key, const char* dflt) -> std::string {
    for (auto& kv : args) if (kv.first == key) return kv.second;
    if (dflt) return dflt;
    die("missing required option " + key);
    return "";
  };

  if (cmd == "fit") {
    // Install the DGM first: the design globals and the seed map depend on it.
    set_dgm(get("--dgm", "graded"));
    FitCfg cfg;
    cfg.K = std::atoi(get("--K", "2").c_str());
    cfg.rep = std::atoi(get("--rep", "1").c_str());
    std::string m = get("--model", "sgbart");
    if (m == "glm") cfg.model = M_GLM;
    else if (m == "ubart") cfg.model = M_UBART;
    else if (m == "sgbart") cfg.model = M_SGBART;
    else if (m == "ibart") cfg.model = M_IBART;
    else if (m == "sgbarteq") cfg.model = M_SGBART_EQ;
    else if (m == "pbart") cfg.model = M_PBART;
    else die("--model must be glm|ubart|sgbart|ibart|sgbarteq|pbart");
    std::string lk = get("--link", "probit");
    if (lk == "probit") cfg.logit = false;
    else if (lk == "logit") cfg.logit = true;
    else die("--link must be probit|logit");
    std::string w = get("--weight", "none");
    if (w == "none") cfg.balanced = false;
    else if (w == "balanced") cfg.balanced = true;
    else die("--weight must be none|balanced");
    std::string sp = get("--spatial", "on");
    if (sp == "on") cfg.spatial = true;
    else if (sp == "off") cfg.spatial = false;
    else die("--spatial must be on|off");
    cfg.niter = std::atoi(get("--niter", "30000").c_str());
    cfg.burnin = std::atoi(get("--burnin", "15000").c_str());
    cfg.thin = std::atoi(get("--thin", "50").c_str());
    cfg.n = std::atoi(get("--n", "1500").c_str());
    cfg.ntest = std::atoi(get("--ntest", "4000").c_str());
    cfg.outdir = get("--outdir", ".");
    if (cfg.K < 1 || cfg.rep < 1 || cfg.niter < 1 || cfg.burnin < 0 ||
        cfg.thin < 1 || cfg.n < 10 || cfg.ntest < 1 || cfg.burnin >= cfg.niter)
      die("invalid fit dimensions");
    run_fit(cfg);
  } else if (cmd == "predict") {
    std::string fitf = get("--fit", nullptr);
    std::string pts = get("--points", nullptr);
    int county = std::atoi(get("--county", "1").c_str());
    std::string comp = get("--component", nullptr);
    std::string outf = get("--out", nullptr);
    run_predict(fitf, pts, county, comp, outf);
  } else if (cmd == "summarize") {
    std::string fitf = get("--fit", nullptr);
    std::string outf = get("--out", nullptr);
    run_summarize(fitf, outf);
  } else if (cmd == "pdp") {
    std::string fitf = get("--fit", nullptr);
    std::string outp = get("--out", nullptr);
    int nbg = std::atoi(get("--nbg", "150").c_str());
    int stride = std::atoi(get("--stride", "5").c_str());
    run_pdp(fitf, outp, nbg, stride);
  } else {
    usage();
  }
  return 0;
}
