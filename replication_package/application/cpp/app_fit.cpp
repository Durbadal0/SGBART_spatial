// app_fit.cpp: real-data driver for SG-BART (the UCMR 5 application).
//
// Uses the engine in study33.cpp (included with its main() renamed) for the
// augmentation, tree/forest updates, joint alpha draw, Sigma_alpha update and DAGAR
// routines.  Adds: data loading, a user-defined exposure-group structure, hold-out
// folds, a sparse areal block for the county graph (sparse_spatial.hpp), collapsed
// (rho, phi) and tau_k Metropolis moves, a level-shift move for alpha, and
// application summaries (fitted and held-out probabilities, areal-effect summaries,
// variance decomposition, partial dependence, posterior predictive checks, WAIC).
// Summaries that need random numbers use their own RNG streams, so they never
// change the sampler's draws.  The application fit uses --model sgbarteq
// --link probit --weight none --assoc both.
//
// Inputs (--data DIR, from ../data/build_data.py): X.csv groups.csv Y.csv area.csv
//   adjacency.csv L.csv.  Outputs (--out DIR): run_info.csv trace.csv
//   fitted_train.csv waic.csv and, where they apply, vardec.csv any_train.csv
//   phi_summary.csv pdp_draws.csv ppc_draws.csv pred_test.csv phi_draws.f32
//   pdp2_draws.csv agg_draws.csv beta_summary.csv.
// Build (study33.cpp in the same folder):  c++ -std=c++17 -O2 -o app_fit app_fit.cpp
// Usage:
//   app_fit --data DIR --out DIR --model sgbarteq|ubart|ibart|glm|pbart
//           --assoc none|sp|spshared|comp|both [--weight none|balanced] [--link probit|logit]
//           --niter N --burnin B --thin T --seed S
//           [--folds FILE --fold f]      rows with fold == f are held out (f=0: none)
//           [--total-sd 1.5] [--ensembles FILE] [--dense] [--raw-x]
//           [--rho-adapt 1] [--rho-step 0.8] [--rho-collapsed 1] [--level-move 1]
//           [--a-alpha A] [--b-alpha B] [--a-phi A] [--b-phi B] [--beta-mix M]
//           [--save-phi] [--pdp 1] [--pdp-grid 15] [--pdp-bg 200] [--pdp-every 4]
//           [--pdp2 colA:colB,...] [--pdp2-grid 8] [--agg-file FILE --agg-weight-col COL]
//           [--any-from 2] [--ppc 1] [--trace-digits 10]
#define main study33_main_disabled
#include "study33.cpp"
#undef main
#include "sparse_spatial.hpp"

#include <cstdio>
#include <cstring>

// ---------------------------------------------------------------------------
// minimal CSV reader (build_data.py writes plain numeric CSVs; quotes are dropped)
// ---------------------------------------------------------------------------
struct Csv { std::vector<std::string> header; std::vector<std::vector<std::string>> rows; };

static std::vector<std::string> split_csv_line(const std::string& s) {
  std::vector<std::string> out;
  std::string cur;
  bool q = false;
  for (char c : s) {
    if (c == '"') { q = !q; continue; }
    if (c == ',' && !q) { out.push_back(cur); cur.clear(); continue; }
    if (c == '\r' || c == '\n') continue;
    cur.push_back(c);
  }
  out.push_back(cur);
  return out;
}

static Csv read_csv(const std::string& path) {
  std::ifstream in(path);
  if (!in) die("cannot open " + path);
  Csv c;
  std::string line;
  if (!std::getline(in, line)) die("empty csv " + path);
  c.header = split_csv_line(line);
  while (std::getline(in, line)) {
    if (line.empty() || line == "\r") continue;
    c.rows.push_back(split_csv_line(line));
    if (c.rows.back().size() != c.header.size())
      die("ragged row in " + path + ": " + line);
  }
  return c;
}

static double to_d(const std::string& s) {
  if (s.empty() || s == "NA" || s == "nan") die("missing value in numeric input");
  return std::stod(s);
}

// ---------------------------------------------------------------------------
// configuration
// ---------------------------------------------------------------------------
struct AppCfg {
  std::string data, out, folds, ensfile;
  ModelId model = M_SGBART_EQ;
  AssocId assoc = A_BOTH;
  bool balanced = false, logit = false;
  int niter = 6000, burnin = 3000, thin = 3, fold = 0;
  int64_t seed = 1;
  double total_sd = 1.5;
  bool dense = false, raw_x = false, save_phi = false;
  int rho_adapt = 1, rho_collapsed = 1, level_move = 1;
  double rho_step = RHO_STEP;
  // prior-sensitivity overrides; at the engine defaults the engine's own routines are used
  double a_alpha = A_ALPHA, b_alpha = B_ALPHA, a_phi = A_PHI, b_phi = B_PHI, beta_mix = BETA_MIX;
  int pdp = 1, pdp_grid = 15, pdp_bg = 200, pdp_every = 4, ppc = 1, trace_digits = 10;
  // policy summaries (read-only on the state; no RNG)
  std::string pdp2;              // "colA:colB,colC:colD" two-way partial dependence pairs (column names)
  int pdp2_grid = 8;
  std::string agg_file, agg_wcol; // per-row group id file; weight column name (log scale -> exp)
  int any_from = 2;               // "any" composite = outcomes any_from..K (1-based)
  // which association components the --assoc choice switches on
  bool spatial() const { return assoc == A_SP || assoc == A_SPSHARED || assoc == A_BOTH; }
  bool shared_rho() const { return assoc == A_SPSHARED || assoc == A_BOTH; }
  bool comp_assoc() const { return assoc == A_COMP || assoc == A_BOTH; }
};

static ModelId parse_model(const std::string& s) {
  if (s == "glm") return M_GLM;
  if (s == "ubart") return M_UBART;
  if (s == "sgbart") return M_SGBART;
  if (s == "ibart") return M_IBART;
  if (s == "sgbarteq") return M_SGBART_EQ;
  if (s == "pbart") return M_PBART;
  die("unknown --model " + s);
  return M_GLM;
}
static AssocId parse_assoc(const std::string& s) {
  if (s == "none") return A_NONE;
  if (s == "sp") return A_SP;
  if (s == "spshared") return A_SPSHARED;
  if (s == "comp") return A_COMP;
  if (s == "both") return A_BOTH;
  die("unknown --assoc " + s);
  return A_NONE;
}

// ---------------------------------------------------------------------------
// data
// ---------------------------------------------------------------------------
struct AppData {
  int n = 0, p = 0, K = 0, L = 0, G = 0;
  std::vector<std::string> xname, yname, glabel;
  std::vector<int> xgroup;        // per column: 1..G exposure group, G+1 confounder
  std::vector<double> X;          // n x p col-major, ALL rows
  std::vector<uint8_t> Y;         // n x K col-major
  std::vector<int> area;          // 1..L (DAGAR order)
  std::vector<std::vector<int>> adj;   // L x L 0/1
  std::vector<int> fold;          // per row, 0 if no folds file
};

// Read and validate the data directory (and the optional folds file, one integer per row).
static AppData load_data(const AppCfg& cfg) {
  AppData d;
  Csv X = read_csv(cfg.data + "/X.csv");
  Csv G = read_csv(cfg.data + "/groups.csv");     // name,group,label,role
  Csv Y = read_csv(cfg.data + "/Y.csv");
  Csv A = read_csv(cfg.data + "/area.csv");       // area (1..L)
  Csv E = read_csv(cfg.data + "/adjacency.csv");  // a,b (1-based, a<b)
  Csv Ls = read_csv(cfg.data + "/L.csv");         // L
  d.n = (int)X.rows.size();
  d.p = (int)X.header.size();
  d.K = (int)Y.header.size();
  d.L = std::stoi(Ls.rows.at(0).at(0));
  if ((int)Y.rows.size() != d.n || (int)A.rows.size() != d.n) die("row counts differ");
  if ((int)G.rows.size() != d.p) die("groups.csv must have one row per X column");
  d.xname = X.header;
  d.yname = Y.header;
  d.xgroup.resize(d.p);
  int gmax = 0;
  for (int j = 0; j < d.p; j++) {
    if (G.rows[j][0] != d.xname[j]) die("groups.csv row order must match X.csv columns");
    const std::string& role = G.rows[j][3];
    if (role == "expo") { d.xgroup[j] = std::stoi(G.rows[j][1]); gmax = std::max(gmax, d.xgroup[j]); }
    else if (role == "conf") d.xgroup[j] = -1;
    else die("groups.csv role must be expo|conf");
  }
  d.G = gmax;
  d.glabel.assign(d.G + 1, "");
  for (int j = 0; j < d.p; j++) {
    if (d.xgroup[j] < 0) d.xgroup[j] = d.G + 1;
    d.glabel[d.xgroup[j] - 1] = G.rows[j][2];
  }
  // exposure columns must come first, grouped contiguously, then confounders
  for (int j = 1; j < d.p; j++)
    if (d.xgroup[j] < d.xgroup[j - 1]) die("columns must be ordered by group, confounders last");
  if ((int)d.glabel.size() > 31) die("too many groups for the path bitmask");
  d.X.resize((size_t)d.n * d.p);
  for (int i = 0; i < d.n; i++)
    for (int j = 0; j < d.p; j++) d.X[(size_t)j * d.n + i] = to_d(X.rows[i][j]);
  d.Y.resize((size_t)d.n * d.K);
  for (int i = 0; i < d.n; i++)
    for (int k = 0; k < d.K; k++) {
      int y = std::stoi(Y.rows[i][k]);
      if (y != 0 && y != 1) die("Y must be 0/1");
      d.Y[(size_t)k * d.n + i] = (uint8_t)y;
    }
  d.area.resize(d.n);
  for (int i = 0; i < d.n; i++) {
    d.area[i] = std::stoi(A.rows[i][0]);
    if (d.area[i] < 1 || d.area[i] > d.L) die("area out of range");
  }
  d.adj.assign(d.L, std::vector<int>(d.L, 0));
  for (auto& r : E.rows) {
    int a = std::stoi(r[0]), b = std::stoi(r[1]);
    if (a < 1 || b < 1 || a > d.L || b > d.L || a == b) die("bad edge");
    d.adj[a - 1][b - 1] = d.adj[b - 1][a - 1] = 1;
  }
  d.fold.assign(d.n, 0);
  if (!cfg.folds.empty()) {
    Csv F = read_csv(cfg.folds);
    if ((int)F.rows.size() != d.n) die("folds file must have n rows");
    for (int i = 0; i < d.n; i++) d.fold[i] = std::stoi(F.rows[i][0]);
  }
  return d;
}

// ---------------------------------------------------------------------------
// ensembles
// ---------------------------------------------------------------------------
// Default ensemble layout (override with --ensembles FILE).
// sgbarteq (SG-BART): one ensemble per exposure group, all with the same prior sd;
// a `base` ensemble on the confounders with that same sd; and an `int` ensemble on
// all columns with sd 0.25 * total_sd, as in the engine.  The common sd is chosen
// so that the prior sd of the whole mean function is total_sd.  Trees: 176 split
// evenly over the G groups, plus 12 `int` and 12 `base` (200 in total).
// ubart / ibart / pbart: one 200-tree ensemble on all columns, same total sd.
// leaf_var(s, m): leaf variance that gives an m-tree sum the prior sd s.
static std::vector<EnsSpec> app_specs(ModelId model, const AppData& d, double total_sd) {
  std::vector<EnsSpec> specs;
  auto leaf_var = [](double target, int m) { double s = target / std::sqrt((double)m); return s * s; };
  if (model == M_SGBART_EQ || model == M_SGBART) {
    if (model == M_SGBART) die("sgbart (graded oracle profile) has no meaning on real data; use sgbarteq");
    const int G = d.G;
    const double isd = 0.25 * total_sd;
    const double csd = std::sqrt((total_sd * total_sd - isd * isd) / (G + 1));
    const int nt_int = 12, nt_base = 12, nt_grp_total = 176;
    for (int g = 1; g <= G; g++) {
      EnsSpec e;
      e.name = "group" + std::to_string(g);
      for (int j = 0; j < d.p; j++) if (d.xgroup[j] == g) { e.cols.push_back(j + 1); e.var_group.push_back(g); }
      e.ntree = nt_grp_total / G + ((g - 1) < nt_grp_total % G ? 1 : 0);
      e.tau2 = leaf_var(csd, e.ntree);
      specs.push_back(e);
    }
    {
      EnsSpec e;
      e.name = "int";
      for (int j = 0; j < d.p; j++) { e.cols.push_back(j + 1); e.var_group.push_back(d.xgroup[j]); }
      e.ntree = nt_int;
      e.tau2 = leaf_var(isd, nt_int);
      specs.push_back(e);
    }
    {
      EnsSpec e;
      e.name = "base";
      for (int j = 0; j < d.p; j++) if (d.xgroup[j] == G + 1) { e.cols.push_back(j + 1); e.var_group.push_back(G + 1); }
      if (e.cols.empty()) die("no confounder columns for the base ensemble");
      e.ntree = nt_base;
      e.tau2 = leaf_var(csd, nt_base);
      specs.push_back(e);
    }
  } else if (model == M_UBART || model == M_IBART || model == M_PBART) {
    EnsSpec e;
    e.name = "all";
    for (int j = 0; j < d.p; j++) { e.cols.push_back(j + 1); e.var_group.push_back(1); }
    e.ntree = 200;
    e.tau2 = leaf_var(total_sd, 200);
    specs.push_back(e);
  }
  return specs;
}

// --ensembles FILE, columns: name,ntree,tau2,cols (';'-separated, 1-based),var_group (';'-separated)
static std::vector<EnsSpec> read_specs(const std::string& path) {
  Csv c = read_csv(path);
  std::vector<EnsSpec> specs;
  for (auto& r : c.rows) {
    EnsSpec e;
    e.name = r[0];
    e.ntree = std::stoi(r[1]);
    e.tau2 = std::stod(r[2]);
    std::stringstream a(r[3]), b(r[4]);
    std::string t;
    while (std::getline(a, t, ';')) e.cols.push_back(std::stoi(t));
    while (std::getline(b, t, ';')) e.var_group.push_back(std::stoi(t));
    if (e.cols.size() != e.var_group.size()) die("ensembles.csv: cols/var_group length");
    specs.push_back(e);
  }
  return specs;
}

// log Phi(x), floored at log(1e-300)
static inline double log_phi_cdf(double x) {
  const double v = norm_cdf(x);
  return std::log(v > 1e-300 ? v : 1e-300);
}
// log P(Y = y | eta) under the link (unweighted Bernoulli)
static inline double loglik1(double eta, int y, bool logit) {
  if (!logit) return y ? log_phi_cdf(eta) : log_phi_cdf(-eta);
  // log expit(eta) = -log1p(exp(-eta)), stable both ways
  const double e = y ? eta : -eta;
  return (e > 0) ? -std::log1p(std::exp(-e)) : e - std::log1p(std::exp(e));
}

// %g with `digits` significant digits; NA for non-finite values
static std::string fmt(double v, int digits) {
  if (!std::isfinite(v)) return "NA";
  char b[64];
  std::snprintf(b, sizeof b, "%.*g", digits, v);
  return b;
}

// ---------------------------------------------------------------------------
// Parameterised copies of the engine's update_alpha_hyper / update_tau_k for
// prior-sensitivity fits: the same statements with (A_ALPHA, B_ALPHA) and
// (A_PHI, B_PHI) replaced by arguments.  They are called only when a value differs
// from the engine default, so the default path runs the engine's own code.
//
// varrho_log_cond_ab: log p(varrho | alpha) with sigma_alpha^2 integrated out.
// update_alpha_hyper_ab: varrho drawn on a grid from that conditional (or fixed at
// 0 when untied), then 1/sigma_alpha^2 from its Gamma full conditional.
static double varrho_log_cond_ab(double varrho, double ssw, double Kab2, int K, double a, double b) {
  return -0.5 * alpha_logdet_R(varrho, K) - (a + 0.5 * K) * std::log(b + 0.5 * alpha_q(ssw, Kab2, varrho, K));
}
static void update_alpha_hyper_ab(AlphaState& as, const std::vector<double>& alpha, RNG& rng, bool tie,
                                  double a_al, double b_al) {
  const int K = static_cast<int>(alpha.size());
  if (K < 1) return;
  double sum = 0.0;
  for (int k = 0; k < K; k++) sum += alpha[k];
  const double abar = sum / K;
  double ssw = 0.0;
  for (int k = 0; k < K; k++) { const double d = alpha[k] - abar; ssw += d * d; }
  const double Kab2 = K * abar * abar;
  if (tie && K > 1) {
    const double lo = -1.0 / (K - 1) + 1e-9, hi = 1.0 - 1e-9;
    std::vector<double> lg(VARRHO_GRID), gv(VARRHO_GRID);
    double mx = -std::numeric_limits<double>::infinity();
    for (int g = 0; g < VARRHO_GRID; g++) {
      gv[g] = lo + (hi - lo) * (g + 0.5) / VARRHO_GRID;
      lg[g] = varrho_log_cond_ab(gv[g], ssw, Kab2, K, a_al, b_al);
      if (lg[g] > mx) mx = lg[g];
    }
    double tot = 0.0;
    for (int g = 0; g < VARRHO_GRID; g++) { lg[g] = std::exp(lg[g] - mx); tot += lg[g]; }
    if (tot > 0.0 && std::isfinite(tot)) {
      const double target = rng.unif() * tot;
      double run = 0.0;
      int pick = VARRHO_GRID - 1;
      for (int g = 0; g < VARRHO_GRID; g++) { run += lg[g]; if (run >= target) { pick = g; break; } }
      as.varrho = gv[pick];
    }
  } else {
    as.varrho = 0.0;
  }
  const double rate = b_al + 0.5 * alpha_q(ssw, Kab2, as.varrho, K);
  if (rate > 0.0 && std::isfinite(rate)) {
    const double prec = rng.gamma(a_al + 0.5 * K) / rate;
    if (prec > 0.0 && std::isfinite(prec)) as.sigma2 = 1.0 / prec;
  }
}
// update_tau_k_ab: conjugate Gamma draw of 1/tau_k^2 given phi_k and rho
// (L - 1 degrees of freedom when the field is centred).
static void update_tau_k_ab(double& tau2, const double* phi_k, double rho, const DagarNB& nb, RNG& rng,
                            bool centred, double a_ph, double b_ph) {
  const double shape = a_ph + 0.5 * static_cast<double>(nb.L - (centred ? 1 : 0));
  const double rate  = b_ph + 0.5 * dagar_quadform(rho, phi_k, nb);
  if (!(rate > 0.0) || !std::isfinite(rate)) return;
  const double prec = rng.gamma(shape) / rate;
  if (!(prec > 0.0) || !std::isfinite(prec)) return;
  tau2 = 1.0 / prec;
}

// ---------------------------------------------------------------------------
// Level-shift move along the likelihood-flat direction (alpha_k, f_k) -> (alpha_k + c, f_k - c).
// Every leaf of every tree of outcome k moves by -c/T (T = number of trees of outcome k),
// so f_k moves by -c everywhere and eta is unchanged.  The translation has unit Jacobian,
// so drawing c from its exact Gaussian conditional
//     p(c | .) propto N_K(alpha + c e_k; 0, Sigma_alpha) prod_leaves N(mu_j - c/T; 0, tau2_e)
// is a valid Gibbs step on the translation group (Liu and Sabatti, 2000).  It leaves the
// posterior invariant and removes the slow random walk between alpha_k and the overall
// level of the trees.  Sinv_kk / Sinv_off: diagonal and off-diagonal entries of
// Sigma_alpha^{-1} over the chain's outcomes.  The cached fits (tree_fit, fit, fsum_k)
// are shifted in place.  Returns c.
static double level_shift_move(int k, std::vector<double>& alpha, int k_lo, int k_hi,
                               std::vector<Forest>& fk, double Sinv_kk, double Sinv_off,
                               double* fsum_k, int nfit, RNG& rng) {
  int T = 0;
  for (const auto& f : fk) T += f.ntree;
  double prec = Sinv_kk, lin = 0.0;
  for (int j = k_lo; j < k_hi; j++) lin -= (j == k ? Sinv_kk : Sinv_off) * alpha[j];
  for (const auto& f : fk)
    for (const auto& t : f.trees)
      for (int nd = 0; nd < t.size(); nd++)
        if (t.var[nd] < 0) { prec += 1.0 / ((double)T * T * f.tau2); lin += t.mu[nd] / ((double)T * f.tau2); }
  const double c = lin / prec + rng.norm() / std::sqrt(prec);
  alpha[k] += c;
  const double d = c / T;
  for (auto& f : fk) {
    for (int t = 0; t < f.ntree; t++) {
      Tree& tr = f.trees[t];
      for (int nd = 0; nd < tr.size(); nd++) if (tr.var[nd] < 0) tr.mu[nd] -= d;
      for (int i = 0; i < nfit; i++) f.tree_fit[t][i] -= d;
    }
    const double df = d * f.ntree;
    for (int i = 0; i < nfit; i++) f.fit[i] -= df;
  }
  for (int i = 0; i < nfit; i++) fsum_k[i] -= c;
  return c;
}

// ---------------------------------------------------------------------------
// main: parse options, load data, run the chain(s), write the outputs.
// Define APP_NO_MAIN to include this file without its main().
#ifndef APP_NO_MAIN
int main(int argc, char** argv) {
  AppCfg cfg;
  for (int a = 1; a < argc; a++) {
    std::string k = argv[a];
    auto nx = [&]() -> std::string { if (a + 1 >= argc) die("missing value for " + k); return argv[++a]; };
    if (k == "--data") cfg.data = nx();
    else if (k == "--out") cfg.out = nx();
    else if (k == "--model") cfg.model = parse_model(nx());
    else if (k == "--assoc") cfg.assoc = parse_assoc(nx());
    else if (k == "--link") { std::string w = nx(); if (w == "logit") cfg.logit = true; else if (w != "probit") die("--link probit|logit"); }
    else if (k == "--weight") { std::string w = nx(); if (w == "balanced") cfg.balanced = true; else if (w != "none") die("--weight none|balanced"); }
    else if (k == "--niter") cfg.niter = std::stoi(nx());
    else if (k == "--burnin") cfg.burnin = std::stoi(nx());
    else if (k == "--thin") cfg.thin = std::stoi(nx());
    else if (k == "--seed") cfg.seed = std::stoll(nx());
    else if (k == "--folds") cfg.folds = nx();
    else if (k == "--fold") cfg.fold = std::stoi(nx());
    else if (k == "--total-sd") cfg.total_sd = std::stod(nx());
    else if (k == "--ensembles") cfg.ensfile = nx();
    else if (k == "--dense") cfg.dense = true;
    else if (k == "--raw-x") cfg.raw_x = true;
    else if (k == "--save-phi") cfg.save_phi = true;
    else if (k == "--rho-adapt") cfg.rho_adapt = std::stoi(nx());
    else if (k == "--rho-step") cfg.rho_step = std::stod(nx());
    else if (k == "--rho-collapsed") cfg.rho_collapsed = std::stoi(nx());
    else if (k == "--level-move") cfg.level_move = std::stoi(nx());
    else if (k == "--a-alpha") cfg.a_alpha = std::stod(nx());
    else if (k == "--b-alpha") cfg.b_alpha = std::stod(nx());
    else if (k == "--a-phi") cfg.a_phi = std::stod(nx());
    else if (k == "--b-phi") cfg.b_phi = std::stod(nx());
    else if (k == "--beta-mix") cfg.beta_mix = std::stod(nx());
    else if (k == "--pdp") cfg.pdp = std::stoi(nx());
    else if (k == "--pdp-grid") cfg.pdp_grid = std::stoi(nx());
    else if (k == "--pdp-bg") cfg.pdp_bg = std::stoi(nx());
    else if (k == "--pdp-every") cfg.pdp_every = std::stoi(nx());
    else if (k == "--ppc") cfg.ppc = std::stoi(nx());
    else if (k == "--pdp2") cfg.pdp2 = nx();
    else if (k == "--pdp2-grid") cfg.pdp2_grid = std::stoi(nx());
    else if (k == "--agg-file") cfg.agg_file = nx();
    else if (k == "--agg-weight-col") cfg.agg_wcol = nx();
    else if (k == "--any-from") cfg.any_from = std::stoi(nx());
    else if (k == "--trace-digits") cfg.trace_digits = std::stoi(nx());
    else die("unknown argument " + k);
  }
  if (cfg.data.empty() || cfg.out.empty()) die("--data and --out are required");
  if (cfg.dense) { cfg.rho_collapsed = 0; cfg.level_move = 0; }   // --dense: the engine's own areal scheme, no level shift
  if (cfg.thin < 1 || cfg.burnin < 0 || cfg.niter < 1) die("bad chain lengths");

  AppData D = load_data(cfg);
  const int K = D.K, L = D.L, p = D.p;

  // ---- train / test split (rows with fold == --fold are held out) -----------
  std::vector<int> tr, te;
  for (int i = 0; i < D.n; i++) ((cfg.fold > 0 && D.fold[i] == cfg.fold) ? te : tr).push_back(i);
  const int n = (int)tr.size(), ntest = (int)te.size();
  if (n < 10) die("too few training rows");

  // ---- standardise X on the training rows (BART is invariant; glm is not) ----
  std::vector<double> cmean(p, 0.0), csd(p, 1.0);
  if (!cfg.raw_x) {
    for (int j = 0; j < p; j++) {
      double s = 0, s2 = 0;
      for (int i : tr) { double v = D.X[(size_t)j * D.n + i]; s += v; s2 += v * v; }
      cmean[j] = s / n;
      double var = s2 / n - cmean[j] * cmean[j];
      csd[j] = (var > 1e-12) ? std::sqrt(var) : 1.0;
    }
  }
  std::vector<double> Xall((size_t)n * p);
  for (int j = 0; j < p; j++)
    for (int a = 0; a < n; a++)
      Xall[(size_t)j * n + a] = (D.X[(size_t)j * D.n + tr[a]] - cmean[j]) / csd[j];
  std::vector<double> XtR((size_t)ntest * p);   // row-major test design
  for (int a = 0; a < ntest; a++)
    for (int j = 0; j < p; j++)
      XtR[(size_t)a * p + j] = (D.X[(size_t)j * D.n + te[a]] - cmean[j]) / csd[j];
  std::vector<uint8_t> Ytr((size_t)n * K), Yte((size_t)ntest * K);
  for (int k = 0; k < K; k++) {
    for (int a = 0; a < n; a++) Ytr[(size_t)k * n + a] = D.Y[(size_t)k * D.n + tr[a]];
    for (int a = 0; a < ntest; a++) Yte[(size_t)k * ntest + a] = D.Y[(size_t)k * D.n + te[a]];
  }
  std::vector<int> area(n), areat(ntest);
  for (int a = 0; a < n; a++) area[a] = D.area[tr[a]];
  for (int a = 0; a < ntest; a++) areat[a] = D.area[te[a]];

  // ---- spatial structure: DAGAR neighbour sets; envelope-Cholesky workspaces
  //      for P = Q/tau2 + diag(Om) (Echol) and for Q alone (EcholQ) -------------
  DagarNB nb = dagar_neighbors(D.adj);
  std::vector<std::vector<int>>().swap(D.adj);
  EnvChol Echol, EcholQ;
  if (cfg.spatial() && !cfg.dense) { Echol = envchol_setup(nb); EcholQ = envchol_setup(nb); }

  // ---- pooled (pbart) working data: the K outcomes stacked into one n*K response,
  //      as in the engine's run_fit -----------------------------------------------
  const bool pooled = (cfg.model == M_PBART);
  const int nfit = pooled ? n * K : n;
  const int Kchain = pooled ? 1 : K;

  // training prevalences and class weights (all 1 unless --weight balanced);
  // bmat / kappamat are the per-cell weights used by the augmentation step
  std::vector<double> prev(K), w1(K), w0(K);
  double npos_all = 0.0;
  for (int k = 0; k < K; k++) {
    double n1 = 0;
    for (int i = 0; i < n; i++) n1 += Ytr[(size_t)k * n + i];
    prev[k] = n1 / n;
    npos_all += n1;
    if (cfg.balanced && !pooled) {
      double n0 = n - n1;
      if (n1 == 0 || n0 == 0) die("class_weights: every outcome needs both classes");
      w1[k] = n / (2.0 * n1);
      w0[k] = n / (2.0 * n0);
    } else { w1[k] = 1.0; w0[k] = 1.0; }
  }
  const double prev_pool = npos_all / ((double)n * K);
  if (pooled && cfg.balanced) {
    const double N = (double)n * K, n1 = npos_all, n0 = N - n1;
    for (int k = 0; k < K; k++) { w1[k] = N / (2.0 * n1); w0[k] = N / (2.0 * n0); }
  }
  std::vector<double> bmat((size_t)n * K), kappamat((size_t)n * K);
  for (int k = 0; k < K; k++)
    for (int i = 0; i < n; i++) {
      double y = Ytr[(size_t)k * n + i];
      bmat[(size_t)k * n + i] = w1[k] * y + w0[k] * (1.0 - y);
      kappamat[(size_t)k * n + i] = 0.5 * (w1[k] * y - w0[k] * (1.0 - y));
    }
  const double pg_tail = trigamma_asym(PG_TRUNC + 0.5);

  std::vector<double> Xpool;
  std::vector<int> areapool;
  if (pooled) {
    Xpool.resize((size_t)nfit * p);
    for (int j = 0; j < p; j++)
      for (int k = 0; k < K; k++)
        std::copy(Xall.begin() + (size_t)j * n, Xall.begin() + (size_t)(j + 1) * n,
                  Xpool.begin() + (size_t)j * nfit + (size_t)k * n);
    areapool.resize(nfit);
    for (int k = 0; k < K; k++) std::copy(area.begin(), area.end(), areapool.begin() + (size_t)k * n);
  }
  const std::vector<double>& Xfit = pooled ? Xpool : Xall;
  const std::vector<int>& areafit = pooled ? areapool : area;

  // ---- initialise: alpha_k at the link of the (clipped) training prevalence,
  //      empty forests (or beta = 0 for glm), phi = 0, tau2 = 1, rho = 0.5 -------
  std::vector<double> alpha(K);
  for (int k = 0; k < K; k++) {
    double pcl = std::min(std::max(pooled ? prev_pool : prev[k], 0.02), 0.98);
    alpha[k] = cfg.logit ? logit_(pcl) : qnorm_(pcl);
  }
  std::vector<EnsSpec> specs = cfg.ensfile.empty() ? app_specs(cfg.model, D, cfg.total_sd)
                                                   : read_specs(cfg.ensfile);
  if (cfg.model == M_GLM) specs.clear();
  const int NBETA = p;
  std::vector<std::vector<Forest>> forests;
  std::vector<std::vector<double>> beta, linfit;
  if (cfg.model == M_GLM) {
    beta.assign(K, std::vector<double>(NBETA, 0.0));
    linfit.assign(K, std::vector<double>(n, 0.0));
  } else {
    forests.resize(Kchain);
    for (int k = 0; k < Kchain; k++)
      for (const auto& es : specs) {
        Forest f;
        f.name = es.name; f.cols = es.cols; f.var_group = es.var_group;
        f.ntree = es.ntree; f.tau2 = es.tau2;
        f.gamma_ = GAMMA_; f.beta_in = BETA_IN; f.beta_mix = cfg.beta_mix;
        forest_init(f, Xfit, nfit);
        forests[k].push_back(std::move(f));
      }
  }
  const int nens = (int)specs.size();
  SpatialState sp;
  sp.phi.assign((size_t)K * L, 0.0);
  sp.tau2.assign(K, 1.0);
  sp.rho.assign(K, 0.5);
  AlphaState as;
  std::vector<double> eta((size_t)n * K);
  for (int k = 0; k < K; k++)
    for (int i = 0; i < n; i++) eta[(size_t)k * n + i] = alpha[k];

  // ---- storage (S kept draws after burn-in and thinning) -------------------------
  const int S = (cfg.niter >= cfg.burnin + 1) ? ((cfg.niter - cfg.burnin - 1) / cfg.thin + 1) : 0;
  std::vector<double> pi_sum((size_t)n * K, 0.0), pi_sq((size_t)n * K, 0.0);
  std::vector<double> pit_sum((size_t)ntest * K, 0.0), pit_sq((size_t)ntest * K, 0.0);
  std::vector<double> eta_sum((size_t)n * K, 0.0);
  std::vector<double> alpha_tr((size_t)S * K, 0.0), sig2_tr(S, 0.0), varrho_tr(S, 0.0);
  std::vector<double> rho_tr((size_t)S * K, NAN), tau_tr((size_t)S * K, NAN);
  std::vector<double> ll_tr((size_t)S * K, 0.0);
  std::vector<double> mu_tr((size_t)S * K, NAN);   // alpha_k + mean_i f_k(x_i): the identified level
  std::vector<float> phi_dr;
  if (cfg.spatial()) phi_dr.assign((size_t)S * K * L, 0.0f);
  // WAIC accumulators per training cell
  std::vector<double> w_lik((size_t)n * K, 0.0), w_ll((size_t)n * K, 0.0), w_ll2((size_t)n * K, 0.0);
  // variance decomposition per draw: [draw][k][component]; components = ensembles
  // (or glm groups), then phi, then total linear predictor minus alpha
  const int ncomp_mean = (cfg.model == M_GLM) ? (D.G + 1) : nens;
  const int ncomp = ncomp_mean + 2;
  std::vector<double> vdec((size_t)S * K * ncomp, NAN);
  std::vector<double> beta_tr;
  if (cfg.model == M_GLM) beta_tr.assign((size_t)S * K * NBETA, 0.0);

  // One-way partial dependence set-up (BART models, no pooling, no hold-out fold):
  // for every column a grid of QG training quantiles from the 2nd to the 98th
  // percentile (or its distinct values, padded with the last one, when there are
  // at most QG), and a fixed background sample of rows drawn from its own RNG stream.
  const bool do_pdp = cfg.pdp && cfg.model != M_GLM && !pooled && cfg.fold == 0;
  const int QG = cfg.pdp_grid;
  std::vector<double> pdp_grid((size_t)p * QG);
  std::vector<int> pdp_bg;
  int npdp = 0;
  std::vector<float> pdp_lin, pdp_prob;   // [pdp draw][k][col][q]
  if (do_pdp) {
    for (int j = 0; j < p; j++) {
      std::vector<double> v(Xall.begin() + (size_t)j * n, Xall.begin() + (size_t)(j + 1) * n);
      std::sort(v.begin(), v.end());
      std::vector<double> u = v; u.erase(std::unique(u.begin(), u.end()), u.end());
      for (int q = 0; q < QG; q++) {
        if ((int)u.size() <= QG) pdp_grid[(size_t)j * QG + q] = u[std::min((int)u.size() - 1, q)];
        else pdp_grid[(size_t)j * QG + q] = quantile7(v, 0.02 + 0.96 * q / (QG - 1));
      }
    }
    RNG brng(static_cast<uint64_t>(cfg.seed) ^ 0x9E3779B97F4A7C15ULL);
    std::vector<int> idx(n); for (int i = 0; i < n; i++) idx[i] = i;
    for (int i = n - 1; i > 0; i--) { int j = brng.unif_int(i + 1); std::swap(idx[i], idx[j]); }
    pdp_bg.assign(idx.begin(), idx.begin() + std::min(n, cfg.pdp_bg));
    for (int di = 0; di < S; di++) if (di % cfg.pdp_every == 0) npdp++;
    pdp_lin.assign((size_t)npdp * K * p * QG, 0.0f);
    pdp_prob.assign((size_t)npdp * K * p * QG, 0.0f);
  }
  // PPC (joint samplers only): prevalence and pairwise co-detection of replicated data
  const bool do_ppc = cfg.ppc && !pooled && cfg.model != M_IBART;
  // ---- two-way partial dependence set-up (joint BART chains only); --pdp2 names
  //      column pairs, each evaluated on a pdp2_grid x pdp2_grid grid ----
  std::vector<std::pair<int, int>> p2pairs;
  std::vector<std::vector<double>> p2gridA, p2gridB;
  if (!cfg.pdp2.empty() && cfg.model != M_GLM && !pooled && cfg.model != M_IBART) {
    auto colidx = [&](const std::string& nm) { for (int j = 0; j < p; j++) if (D.xname[j] == nm) return j; die("--pdp2: no column " + nm); return -1; };
    std::stringstream ss(cfg.pdp2); std::string tok;
    while (std::getline(ss, tok, ',')) {
      auto c = tok.find(':'); if (c == std::string::npos) die("--pdp2 pair needs a:b");
      p2pairs.push_back({colidx(tok.substr(0, c)), colidx(tok.substr(c + 1))});
    }
    auto grid_of = [&](int j) {   // distinct values if at most pdp2_grid, else 2nd..98th percentile grid (standardised scale)
      std::vector<double> v(Xall.begin() + (size_t)j * n, Xall.begin() + (size_t)(j + 1) * n);
      std::sort(v.begin(), v.end());
      std::vector<double> u = v; u.erase(std::unique(u.begin(), u.end()), u.end());
      std::vector<double> g;
      if ((int)u.size() <= cfg.pdp2_grid) g = u;
      else for (int q = 0; q < cfg.pdp2_grid; q++) g.push_back(quantile7(v, 0.02 + 0.96 * q / (cfg.pdp2_grid - 1)));
      return g; };
    for (auto& pr : p2pairs) { p2gridA.push_back(grid_of(pr.first)); p2gridB.push_back(grid_of(pr.second)); }
  }
  std::vector<std::vector<float>> p2out;   // one flat vector per pair: [pdraw][k][a][b]
  p2out.resize(p2pairs.size());
  int np2 = 0;
  // ---- population-weighted aggregates: --agg-file gives a group id (1, 2, ...) per
  //      row (e.g. state); the weight is exp of column --agg-weight-col (a log
  //      population); group 0 in the output is the total ----
  std::vector<int> aggid; std::vector<double> aggw; int naggr = 0;
  if (!cfg.agg_file.empty()) {
    Csv A = read_csv(cfg.agg_file);
    if ((int)A.rows.size() != D.n) die("--agg-file must have n rows");
    int wc = -1; for (int j = 0; j < p; j++) if (D.xname[j] == cfg.agg_wcol) wc = j;
    if (wc < 0) die("--agg-weight-col not found");
    aggid.resize(n); aggw.resize(n);
    for (int a = 0; a < n; a++) { aggid[a] = std::stoi(A.rows[tr[a]][0]); naggr = std::max(naggr, aggid[a]);
                                   aggw[a] = std::exp(D.X[(size_t)wc * D.n + tr[a]]); }
  }
  const int KA = K + 1;                     // K outcomes + the "any of any_from..K" composite
  std::vector<double> agg_tr;               // [draw][group 0..naggr (0 = all)][KA]
  if (naggr > 0) agg_tr.assign((size_t)S * (naggr + 1) * KA, 0.0);
  std::vector<double> any_sum(n, 0.0), cnt_sum(n, 0.0);   // posterior mean P(any) and E[# detected among any_from..K]
  const int npair = K * (K - 1) / 2;
  std::vector<double> ppc_tr;
  if (do_ppc) ppc_tr.assign((size_t)S * (K + npair), 0.0);
  // separate RNG stream for the posterior predictive replicates
  RNG ppc_rng(static_cast<uint64_t>(cfg.seed) ^ 0xD1B54A32D192ED03ULL);

  std::vector<double> z((size_t)n * K), omega((size_t)n * K), fsum((size_t)n * K, 0.0);
  std::vector<double> phik(nfit), target(nfit), e((size_t)n * K);
  std::vector<double> fs_cache((size_t)nfit * K, 0.0);
  std::vector<double> Om, Gl, acc_t(ntest);
  int64_t rho_acc = 0, rho_prop = 0, tau_acc = 0, tau_prop = 0;
  std::vector<double> tau_step(K, 0.3);
  double sweep_time = 0.0;
  auto t_start = std::chrono::steady_clock::now();

  // Count rho acceptances after burn-in; during burn-in (if --rho-adapt) adapt the
  // log step by Robbins-Monro towards acceptance rate 0.35.
  auto rho_adapt_step = [&](int acc, int prop, int s) {
    if (s > cfg.burnin) { rho_acc += acc; rho_prop += prop; }
    if (cfg.rho_adapt && s <= cfg.burnin && prop > 0) {
      const double gam = 1.0 / std::pow(1.0 + s, 0.6);
      cfg.rho_step *= std::exp(gam * ((double)acc / prop - 0.35));
      cfg.rho_step = std::min(std::max(cfg.rho_step, 0.005), 3.0);
    }
  };
  // Conditional rho | phi, tau update (used with --rho-collapsed 0).
  auto rho_update = [&](int k_lo, int k_hi, RNG& rng, int s) {
    if (cfg.dense) {
      // --dense: the engine's routines with their fixed step RHO_STEP
      if (cfg.shared_rho()) update_rho_shared(sp, nb, k_lo, k_hi, rng, CENTRE_FIELDS);
      else for (int k = k_lo; k < k_hi; k++) update_rho_perk(sp, nb, k, rng, CENTRE_FIELDS);
      return;
    }
    int acc = 0, prop = 0;
    if (cfg.shared_rho()) { acc += update_rho_shared_sp(sp, nb, k_lo, k_hi, rng, CENTRE_FIELDS, Echol, cfg.rho_step); prop++; }
    else for (int k = k_lo; k < k_hi; k++) { acc += update_rho_shared_sp(sp, nb, k, k + 1, rng, CENTRE_FIELDS, Echol, cfg.rho_step); prop++; }
    // Robbins-Monro on log(step) during burn-in only, target acceptance 0.35;
    // frozen afterwards, so the kept draws come from a fixed-kernel MH chain.
    rho_adapt_step(acc, prop, s);
  };

  // ---- one MCMC chain over outcomes [k_lo, k_hi); update order as in the engine's
  //      run_chain, plus the level-shift move and the collapsed areal updates ----
  auto run_chain = [&](int k_lo, int k_hi, RNG& rng) {
    as.reset();
    int nkept = 0;
    for (int s = 1; s <= cfg.niter; s++) {
      auto t0 = std::chrono::steady_clock::now();
      // (1) augmentation: working response z and precision weights omega given eta
      if (!cfg.logit) {  // probit: (weighted) Albert-Chib
        for (int k = k_lo; k < k_hi; k++)
          for (int i = 0; i < nfit; i++) {
            size_t idx = (size_t)k * nfit + i;
            double om = cfg.balanced ? bmat[idx] : 1.0;
            omega[idx] = om;
            z[idx] = rprobit_latent(rng, eta[idx], Ytr[idx], 1.0 / std::sqrt(om));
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
      // (2a) joint intercept draw: alpha | . ~ N(Pa^{-1} s, Pa^{-1}) with
      //      Pa = Sigma_alpha^{-1} + diag_k(sum_i omega_ik) and s_k = sum_i omega_ik (z_ik - f_ik - phi_ik).
      //      Sigma_alpha = sigma2 [(1 - varrho) I + varrho 11'] has eigenvalues Aeig (along 1)
      //      and Beig (on its complement), which give its inverse in closed form.
      {
        const int nk = k_hi - k_lo;
        std::vector<double> Omg(nk, 0.0), Sst(nk, 0.0);
        for (int k = k_lo; k < k_hi; k++) {
          const double* zk = &z[(size_t)k * nfit];
          const double* ok = &omega[(size_t)k * nfit];
          double* fsk = &fs_cache[(size_t)k * nfit];
          if (cfg.model == M_GLM) std::copy(linfit[k].begin(), linfit[k].end(), fsk);
          else {
            std::fill(fsk, fsk + nfit, 0.0);
            for (const auto& f : forests[k]) for (int i = 0; i < nfit; i++) fsk[i] += f.fit[i];
          }
          double sw = 0.0, sr = 0.0;
          for (int i = 0; i < nfit; i++) {
            const double ph = cfg.spatial() ? sp.phi[(size_t)k * L + (areafit[i] - 1)] : 0.0;
            sw += ok[i];
            sr += ok[i] * (zk[i] - fsk[i] - ph);
          }
          Omg[k - k_lo] = sw;
          Sst[k - k_lo] = sr;
        }
        std::vector<double> Pa((size_t)nk * nk, 0.0);
        const double vr = (nk > 1) ? as.varrho : 0.0;
        const double Aeig = as.sigma2 * (1.0 + (nk - 1) * vr);
        const double Beig = as.sigma2 * (1.0 - vr);
        const double d0 = 1.0 / Beig;
        const double off = (1.0 / Aeig - 1.0 / Beig) / nk;
        for (int a = 0; a < nk; a++)
          for (int b2 = 0; b2 < nk; b2++)
            Pa[(size_t)a * nk + b2] = (a == b2) ? (d0 + off + Omg[a]) : off;
        if (!chol_lower(Pa, nk)) die("alpha block: (Sigma_alpha^{-1} + Omega) not SPD");
        std::vector<double> mu = Sst;
        solve_lower(Pa, nk, mu);
        solve_upperT(Pa, nk, mu);
        std::vector<double> za(nk);
        for (int a = 0; a < nk; a++) za[a] = rng.norm();
        solve_upperT(Pa, nk, za);
        for (int k = k_lo; k < k_hi; k++) alpha[k] = mu[k - k_lo] + za[k - k_lo];
        // (2b) Sigma_alpha's two parameters (sigma_alpha^2, varrho): fixed when --assoc none;
        //      varrho is free only with component association and more than one outcome
        std::vector<double> ak(alpha.begin() + k_lo, alpha.begin() + k_hi);
        if (cfg.assoc == A_NONE) { as.sigma2 = SIGMA_ALPHA * SIGMA_ALPHA; as.varrho = 0.0; }
        else if (cfg.a_alpha == A_ALPHA && cfg.b_alpha == B_ALPHA)
          update_alpha_hyper(as, ak, rng, /*tie=*/cfg.comp_assoc() && nk > 1);
        else
          update_alpha_hyper_ab(as, ak, rng, cfg.comp_assoc() && nk > 1, cfg.a_alpha, cfg.b_alpha);
      }
      // (2c) mean block per outcome: glm draws beta from its Gaussian full conditional;
      //      BART updates each ensemble in turn on the partial residual of the others
      for (int k = k_lo; k < k_hi; k++) {
        const double* zk = &z[(size_t)k * nfit];
        const double* ok = &omega[(size_t)k * nfit];
        for (int i = 0; i < nfit; i++)
          phik[i] = cfg.spatial() ? sp.phi[(size_t)k * L + (areafit[i] - 1)] : 0.0;
        std::vector<double> fs(fs_cache.begin() + (size_t)k * nfit, fs_cache.begin() + (size_t)(k + 1) * nfit);
        if (cfg.model == M_GLM) {
          for (int i = 0; i < nfit; i++) target[i] = zk[i] - alpha[k] - phik[i];
          const int dd = NBETA;
          std::vector<double> P((size_t)dd * dd, 0.0), rhs(dd, 0.0);
          for (int a = 0; a < dd; a++) P[(size_t)a * dd + a] = 1.0 / (SIGMA_BETA * SIGMA_BETA);
          for (int i = 0; i < nfit; i++) {
            double w = ok[i], wt = w * target[i];
            for (int a = 0; a < dd; a++) {
              double xa = Xfit[(size_t)a * nfit + i];
              rhs[a] += wt * xa;
              double wxa = w * xa;
              for (int b2 = 0; b2 <= a; b2++) P[(size_t)a * dd + b2] += wxa * Xfit[(size_t)b2 * nfit + i];
            }
          }
          for (int a = 0; a < dd; a++) for (int b2 = a + 1; b2 < dd; b2++) P[(size_t)a * dd + b2] = P[(size_t)b2 * dd + a];
          if (!chol_lower(P, dd)) die("glm: posterior precision not SPD");
          std::vector<double> mu = rhs;
          solve_lower(P, dd, mu);
          solve_upperT(P, dd, mu);
          std::vector<double> zn(dd);
          for (int a = 0; a < dd; a++) zn[a] = rng.norm();
          solve_upperT(P, dd, zn);
          for (int a = 0; a < dd; a++) beta[k][a] = mu[a] + zn[a];
          for (int i = 0; i < nfit; i++) {
            double v = 0.0;
            for (int a = 0; a < dd; a++) v += Xfit[(size_t)a * nfit + i] * beta[k][a];
            linfit[k][i] = v;
          }
          fs = linfit[k];
        } else {
          std::vector<double> omk(ok, ok + nfit);
          for (auto& f : forests[k]) {
            for (int i = 0; i < nfit; i++) target[i] = zk[i] - alpha[k] - phik[i] - (fs[i] - f.fit[i]);
            std::vector<double> others_fit(nfit);
            for (int i = 0; i < nfit; i++) others_fit[i] = fs[i] - f.fit[i];
            forest_update(f, target, omk, MIN_NODE, rng);
            for (int i = 0; i < nfit; i++) fs[i] = others_fit[i] + f.fit[i];
          }
        }
        for (int i = 0; i < nfit; i++) fsum[(size_t)k * nfit + i] = fs[i];
      }
      // (2d) level-shift move (BART models, not pooled): eta is invariant
      if (cfg.level_move && cfg.model != M_GLM && !pooled) {
        const int nk = k_hi - k_lo;
        const double vr = (nk > 1) ? as.varrho : 0.0;
        const double Aeig = as.sigma2 * (1.0 + (nk - 1) * vr), Beig = as.sigma2 * (1.0 - vr);
        const double off = (1.0 / Aeig - 1.0 / Beig) / nk, dg = 1.0 / Beig + off;
        for (int k = k_lo; k < k_hi; k++)
          level_shift_move(k, alpha, k_lo, k_hi, forests[k], dg, off, &fsum[(size_t)k * nfit], nfit, rng);
      }
      // (3) areal block on the residual e = z - alpha - f, summarised per area as
      //     weights Om_l and weighted sums G_l
      if (cfg.spatial()) {
        for (int k = k_lo; k < k_hi; k++)
          for (int i = 0; i < nfit; i++) {
            size_t idx = (size_t)k * nfit + i;
            e[idx] = z[idx] - alpha[k] - fsum[idx];
          }
        if (cfg.rho_collapsed) {
          // collapsed scheme: rho | tau (phi integrated out), tau_k | rho (phi_k integrated
          // out), then phi_k exactly from its full conditional, then tau_k | phi_k
          const int nk = k_hi - k_lo;
          std::vector<std::vector<double>> OmK(nk), GK(nk);
          for (int k = k_lo; k < k_hi; k++) per_area_sums_one(omega, e, areafit, nfit, k, L, OmK[k - k_lo], GK[k - k_lo]);
          int acc = 0, prop = 0;
          if (cfg.shared_rho()) { acc += update_rho_phi_collapsed(sp, nb, k_lo, k_hi, OmK, GK, rng, Echol, EcholQ, cfg.rho_step); prop++; }
          else for (int k = k_lo; k < k_hi; k++) {
            std::vector<std::vector<double>> o1{OmK[k - k_lo]}, g1{GK[k - k_lo]};
            acc += update_rho_phi_collapsed(sp, nb, k, k + 1, o1, g1, rng, Echol, EcholQ, cfg.rho_step); prop++;
          }
          rho_adapt_step(acc, prop, s);
          // collapsed tau_k | rho (phi_k integrated out), adaptive RW on log tau2 during burn-in
          for (int k = k_lo; k < k_hi; k++) {
            const int a1 = update_tau_collapsed(sp.tau2[k], sp.rho[k], OmK[k - k_lo], GK[k - k_lo], nb, Echol, rng,
                                                tau_step[k], cfg.a_phi, cfg.b_phi);
            if (s > cfg.burnin) { tau_acc += a1; tau_prop++; }
            if (cfg.rho_adapt && s <= cfg.burnin) {
              tau_step[k] *= std::exp((1.0 / std::pow(1.0 + s, 0.6)) * (a1 - 0.35));
              tau_step[k] = std::min(std::max(tau_step[k], 0.005), 3.0);
            }
          }
          // exact phi_k draw at the current (rho, tau_k), then the conjugate tau_k | phi_k update
          for (int k = k_lo; k < k_hi; k++) {
            update_field_k_sp(&sp.phi[(size_t)k * L], sp.tau2[k], sp.rho[k], OmK[k - k_lo], GK[k - k_lo], nb, rng, CENTRE_FIELDS, Echol);
            if (cfg.a_phi == A_PHI && cfg.b_phi == B_PHI)
              update_tau_k(sp.tau2[k], &sp.phi[(size_t)k * L], sp.rho[k], nb, rng, CENTRE_FIELDS);
            else
              update_tau_k_ab(sp.tau2[k], &sp.phi[(size_t)k * L], sp.rho[k], nb, rng, CENTRE_FIELDS, cfg.a_phi, cfg.b_phi);
          }
        } else {
        // conditional scheme (the engine's): phi_k | rho, tau_k; tau_k | phi_k; then rho | phi
        for (int k = k_lo; k < k_hi; k++) {
          per_area_sums_one(omega, e, areafit, nfit, k, L, Om, Gl);
          if (cfg.dense)
            update_field_k(&sp.phi[(size_t)k * L], sp.tau2[k], sp.rho[k], Om, Gl, nb, rng, CENTRE_FIELDS);
          else
            update_field_k_sp(&sp.phi[(size_t)k * L], sp.tau2[k], sp.rho[k], Om, Gl, nb, rng, CENTRE_FIELDS, Echol);
          if (cfg.a_phi == A_PHI && cfg.b_phi == B_PHI)
            update_tau_k(sp.tau2[k], &sp.phi[(size_t)k * L], sp.rho[k], nb, rng, CENTRE_FIELDS);
          else
            update_tau_k_ab(sp.tau2[k], &sp.phi[(size_t)k * L], sp.rho[k], nb, rng, CENTRE_FIELDS, cfg.a_phi, cfg.b_phi);
        }
        rho_update(k_lo, k_hi, rng, s);
        }  // !rho_collapsed
      }
      // (4) refresh eta
      for (int k = k_lo; k < k_hi; k++)
        for (int i = 0; i < nfit; i++) {
          double ph = cfg.spatial() ? sp.phi[(size_t)k * L + (areafit[i] - 1)] : 0.0;
          eta[(size_t)k * nfit + i] = alpha[k] + fsum[(size_t)k * nfit + i] + ph;
        }
      auto t1 = std::chrono::steady_clock::now();
      if (s > cfg.burnin) sweep_time += std::chrono::duration<double>(t1 - t0).count();

      // (5) keep?  Everything below reads the state; the sampler stream is untouched.
      if (s > cfg.burnin && (s - cfg.burnin - 1) % cfg.thin == 0) {
        const int di = (s - cfg.burnin - 1) / cfg.thin;
        nkept++;
        // fitted probabilities, WAIC terms and scalar traces for the outcomes this
        // chain owns (pbart: one pooled coordinate whose n*K stacked rows are the K outcomes)
        for (int k = k_lo; k < k_hi; k++) {
          for (int i = 0; i < nfit; i++) {
            const size_t t = (size_t)k * nfit + i;
            const double et = eta[t];
            const double pv = inv_link(et, cfg.logit);
            pi_sum[t] += pv; pi_sq[t] += pv * pv; eta_sum[t] += et;
            const int y = Ytr[t];
            const double ll = loglik1(et, y, cfg.logit);
            w_lik[t] += std::exp(ll); w_ll[t] += ll; w_ll2[t] += ll * ll;
            const int kk = pooled ? (i / n) : k;
            ll_tr[(size_t)di * K + kk] += ll;
          }
        }
        for (int k = k_lo; k < k_hi; k++) {
          const int kk = pooled ? 0 : k;
          alpha_tr[(size_t)di * K + k] = alpha[k];
          if (pooled) for (int k2 = 1; k2 < K; k2++) alpha_tr[(size_t)di * K + k2] = alpha[kk];
        }
        sig2_tr[di] = as.sigma2;
        varrho_tr[di] = as.varrho;
        if (!pooled)
          for (int k = k_lo; k < k_hi; k++) {
            double m = 0.0;
            for (int i = 0; i < n; i++) m += fsum[(size_t)k * n + i];
            mu_tr[(size_t)di * K + k] = alpha[k] + m / n;
          }
        if (cfg.spatial())
          for (int k = k_lo; k < k_hi; k++) {
            const int kout0 = pooled ? 0 : k, kout1 = pooled ? K : k + 1;
            for (int ko = kout0; ko < kout1; ko++) {
              for (int l = 0; l < L; l++) phi_dr[(size_t)di * K * L + (size_t)ko * L + l] = (float)sp.phi[(size_t)k * L + l];
              tau_tr[(size_t)di * K + ko] = sp.tau2[k];
              rho_tr[(size_t)di * K + ko] = sp.rho[k];
            }
          }
        if (cfg.model == M_GLM)
          for (int k = k_lo; k < k_hi; k++)
            for (int a = 0; a < NBETA; a++) beta_tr[((size_t)di * K + k) * NBETA + a] = beta[k][a];

        // variance decomposition over training rows (not for pooled: one fit for all k)
        if (!pooled)
          for (int k = k_lo; k < k_hi; k++) {
            double* vd = &vdec[((size_t)di * K + k) * ncomp];
            auto varof = [&](const std::vector<double>& v) {
              double s1 = 0, s2 = 0; for (double x : v) { s1 += x; s2 += x * x; }
              double m = s1 / v.size(); return s2 / v.size() - m * m; };
            std::vector<double> buf(n);
            if (cfg.model == M_GLM) {
              for (int g = 1; g <= D.G + 1; g++) {
                std::fill(buf.begin(), buf.end(), 0.0);
                for (int a = 0; a < NBETA; a++) if (D.xgroup[a] == g)
                  for (int i = 0; i < n; i++) buf[i] += beta[k][a] * Xall[(size_t)a * n + i];
                vd[g - 1] = varof(buf);
              }
            } else {
              for (int c = 0; c < nens; c++) vd[c] = varof(forests[k][c].fit);
            }
            for (int i = 0; i < n; i++) buf[i] = cfg.spatial() ? sp.phi[(size_t)k * L + (area[i] - 1)] : 0.0;
            vd[ncomp_mean] = varof(buf);
            for (int i = 0; i < n; i++) buf[i] = eta[(size_t)k * n + i] - alpha[k];
            vd[ncomp_mean + 1] = varof(buf);
          }

        // test-set predictions
        if (ntest > 0) {
          for (int k = k_lo; k < k_hi; k++) {
            std::fill(acc_t.begin(), acc_t.end(), alpha[k]);
            if (cfg.model == M_GLM) {
              for (int i = 0; i < ntest; i++) {
                double v = 0.0;
                const double* xr = &XtR[(size_t)i * p];
                for (int a = 0; a < NBETA; a++) v += beta[k][a] * xr[a];
                acc_t[i] += v;
              }
            } else {
              for (const auto& f : forests[k])
                for (const auto& t : f.trees)
                  for (int i = 0; i < ntest; i++) acc_t[i] += tree_eval_point(t, &XtR[(size_t)i * p], f.cols);
            }
            if (cfg.spatial())
              for (int i = 0; i < ntest; i++) acc_t[i] += sp.phi[(size_t)k * L + (areat[i] - 1)];
            const int kout0 = pooled ? 0 : k, kout1 = pooled ? K : k + 1;
            for (int ko = kout0; ko < kout1; ko++)
              for (int i = 0; i < ntest; i++) {
                const double pv = inv_link(acc_t[i], cfg.logit);
                pit_sum[(size_t)ko * ntest + i] += pv;
                pit_sq[(size_t)ko * ntest + i] += pv * pv;
              }
          }
        }

        // one-way partial dependence on every pdp_every-th kept draw (joint and ibart
        // chains; training background rows).  For column j and grid value v, set
        // x_j = v in each background row, re-evaluate only the ensembles that use
        // column j, and average over rows (lin) their summed contribution and
        // (prob) the fitted probability with the row's alpha_k, other ensembles and phi.
        if (do_pdp && di % cfg.pdp_every == 0) {
          const int pi_ = di / cfg.pdp_every;
          const int B = (int)pdp_bg.size();
          std::vector<double> xrow(p);
          for (int k = k_lo; k < k_hi; k++) {
            // per background row: each ensemble's current fit and their sum f_k
            std::vector<double> ftot(B, 0.0);
            std::vector<std::vector<double>> fens(nens, std::vector<double>(B, 0.0));
            for (int b = 0; b < B; b++) {
              const int i = pdp_bg[b];
              for (int c = 0; c < nens; c++) { fens[c][b] = forests[k][c].fit[i]; ftot[b] += fens[c][b]; }
            }
            for (int j = 0; j < p; j++) {
              std::vector<int> ens_j;
              for (int c = 0; c < nens; c++)
                if (std::find(forests[k][c].cols.begin(), forests[k][c].cols.end(), j + 1) != forests[k][c].cols.end())
                  ens_j.push_back(c);
              for (int q = 0; q < QG; q++) {
                const double v = pdp_grid[(size_t)j * QG + q];
                double slin = 0.0, sprob = 0.0;
                for (int b = 0; b < B; b++) {
                  const int i = pdp_bg[b];
                  for (int jj = 0; jj < p; jj++) xrow[jj] = Xall[(size_t)jj * n + i];
                  xrow[j] = v;
                  double fj = 0.0, fj_old = 0.0;
                  for (int c : ens_j) {
                    for (const auto& t : forests[k][c].trees) fj += tree_eval_point(t, xrow.data(), forests[k][c].cols);
                    fj_old += fens[c][b];
                  }
                  slin += fj;
                  const double ph = cfg.spatial() ? sp.phi[(size_t)k * L + (area[i] - 1)] : 0.0;
                  sprob += inv_link(alpha[k] + ftot[b] - fj_old + fj + ph, cfg.logit);
                }
                const size_t o = (((size_t)pi_ * K + k) * p + j) * QG + q;
                pdp_lin[o] = (float)(slin / B);
                pdp_prob[o] = (float)(sprob / B);
              }
            }
          }
        }

        // per-row P(any of outcomes any_from..K) and expected count, and the
        // population-weighted aggregates (joint over k within the draw)
        if (!pooled && k_lo == 0 && k_hi == K && cfg.model != M_IBART) {
          for (int i = 0; i < n; i++) {
            double none = 1.0, cnt = 0.0;
            for (int k = cfg.any_from - 1; k < K; k++) { const double pv = inv_link(eta[(size_t)k * n + i], cfg.logit); none *= (1.0 - pv); cnt += pv; }
            any_sum[i] += 1.0 - none; cnt_sum[i] += cnt;
            if (naggr > 0) {
              const double w = aggw[i];
              double* a0 = &agg_tr[((size_t)di * (naggr + 1) + 0) * KA];
              double* ag = &agg_tr[((size_t)di * (naggr + 1) + aggid[i]) * KA];
              for (int k = 0; k < K; k++) { const double v = w * inv_link(eta[(size_t)k * n + i], cfg.logit); a0[k] += v; ag[k] += v; }
              a0[K] += w * (1.0 - none); ag[K] += w * (1.0 - none);
            }
          }
        }
        // two-way partial dependence (probability scale, background rows as for 1-D PDP)
        if (!p2pairs.empty() && di % cfg.pdp_every == 0) {
          np2++;
          const int B = std::min(n, cfg.pdp_bg);
          std::vector<double> xrow(p);
          for (size_t pi2 = 0; pi2 < p2pairs.size(); pi2++) {
            const int ja = p2pairs[pi2].first, jb = p2pairs[pi2].second;
            const auto& ga = p2gridA[pi2]; const auto& gb = p2gridB[pi2];
            for (int k = 0; k < K; k++) {
              std::vector<int> ens;
              for (int c = 0; c < nens; c++) {
                const auto& cc = forests[k][c].cols;
                if (std::find(cc.begin(), cc.end(), ja + 1) != cc.end() || std::find(cc.begin(), cc.end(), jb + 1) != cc.end()) ens.push_back(c);
              }
              for (size_t a = 0; a < ga.size(); a++)
                for (size_t b = 0; b < gb.size(); b++) {
                  double sprob = 0.0;
                  for (int bb = 0; bb < B; bb++) {
                    const int i = pdp_bg.empty() ? bb : pdp_bg[bb];
                    for (int jj = 0; jj < p; jj++) xrow[jj] = Xall[(size_t)jj * n + i];
                    xrow[ja] = ga[a]; xrow[jb] = gb[b];
                    double fnew = 0.0, fold = 0.0;
                    for (int c : ens) { for (const auto& t : forests[k][c].trees) fnew += tree_eval_point(t, xrow.data(), forests[k][c].cols); fold += forests[k][c].fit[i]; }
                    const double ph = cfg.spatial() ? sp.phi[(size_t)k * L + (area[i] - 1)] : 0.0;
                    sprob += inv_link(eta[(size_t)k * n + i] - ph - fold + fnew + ph, cfg.logit);
                  }
                  p2out[pi2].push_back((float)(sprob / B));
                }
            }
          }
        }
        // posterior predictive replicate of Y; stores replicated prevalences and
        // pairwise co-detection rates
        if (do_ppc && k_lo == 0 && k_hi == K) {
          double* pp = &ppc_tr[(size_t)di * (K + npair)];
          std::vector<uint8_t> yr((size_t)K * n);
          for (int k = 0; k < K; k++)
            for (int i = 0; i < n; i++) yr[(size_t)k * n + i] = (ppc_rng.unif() < inv_link(eta[(size_t)k * n + i], cfg.logit)) ? 1 : 0;
          for (int k = 0; k < K; k++) {
            int c = 0; for (int i = 0; i < n; i++) c += yr[(size_t)k * n + i];
            pp[k] = (double)c / n;
          }
          int q = K;
          for (int a = 0; a < K; a++) for (int b = a + 1; b < K; b++) {
            int c = 0; for (int i = 0; i < n; i++) c += yr[(size_t)a * n + i] & yr[(size_t)b * n + i];
            pp[q++] = (double)c / n;
          }
        }
      }
      if (s % 500 == 0) {   // progress line
        std::fprintf(stderr, "[%s/%s fold %d] sweep %d/%d  %.3f s/sweep  rho %.3f step %.3f\n",
                     model_name(cfg.model).c_str(), assoc_name(cfg.assoc).c_str(), cfg.fold, s, cfg.niter,
                     std::chrono::duration<double>(t1 - t0).count(), sp.rho[k_lo], cfg.rho_step);
      }
    }
    if (nkept != S) die("internal: kept-draw count mismatch");
  };

  // ibart: one independent chain per outcome, each with its own seed; otherwise one joint chain
  if (cfg.model == M_IBART) {
    const double step0 = cfg.rho_step;
    for (int k = 0; k < K; k++) {
      cfg.rho_step = step0;
      RNG rng_k(static_cast<uint64_t>(cfg.seed + 1000003LL * (k + 1)));
      run_chain(k, k + 1, rng_k);
    }
  } else {
    RNG rng(static_cast<uint64_t>(cfg.seed));
    run_chain(0, Kchain, rng);
  }
  const double runtime = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

  // =========================================================================
  // outputs
  // =========================================================================
  std::error_code ec;
  std::filesystem::create_directories(cfg.out, ec);
  if (ec) die("cannot create " + cfg.out);
  const std::string O = cfg.out + "/";
  const int TD = cfg.trace_digits;
  const std::string mstr = model_name(cfg.model), astr = assoc_name(cfg.assoc);

  { // run info
    std::ofstream f(O + "run_info.csv");
    f << "key,value\n";
    f << "model," << mstr << "\nlink," << (cfg.logit ? "logit" : "probit") << "\nassoc," << astr << "\nweight," << (cfg.balanced ? "balanced" : "none") << "\n";
    f << "n_train," << n << "\nn_test," << ntest << "\nK," << K << "\nL," << L << "\np," << p << "\nG," << D.G << "\n";
    f << "niter," << cfg.niter << "\nburnin," << cfg.burnin << "\nthin," << cfg.thin << "\nS," << S << "\n";
    f << "seed," << cfg.seed << "\nfold," << cfg.fold << "\ntotal_sd," << cfg.total_sd << "\n";
    f << "a_alpha," << cfg.a_alpha << "\nb_alpha," << cfg.b_alpha << "\na_phi," << cfg.a_phi << "\nb_phi," << cfg.b_phi
      << "\nbeta_mix," << cfg.beta_mix << "\n";
    f << "spatial_solver," << (cfg.dense ? "dense" : "sparse") << "\n";
    f << "rho_update," << (cfg.rho_collapsed ? "collapsed_blocked" : "conditional") << "\n";
    f << "level_move," << cfg.level_move << "\n";
    if (cfg.spatial() && !cfg.dense) f << "envelope_nnz," << Echol.nnz_env << "\n";
    f << "rho_step_final," << fmt(cfg.rho_step, 6) << "\n";
    f << "rho_accept_rate," << (rho_prop ? fmt((double)rho_acc / rho_prop, 6) : "NA") << "\n";
    f << "tau_collapsed_accept_rate," << (tau_prop ? fmt((double)tau_acc / tau_prop, 6) : "NA") << "\n";
    f << "runtime_s," << fmt(runtime, 6) << "\n";
    f << "s_per_sweep_kept," << fmt(sweep_time / std::max(1, cfg.niter - cfg.burnin), 6) << "\n";
    for (size_t c = 0; c < specs.size(); c++)
      f << "ensemble_" << specs[c].name << "," << specs[c].ntree << " trees; leaf sd " << fmt(std::sqrt(specs[c].tau2), 6)
        << "; " << specs[c].cols.size() << " cols\n";
  }
  { // scalar traces
    std::ofstream f(O + "trace.csv");
    f << "draw";
    for (int k = 0; k < K; k++) f << ",alpha_" << k + 1;
    f << ",sigma2_alpha,varrho";
    for (int k = 0; k < K; k++) f << ",rho_" << k + 1;
    for (int k = 0; k < K; k++) f << ",tau2_" << k + 1;
    for (int k = 0; k < K; k++) f << ",loglik_" << k + 1;
    for (int k = 0; k < K; k++) f << ",mu_" << k + 1;
    f << "\n";
    for (int s = 0; s < S; s++) {
      f << s + 1;
      for (int k = 0; k < K; k++) f << "," << fmt(alpha_tr[(size_t)s * K + k], TD);
      f << "," << fmt(sig2_tr[s], TD) << "," << fmt(varrho_tr[s], TD);
      for (int k = 0; k < K; k++) f << "," << fmt(rho_tr[(size_t)s * K + k], TD);
      for (int k = 0; k < K; k++) f << "," << fmt(tau_tr[(size_t)s * K + k], TD);
      for (int k = 0; k < K; k++) f << "," << fmt(ll_tr[(size_t)s * K + k], TD);
      for (int k = 0; k < K; k++) f << "," << fmt(mu_tr[(size_t)s * K + k], TD);
      f << "\n";
    }
  }
  const double Sd = std::max(1, S);
  { // fitted probabilities on training rows (wide), with original row ids
    std::ofstream f(O + "fitted_train.csv");
    f << "row";
    for (int k = 0; k < K; k++) f << ",pi_" << k + 1;
    for (int k = 0; k < K; k++) f << ",sd_" << k + 1;
    for (int k = 0; k < K; k++) f << ",eta_" << k + 1;
    f << "\n";
    for (int i = 0; i < n; i++) {
      f << tr[i] + 1;
      for (int k = 0; k < K; k++) f << "," << fmt(pi_sum[(size_t)k * n + i] / Sd, 7);
      for (int k = 0; k < K; k++) {
        double m = pi_sum[(size_t)k * n + i] / Sd;
        f << "," << fmt(std::sqrt(std::max(0.0, pi_sq[(size_t)k * n + i] / Sd - m * m)), 5);
      }
      for (int k = 0; k < K; k++) f << "," << fmt(eta_sum[(size_t)k * n + i] / Sd, 6);
      f << "\n";
    }
  }
  if (ntest > 0) {   // held-out rows: posterior mean and sd of pi, and the observed y
    std::ofstream f(O + "pred_test.csv");
    f << "row";
    for (int k = 0; k < K; k++) f << ",pi_" << k + 1;
    for (int k = 0; k < K; k++) f << ",sd_" << k + 1;
    for (int k = 0; k < K; k++) f << ",y_" << k + 1;
    f << "\n";
    for (int i = 0; i < ntest; i++) {
      f << te[i] + 1;
      for (int k = 0; k < K; k++) f << "," << fmt(pit_sum[(size_t)k * ntest + i] / Sd, TD);
      for (int k = 0; k < K; k++) {
        double m = pit_sum[(size_t)k * ntest + i] / Sd;
        f << "," << fmt(std::sqrt(std::max(0.0, pit_sq[(size_t)k * ntest + i] / Sd - m * m)), 5);
      }
      for (int k = 0; k < K; k++) f << "," << (int)Yte[(size_t)k * ntest + i];
      f << "\n";
    }
  }
  { // WAIC per outcome (training rows): lppd = sum_i log mean_s p(y_ik | draw s),
    // p_waic = sum_i var_s log p(y_ik | draw s)
    std::ofstream f(O + "waic.csv");
    f << "outcome,lppd,p_waic,elpd_waic,waic\n";
    for (int k = 0; k < K; k++) {
      double lppd = 0, pw = 0;
      for (int i = 0; i < n; i++) {
        const size_t t = (size_t)k * n + i;
        lppd += std::log(w_lik[t] / Sd);
        const double m = w_ll[t] / Sd;
        pw += (S > 1) ? (w_ll2[t] - Sd * m * m) / (Sd - 1) : 0.0;
      }
      f << k + 1 << "," << fmt(lppd, 10) << "," << fmt(pw, 8) << "," << fmt(lppd - pw, 10) << "," << fmt(-2 * (lppd - pw), 10) << "\n";
    }
  }
  if (cfg.spatial() && S > 0) { // areal-effect summaries
    std::ofstream f(O + "phi_summary.csv");
    f << "outcome,area,mean,sd,q025,q10,q50,q90,q975,p_pos\n";
    std::vector<double> v(S);
    for (int k = 0; k < K; k++)
      for (int l = 0; l < L; l++) {
        double s1 = 0, s2 = 0; int pos = 0;
        for (int s = 0; s < S; s++) { v[s] = phi_dr[(size_t)s * K * L + (size_t)k * L + l]; s1 += v[s]; s2 += v[s] * v[s]; pos += v[s] > 0; }
        std::sort(v.begin(), v.end());
        const double m = s1 / S;
        f << k + 1 << "," << l + 1 << "," << fmt(m, 6) << "," << fmt(std::sqrt(std::max(0.0, s2 / S - m * m)), 6)
          << "," << fmt(quantile7(v, 0.025), 6) << "," << fmt(quantile7(v, 0.10), 6) << "," << fmt(quantile7(v, 0.5), 6)
          << "," << fmt(quantile7(v, 0.90), 6) << "," << fmt(quantile7(v, 0.975), 6) << "," << fmt((double)pos / S, 5) << "\n";
      }
    if (cfg.save_phi) {   // raw float32 array, layout [draw][outcome][area]
      std::ofstream b(O + "phi_draws.f32", std::ios::binary);
      b.write(reinterpret_cast<const char*>(phi_dr.data()), phi_dr.size() * sizeof(float));
    }
  }
  if (!pooled) { // variance decomposition draws
    std::ofstream f(O + "vardec.csv");
    f << "draw,outcome,component,variance\n";
    std::vector<std::string> cname;
    if (cfg.model == M_GLM) { for (int g = 1; g <= D.G + 1; g++) cname.push_back(g <= D.G ? "group" + std::to_string(g) : "base"); }
    else for (auto& es : specs) cname.push_back(es.name);
    cname.push_back("phi"); cname.push_back("eta_minus_alpha");
    for (int s = 0; s < S; s++)
      for (int k = 0; k < K; k++)
        for (int c = 0; c < ncomp; c++)
          f << s + 1 << "," << k + 1 << "," << cname[c] << "," << fmt(vdec[((size_t)s * K + k) * ncomp + c], 6) << "\n";
  }
  if (cfg.model == M_GLM && S > 0) {
    std::ofstream f(O + "beta_summary.csv");
    f << "outcome,col,name,mean_std,sd_std,q025_std,q975_std,p_pos\n";
    std::vector<double> v(S);
    for (int k = 0; k < K; k++)
      for (int a = 0; a < NBETA; a++) {
        double s1 = 0; int pos = 0;
        for (int s = 0; s < S; s++) { v[s] = beta_tr[((size_t)s * K + k) * NBETA + a]; s1 += v[s]; pos += v[s] > 0; }
        std::sort(v.begin(), v.end());
        double m = s1 / S, s2 = 0; for (double x : v) s2 += (x - m) * (x - m);
        f << k + 1 << "," << a + 1 << "," << D.xname[a] << "," << fmt(m, 6) << "," << fmt(std::sqrt(s2 / std::max(1, S - 1)), 6)
          << "," << fmt(quantile7(v, 0.025), 6) << "," << fmt(quantile7(v, 0.975), 6) << "," << fmt((double)pos / S, 5) << "\n";
      }
  }
  if (do_pdp && npdp > 0) {
    std::ofstream f(O + "pdp_draws.csv");
    f << "pdraw,outcome,col,name,q,x_raw,lin,prob\n";
    for (int d = 0; d < npdp; d++)
      for (int k = 0; k < K; k++)
        for (int j = 0; j < p; j++)
          for (int q = 0; q < QG; q++) {
            const size_t o = (((size_t)d * K + k) * p + j) * QG + q;
            f << d + 1 << "," << k + 1 << "," << j + 1 << "," << D.xname[j] << "," << q + 1 << ","
              << fmt(pdp_grid[(size_t)j * QG + q] * csd[j] + cmean[j], 6) << "," << fmt(pdp_lin[o], 6) << "," << fmt(pdp_prob[o], 6) << "\n";
          }
  }
  if (!p2pairs.empty() && np2 > 0) {
    std::ofstream f(O + "pdp2_draws.csv");
    f << "pair,colA,colB,pdraw,outcome,a,b,xA,xB,prob\n";
    for (size_t pi2 = 0; pi2 < p2pairs.size(); pi2++) {
      const int ja = p2pairs[pi2].first, jb = p2pairs[pi2].second;
      const auto& ga = p2gridA[pi2]; const auto& gb = p2gridB[pi2];
      size_t t = 0;
      for (int d = 0; d < np2; d++) for (int k = 0; k < K; k++)
        for (size_t a = 0; a < ga.size(); a++) for (size_t b = 0; b < gb.size(); b++, t++)
          f << pi2 + 1 << "," << D.xname[ja] << "," << D.xname[jb] << "," << d + 1 << "," << k + 1 << "," << a + 1 << "," << b + 1 << ","
            << fmt(ga[a] * csd[ja] + cmean[ja], 6) << "," << fmt(gb[b] * csd[jb] + cmean[jb], 6) << "," << fmt(p2out[pi2][t], 6) << "\n";
    }
  }
  if (naggr > 0) {
    std::ofstream f(O + "agg_draws.csv");
    f << "draw,group,outcome,weighted_expected\n";
    for (int s = 0; s < S; s++) for (int g = 0; g <= naggr; g++) for (int k = 0; k < KA; k++)
      f << s + 1 << "," << g << "," << k + 1 << "," << fmt(agg_tr[((size_t)s * (naggr + 1) + g) * KA + k], 8) << "\n";
  }
  if (!pooled && cfg.model != M_IBART) {
    std::ofstream f(O + "any_train.csv");
    f << "row,p_any,e_count\n";
    for (int i = 0; i < n; i++) f << tr[i] + 1 << "," << fmt(any_sum[i] / Sd, 7) << "," << fmt(cnt_sum[i] / Sd, 7) << "\n";
  }
  if (do_ppc && S > 0) {
    std::ofstream f(O + "ppc_draws.csv");
    f << "draw";
    for (int k = 0; k < K; k++) f << ",prev_" << k + 1;
    for (int a = 0; a < K; a++) for (int b = a + 1; b < K; b++) f << ",co_" << a + 1 << "_" << b + 1;
    f << "\n";
    for (int s = 0; s < S; s++) {
      f << s + 1;
      for (int c = 0; c < K + npair; c++) f << "," << fmt(ppc_tr[(size_t)s * (K + npair) + c], 6);
      f << "\n";
    }
  }
  std::fprintf(stderr, "done: %s/%s fold %d  S=%d  runtime %.1f s  (%.3f s/sweep)  rho acc %.3f\n",
               mstr.c_str(), astr.c_str(), cfg.fold, S, runtime, sweep_time / std::max(1, cfg.niter - cfg.burnin),
               rho_prop ? (double)rho_acc / rho_prop : NAN);
  return 0;
}
#endif  // APP_NO_MAIN
