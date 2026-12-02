"""analysis.py: model-based tables and figures for the main SG-BART UCMR 5 fit.

    python3 analysis.py [FIT_DIR_GLOB]      default: ../fits/main/c*

Pools the chains written by app_fit (run_info.csv, trace.csv, vardec.csv,
fitted_train.csv, waic.csv, phi_draws.f32 or phi_summary.csv, pdp_draws.csv,
ppc_draws.csv) with the analysis data in ../data/, and writes report/tables/*.tex,
report/figures/*.{pdf,png} and report/cache/analysis.json.  Sections: global
parameters and convergence diagnostics, variance decomposition, partial
dependence, areal effects, fit / calibration / WAIC, posterior predictive checks,
MCMC settings.  load, data, write_table and pooled_fit are reused by policy.py
and prediction.py.
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

import alib
import style

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "data")
T = os.path.join(HERE, "tables"); F = os.path.join(HERE, "figures"); C = os.path.join(HERE, "cache")
for d in (T, F, C):
    os.makedirs(d, exist_ok=True)
style.setup()
OUT = style.OUTCOMES
K = len(OUT)
COMPS = ["group1", "group2", "group3", "group4", "int", "base", "phi"]   # vardec.csv components
CACHE = {}                                                               # -> cache/analysis.json


def fmt(v, d=3):
    """d decimals; scientific notation for very small or large magnitudes; '--' if missing."""
    if v is None or not np.isfinite(v):
        return "--"
    a = abs(v)
    if a != 0 and (a < 10 ** (-d) or a >= 1e4):
        return f"{v:.2e}"
    return f"{v:.{d}f}"


def write_table(name, header, rows, align=None, groups=None):
    """booktabs table; groups = {row_index: 'label'} inserts a midrule + label row."""
    ncol = len(header)
    align = align or ("l" + "r" * (ncol - 1))
    with open(os.path.join(T, name + ".tex"), "w") as f:
        f.write("\\begin{tabular}{@{}" + align + "@{}}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n")
        for i, r in enumerate(rows):
            if groups and i in groups:
                if i > 0:
                    f.write("\\midrule\n")
                f.write(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{groups[i]}}}}} \\\\\n")
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


# =============================================================================
# load
# =============================================================================
def load(dirs):
    """Read one app_fit output directory per chain into a dict of arrays."""
    ch = []
    for d in dirs:
        c = {"dir": d, "info": alib.read_kv(os.path.join(d, "run_info.csv")),
             "trace": alib.read_csv(os.path.join(d, "trace.csv"))}
        vh, vr = alib.read_csv(os.path.join(d, "vardec.csv"), numeric=False)
        S = int(c["info"]["S"])
        vd = np.full((S, K, len(COMPS) + 1), np.nan)
        cidx = {nm: j for j, nm in enumerate(COMPS + ["eta_minus_alpha"])}
        for r in vr:
            vd[int(r[0]) - 1, int(r[1]) - 1, cidx[r[2]]] = float(r[3])
        c["vardec"] = vd
        c["fit"] = alib.read_csv(os.path.join(d, "fitted_train.csv"))
        c["waic"] = alib.read_csv(os.path.join(d, "waic.csv"))
        pf = os.path.join(d, "phi_draws.f32")
        L = int(c["info"]["L"])
        if os.path.exists(pf):
            c["phi"] = np.fromfile(pf, dtype=np.float32).reshape(S, K, L)
        else:
            c["phi_summary"] = alib.read_csv(os.path.join(d, "phi_summary.csv"))
        if os.path.exists(os.path.join(d, "pdp_draws.csv")):
            c["pdp"] = alib.read_csv(os.path.join(d, "pdp_draws.csv"))
        if os.path.exists(os.path.join(d, "ppc_draws.csv")):
            c["ppc"] = alib.read_csv(os.path.join(d, "ppc_draws.csv"))
        ch.append(c)
    return ch


def data():
    """Y, area index, county table, 0-based adjacency edges and groups.csv rows."""
    Yh, Yr = alib.read_csv(os.path.join(D, "Y.csv"), numeric=False)
    Y = np.array(Yr, int)
    area = np.array([int(r[0]) for r in alib.read_csv(os.path.join(D, "area.csv"), numeric=False)[1]])
    ch, cr = alib.read_csv(os.path.join(D, "counties.csv"), numeric=False)
    ci = {h: j for j, h in enumerate(ch)}
    cty = dict(lon=np.array([float(r[ci["lon"]]) for r in cr]), lat=np.array([float(r[ci["lat"]]) for r in cr]),
               state=np.array([r[ci["state"]] for r in cr]), name=[r[ci["name"]] for r in cr],
               fips=[r[ci["fips"]] for r in cr], nsys=np.array([int(r[ci["n_systems"]]) for r in cr]))
    edges = []
    with open(os.path.join(D, "adjacency.csv")) as f:
        next(f)
        for line in f:
            a, b = map(int, line.split(",")); edges.append((a - 1, b - 1))
    gh, gr = alib.read_csv(os.path.join(D, "groups.csv"), numeric=False)
    return Y, area, cty, np.array(edges), gr


def stack(ch, col):
    """(chains, draws) array of one trace.csv column."""
    return np.vstack([c["trace"][col] for c in ch])


# =============================================================================
# 1. global parameters
# =============================================================================
def params_table(ch):
    """tab_params: posterior summaries, R-hat and bulk/tail ESS of the scalar parameters."""
    rows, groups, cache = [], {}, {}
    def add(label, x, key):
        s = alib.post_summary(x)
        rh, eb, et = alib.rhat(x), alib.ess_bulk(x), alib.ess_tail(x)
        cache[key] = dict(s, rhat=rh, ess_bulk=eb, ess_tail=et)
        f_ = (lambda v: f"{v:,.1f}") if abs(s["mean"]) >= 1e3 else fmt
        rows.append([label, f_(s["mean"]), f_(s["sd"]), f_(s["q025"]), f_(s["q975"]),
                     fmt(rh, 3), f"{eb:.0f}" if np.isfinite(eb) else "--", f"{et:.0f}" if np.isfinite(et) else "--"])
    groups[0] = "Areal and component association"
    add("$\\rho$ (DAGAR, shared)", stack(ch, "rho_1"), "rho")
    add("$\\varrho$ (component association)", stack(ch, "varrho"), "varrho")
    add("$\\sigma^2_\\alpha$", stack(ch, "sigma2_alpha"), "sigma2_alpha")
    groups[len(rows)] = "Areal variance $\\tau^2_k$"
    for k in range(K):
        add(f"$\\tau^2$ {OUT[k]}", stack(ch, f"tau2_{k + 1}"), f"tau2_{k + 1}")
    groups[len(rows)] = "Intercept $\\alpha_k$"
    for k in range(K):
        add(f"$\\alpha$ {OUT[k]}", stack(ch, f"alpha_{k + 1}"), f"alpha_{k + 1}")
    groups[len(rows)] = "Identified level $\\mu_k=\\alpha_k+n^{-1}\\sum_i f_k(\\mathbf{x}_i)$"
    for k in range(K):
        add(f"$\\mu$ {OUT[k]}", stack(ch, f"mu_{k + 1}"), f"mu_{k + 1}")
    ll = np.stack([sum(c["trace"][f"loglik_{k + 1}"] for k in range(K)) for c in ch])
    groups[len(rows)] = "Log-likelihood"
    add("$\\sum_{i,k}\\log p(y_{ik}\\mid\\eta_{ik})$", ll, "loglik")
    write_table("tab_params", ["Parameter", "Mean", "SD", "2.5\\%", "97.5\\%", "$\\hat R$", "ESS$_\\mathrm{bulk}$",
                               "ESS$_\\mathrm{tail}$"], rows, groups=groups)
    CACHE["params"] = cache


def trace_figure(ch):
    """fig_traces: per-chain traces of the scalar parameters."""
    cols = [("rho_1", "$\\rho$"), ("varrho", "$\\varrho$"), ("sigma2_alpha", "$\\sigma^2_\\alpha$"), ("loglik", "log-likelihood")]
    cols += [(f"tau2_{k + 1}", f"$\\tau^2$ {OUT[k]}") for k in range(K)]
    cols += [(f"mu_{k + 1}", f"$\\mu$ {OUT[k]}") for k in range(K)]
    nr = int(np.ceil(len(cols) / 4))
    fig, axs = plt.subplots(nr, 4, figsize=(7.4, 1.25 * nr), sharex=True)
    for ax, (c, lab) in zip(axs.ravel(), cols):
        for j, chn in enumerate(ch):
            y = sum(chn["trace"][f"loglik_{k + 1}"] for k in range(K)) if c == "loglik" else chn["trace"][c]
            ax.plot(np.arange(1, len(y) + 1), y, lw=0.45, color=style.SLOT[j], alpha=0.9, label=f"chain {j + 1}")
        ax.set_title(lab, fontsize=7.5, loc="left", fontweight="normal")
        ax.tick_params(labelsize=6)
    for ax in axs.ravel()[len(cols):]:
        ax.axis("off")
    flat = axs.ravel()
    for cidx in range(4):
        last = max(i for i in range(len(cols)) if i % 4 == cidx)
        flat[last].tick_params(labelbottom=True)
        flat[last].set_xlabel("Kept draw", fontsize=7)
    h, l = axs.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(ch), bbox_to_anchor=(0.5, 1.01), fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    style.save(fig, os.path.join(F, "fig_traces"))


def density_figure(ch):
    """fig_hyper_posteriors: posterior histograms of rho, varrho, sigma_alpha^2 with their priors."""
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2))
    specs = [("rho_1", "$\\rho$", (0, 1), lambda x: np.ones_like(x)),
             ("varrho", "$\\varrho$", (-1 / (K - 1), 1), lambda x: np.full_like(x, 1 / (1 + 1 / (K - 1)))),
             ("sigma2_alpha", "$\\sigma^2_\\alpha$", None, None)]
    for ax, (c, lab, rng, prior) in zip(axs, specs):
        x = stack(ch, c).ravel()
        lo, hi = (np.quantile(x, 0.001), np.quantile(x, 0.999)) if c != "sigma2_alpha" else (0, np.quantile(x, 0.99))
        ax.hist(x, bins=60, range=(lo, hi), density=True, color=style.OURS, alpha=0.85, label="posterior")
        grid = np.linspace(lo, hi, 400)
        if prior is not None:
            ax.plot(grid, prior(grid), color=style.MUTED, lw=1.2, label="prior")
        else:   # sigma_alpha^{-2} ~ Gamma(a_alpha, rate b_alpha)  =>  IG(a_alpha, b_alpha) density
            ab = {(float(c["info"]["a_alpha"]), float(c["info"]["b_alpha"])) for c in ch}
            if len(ab) != 1:
                sys.exit(f"chains disagree on the sigma_alpha prior: {sorted(ab)}")
            a, b = ab.pop()
            g = grid[grid > 0]
            ax.plot(g, b ** a / math.gamma(a) * g ** (-a - 1) * np.exp(-b / g), color=style.MUTED, lw=1.2, label="prior")
        ax.set_title(lab, loc="left")
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
    axs[0].legend(loc="upper right")
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_hyper_posteriors"))


def tau_mu_figure(ch):
    """fig_tau_mu: 50% and 95% intervals of tau_k^2 and of the identified level mu_k."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    yy = np.arange(K)[::-1]
    for ax, pre, lab in ((a1, "tau2", "$\\tau^2_k$ (areal variance)"), (a2, "mu", "$\\mu_k$ (identified level, probit scale)")):
        for i, k in zip(yy, range(K)):
            x = stack(ch, f"{pre}_{k + 1}").ravel()
            q = np.quantile(x, [0.025, 0.25, 0.5, 0.75, 0.975])
            ax.plot([q[0], q[4]], [i, i], color=style.OURS, lw=1.0)
            ax.plot([q[1], q[3]], [i, i], color=style.OURS, lw=3.2, solid_capstyle="round")
            ax.plot(q[2], i, "o", color="white", mec=style.OURS, mew=1.2, ms=4.5)
        ax.set_title(lab, loc="left")
        ax.grid(axis="y", visible=False)
    a1.set_yticks(yy); a1.set_yticklabels(OUT)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_tau_mu"))


# =============================================================================
# 2. variance decomposition (group importance)
# =============================================================================
def vardec(ch):
    """tab_vardec, tab_topgroup, fig_vardec: per-draw shares of the summed component variances
    (empirical variance over training rows of each ensemble fit and of phi), and the posterior
    probability that each exposure group has the largest share."""
    V = np.concatenate([c["vardec"] for c in ch], axis=0)      # S x K x (7 + total)
    comp = V[:, :, :len(COMPS)]
    share = comp / comp.sum(axis=2, keepdims=True)
    mean = share.mean(0); lo = np.quantile(share, 0.025, 0); hi = np.quantile(share, 0.975, 0)
    top = np.zeros((K, len(COMPS)))
    for k in range(K):
        am = np.argmax(share[:, k, :4], axis=1)          # top exposure GROUP per draw
        for g in range(4):
            top[k, g] = np.mean(am == g)
    rows = []
    for k in range(K):
        rows.append([OUT[k]] + [f"{100 * mean[k, j]:.1f} ({100 * lo[k, j]:.1f}, {100 * hi[k, j]:.1f})" for j in range(len(COMPS))])
    write_table("tab_vardec", ["Outcome"] + [style.COMP_LABELS[c].replace(" (all columns)", "") for c in COMPS], rows,
                align="l" + "r" * len(COMPS))
    rows2 = [[OUT[k]] + [f"{top[k, g]:.2f}" for g in range(4)] for k in range(K)]
    write_table("tab_topgroup", ["Outcome"] + [style.COMP_LABELS[f"group{g + 1}"] for g in range(4)], rows2)
    CACHE["vardec"] = dict(mean=mean.tolist(), lo=lo.tolist(), hi=hi.tolist(), p_top_group=top[:, :4].tolist())
    # figure: stacked shares + heatmap of exposure-group shares
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    cols = [style.SLOT[0], style.SLOT[1], style.SLOT[2], style.SLOT[3], "#b9b8b3", "#d8d7d2", style.SLOT[6]]
    yy = np.arange(K)[::-1]
    left = np.zeros(K)
    for j, c in enumerate(COMPS):
        a1.barh(yy, 100 * mean[:, j], left=100 * left, height=0.66, color=cols[j], edgecolor="white", linewidth=1.0,
                label=style.COMP_LABELS[c])
        left += mean[:, j]
    a1.set_yticks(yy); a1.set_yticklabels(OUT); a1.set_xlim(0, 100); a1.set_xlabel("Posterior mean share of component variance (%)")
    a1.grid(axis="y", visible=False)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=6.5)
    a1.set_title("Share of summed component variance", loc="left")
    im = a2.imshow(100 * mean[:, :4], cmap=style.SEQ, vmin=0, vmax=max(1, 100 * mean[:, :4].max()), aspect="auto")
    for k in range(K):
        for g in range(4):
            v = 100 * mean[k, g]
            a2.text(g, k, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 * 100 * mean[:, :4].max() else style.INK)
    a2.set_xticks(range(4)); a2.set_xticklabels(["G1", "G2", "G3", "G4"]); a2.set_yticks(range(K)); a2.set_yticklabels(OUT)
    a2.grid(False)
    a2.set_title("Exposure-group share (%)", loc="left")
    cb = fig.colorbar(im, ax=a2, shrink=0.8, pad=0.02); cb.outline.set_visible(False)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_vardec"))


# =============================================================================
# 3. partial dependence
# =============================================================================
def pdp_panel(ax, x, Yd, centre=False):
    """One PDP panel from draws x grid values Yd.  Duplicate grid values (covariates
    with <= 15 distinct values are padded with their last value) are removed first;
    centring (if asked) is over the DISTINCT grid values; two-valued covariates are
    drawn as points with 95% intervals."""
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter
    xr = np.round(np.asarray(x, float), 6) + 0.0      # back-transformed grid: drop float residue (e.g. 1e-171)
    ux, ui = np.unique(xr, return_index=True)
    y = Yd[:, ui]
    if centre:
        y = y - y.mean(axis=1, keepdims=True)
    m = y.mean(0); lo = np.quantile(y, 0.025, 0); hi = np.quantile(y, 0.975, 0)
    if centre:
        ax.axhline(0, color=style.MUTED, lw=0.5)
    if len(ux) <= 2:
        pos = np.arange(len(ux))                       # categorical positions, actual values as labels
        ax.errorbar(pos, m, yerr=np.vstack([m - lo, hi - m]), fmt="o", color=style.OURS, ms=3, lw=1.0, capsize=0)
        ax.set_xlim(-0.6, len(ux) - 0.4)
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{v:g}" for v in ux])
    else:
        ax.fill_between(ux, lo, hi, color=style.OURS, alpha=0.22, lw=0)
        ax.plot(ux, m, color=style.OURS, lw=1.0, marker=".", ms=2.2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=2, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ticks = [t for t in ax.get_xticks() if ux.min() - 1e-9 <= t <= ux.max() + 1e-9]
        if any(len(f"{t:g}") >= 4 for t in ticks):
            ax.tick_params(axis="x", labelrotation=40)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.tick_params(labelsize=6, length=1.5, pad=1)


def pdp(ch, gr):
    """Partial dependence: fig_pdp_heatmap and tab_pdp_top (range of the probability-scale PDP
    over the grid, a covariate-importance summary), fig_pdp_matrix (top covariates), and
    fig_pdp_group1..5 (centred probit-scale PDPs of every covariate)."""
    if not all("pdp" in c for c in ch):
        return
    names = {int(r_i) + 1: r[0] for r_i, r in enumerate(gr)}
    grp = {int(r_i) + 1: int(r[1]) for r_i, r in enumerate(gr)}
    P = [c["pdp"] for c in ch]
    p = len(gr); Q = int(max(P[0]["q"]))
    # arrays: draws x K x p x Q
    arrs_prob, arrs_lin, xgrid = [], [], np.zeros((p, Q))
    for pdd in P:
        nd = int(max(pdd["pdraw"]))
        a = np.zeros((nd, K, p, Q)); b = np.zeros((nd, K, p, Q))
        i_d = pdd["pdraw"].astype(int) - 1; i_k = pdd["outcome"].astype(int) - 1
        i_j = pdd["col"].astype(int) - 1; i_q = pdd["q"].astype(int) - 1
        a[i_d, i_k, i_j, i_q] = pdd["prob"]; b[i_d, i_k, i_j, i_q] = pdd["lin"]
        xgrid[i_j, i_q] = pdd["x_raw"]
        arrs_prob.append(a); arrs_lin.append(b)
    prob = np.concatenate(arrs_prob); lin = np.concatenate(arrs_lin)
    rng_ = prob.max(axis=3) - prob.min(axis=3)       # draws x K x p : effect size on probability scale
    rmean = rng_.mean(0); rlo = np.quantile(rng_, 0.025, 0); rhi = np.quantile(rng_, 0.975, 0)
    CACHE["pdp_range"] = dict(mean=rmean.tolist(), lo=rlo.tolist(), hi=rhi.tolist(), names=[names[j + 1] for j in range(p)])
    import descriptive
    short = descriptive.SHORT
    # heatmap outcome x covariate
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    im = ax.imshow(100 * rmean, cmap=style.SEQ, vmin=0, vmax=100 * rmean.max(), aspect="auto")
    ax.set_yticks(range(K)); ax.set_yticklabels(OUT)
    ax.set_xticks(range(p)); ax.set_xticklabels([short[names[j + 1]] for j in range(p)], rotation=70, ha="right", fontsize=5.8)
    ax.grid(False)
    b = 0
    for j in range(1, p):
        if grp[j + 1] != grp[j]:
            ax.axvline(j - 0.5, color="white", lw=2)
    for j in range(p):
        if j == 0 or grp[j + 1] != grp[j]:
            ax.text(j - 0.4, -0.9, style.GROUP_LABELS[grp[j + 1]], fontsize=6.5, color=style.INK2, ha="left", va="bottom")
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01); cb.outline.set_visible(False)
    cb.set_label("PDP range (pp)", color=style.INK2)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_pdp_heatmap"))
    # top covariates per outcome table
    rows, groups = [], {}
    for k in range(K):
        o = np.argsort(-rmean[k])[:3]
        groups[len(rows)] = OUT[k]
        for rnk, j in enumerate(o):
            rows.append([str(rnk + 1), descriptive.tex_escape(short[names[j + 1]]), style.GROUP_LABELS[grp[j + 1]],
                         f"{100 * rmean[k, j]:.1f} ({100 * rlo[k, j]:.1f}, {100 * rhi[k, j]:.1f})"])
    write_table("tab_pdp_top", ["Rank", "Covariate", "Group", "PDP range, pp (95\\% CrI)"], rows, align="rllr", groups=groups)
    # PDP matrix: top covariates (by max range across outcomes) x outcomes, probability scale
    order = np.argsort(-rmean.max(axis=0))
    top = [j for j in order][:8]
    fig, axs = plt.subplots(len(top), K, figsize=(6.9, 1.12 * len(top) + 0.4))
    for r, j in enumerate(top):
        for k in range(K):
            ax = axs[r, k]
            pdp_panel(ax, xgrid[j], 100 * prob[:, k, j, :])
            if r == 0:
                ax.set_title(OUT[k], fontsize=7)
            if k == 0:
                ax.set_ylabel(short[names[j + 1]], fontsize=6.5, rotation=0, ha="right", va="center", labelpad=4)
    fig.text(0.5, 0.005, "Covariate value (natural units)", ha="center", fontsize=7, color=style.INK2)
    fig.text(0.995, 0.5, "Partial dependence, P(detection) (%)", rotation=90, va="center", ha="right", fontsize=7, color=style.INK2)
    fig.subplots_adjust(left=0.24, right=0.965, top=0.95, bottom=0.05, wspace=0.62, hspace=0.55)
    style.save(fig, os.path.join(F, "fig_pdp_matrix"))
    # all covariates, grouped: one figure per group, rows = covariates, cols = outcomes (probit scale, centred)
    for g in range(1, 6):
        js = [j for j in range(p) if grp[j + 1] == g]
        fig, axs = plt.subplots(len(js), K, figsize=(6.9, 1.05 * len(js) + 0.4), sharey="row", squeeze=False)
        for r, j in enumerate(js):
            for k in range(K):
                ax = axs[r, k]
                pdp_panel(ax, xgrid[j], lin[:, k, j, :], centre=True)
                if k > 0:
                    ax.tick_params(labelleft=False)
                if r == 0:
                    ax.set_title(OUT[k], fontsize=7)
                if k == 0:
                    ax.set_ylabel(short[names[j + 1]], fontsize=6.5, rotation=0, ha="right", va="center", labelpad=4)
        fig.text(0.995, 0.5, "Centred partial effect on $\\eta$ (probit scale)", rotation=90, va="center", ha="right", fontsize=7, color=style.INK2)
        fig.subplots_adjust(left=0.24, right=0.965, top=0.95 if len(js) > 4 else 0.9, bottom=0.05, wspace=0.3, hspace=0.6)
        style.save(fig, os.path.join(F, f"fig_pdp_group{g}"))


# =============================================================================
# 4. areal effects
# =============================================================================
def areal(ch, cty, edges, Y, area):
    """Areal effects: maps of the posterior mean, P(phi > 0) and sd (fig_phi_*), correlation of
    the mean fields across outcomes, Moran's I table (tab_moran) and hotspot counties."""
    L = len(cty["lon"])
    if all("phi" in c for c in ch):
        ph = np.concatenate([c["phi"] for c in ch], axis=0)     # S x K x L
        pm = ph.mean(0); psd = ph.std(0); ppos = (ph > 0).mean(0)
        plo = np.quantile(ph, 0.025, 0); phi_ = np.quantile(ph, 0.975, 0)
    else:
        pm = np.zeros((K, L)); psd = np.zeros((K, L)); ppos = np.zeros((K, L)); plo = np.zeros((K, L)); phi_ = np.zeros((K, L))
        for c in ch:
            s = c["phi_summary"]
            for k in range(K):
                m = s["outcome"] == k + 1
                pm[k] += s["mean"][m] / len(ch); psd[k] += s["sd"][m] / len(ch); ppos[k] += s["p_pos"][m] / len(ch)
                plo[k] += s["q025"][m] / len(ch); phi_[k] += s["q975"][m] / len(ch)
    CACHE["phi"] = dict(mean_abs=[float(np.abs(pm[k]).mean()) for k in range(K)],
                        n_ppos_gt_0_95=[int((ppos[k] > 0.95).sum()) for k in range(K)],
                        n_ppos_lt_0_05=[int((ppos[k] < 0.05).sum()) for k in range(K)])
    msk = style.contiguous_mask(cty["state"])
    vmax = float(np.quantile(np.abs(pm), 0.99))
    for arr, nm, cmap, lo_, hi_, lab in ((pm, "fig_phi_mean", style.DIV, -vmax, vmax, "Posterior mean areal effect $\\phi_{kl}$ (probit scale)"),
                                         (ppos, "fig_phi_prob", style.DIV, 0, 1, "Posterior $P(\\phi_{kl}>0)$"),
                                         (psd, "fig_phi_sd", style.SEQ, 0, float(np.quantile(psd, 0.99)), "Posterior SD of $\\phi_{kl}$")):
        fig, axs = plt.subplots(3, 3, figsize=(7.2, 4.9))
        for k, ax in enumerate(axs.ravel()):
            sc = style.dotmap(ax, cty["lon"][msk], cty["lat"][msk], arr[k][msk], cmap, lo_, hi_, size=2.2, title=OUT[k])
        cax = fig.add_axes([0.25, 0.04, 0.5, 0.018])
        ext = {"fig_phi_mean": "both", "fig_phi_sd": "max"}.get(nm, "neither")
        cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend=ext); cb.outline.set_visible(False)
        cb.set_label(lab, color=style.INK2)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.1, wspace=0.03, hspace=0.18)
        style.save(fig, os.path.join(F, nm))
    # correlation of posterior-mean fields across outcomes (separability check)
    R = np.corrcoef(pm)
    CACHE["phi_corr"] = R.tolist()
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    im = ax.imshow(R, cmap=style.DIV, vmin=-1, vmax=1)
    for a in range(K):
        for b in range(K):
            if a != b:
                ax.text(b, a, f"{R[a, b]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if abs(R[a, b]) > 0.6 else style.INK)
    ax.set_xticks(range(K)); ax.set_xticklabels(OUT, rotation=60, ha="right"); ax.set_yticks(range(K)); ax.set_yticklabels(OUT)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.outline.set_visible(False)
    cb.set_label("Correlation of posterior-mean $\\phi_k$", color=style.INK2)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_phi_corr"))
    # Moran's I: raw county detection share, county mean Pearson residual, posterior mean phi
    fit = pooled_fit(ch)
    pi = fit["pi"]
    ea = edges
    def moran(v):
        z = v - v.mean()
        return (L / (2.0 * len(ea))) * (2 * np.sum(z[ea[:, 0]] * z[ea[:, 1]])) / np.sum(z ** 2)
    rng = np.random.default_rng(11)
    cnt = np.bincount(area - 1, minlength=L)
    rows, mcache = [], []
    for k in range(K):
        raw = np.bincount(area - 1, weights=Y[:, k], minlength=L) / cnt
        res = (Y[:, k] - pi[:, k]) / np.sqrt(np.clip(pi[:, k] * (1 - pi[:, k]), 1e-6, None))
        rc = np.bincount(area - 1, weights=res, minlength=L) / cnt
        vals = []
        for v in (raw, rc, pm[k]):
            I = moran(v)
            perm = np.array([moran(rng.permutation(v)) for _ in range(999)])
            pu = (1 + np.sum(perm >= I)) / 1000.0; pl = (1 + np.sum(perm <= I)) / 1000.0
            vals.append((I, min(1.0, 2 * min(pu, pl)), float((I - perm.mean()) / perm.std())))
        mcache.append(vals)
        pstr = lambda p: "$\\le$0.002" if p <= 0.002 + 1e-12 else f"{p:.3f}"
        rows.append([OUT[k]] + [f"{I:.3f} ({pstr(p)})" for I, p, z in vals])
    write_table("tab_moran", ["Outcome", "Observed county detection share", "County mean Pearson residual", "Posterior mean $\\phi_k$"], rows)
    CACHE["moran"] = mcache
    # hotspot table: counties with highest posterior mean phi, PFAS-average and lithium
    rows = []
    groups = {}
    have_draws = all("phi" in c for c in ch)
    for lab, ks in (("Mean over the 8 PFAS", list(range(1, K))), ("Lithium", [0])):
        groups[len(rows)] = lab
        score = pm[ks].mean(0)
        pp = (ph[:, ks, :].mean(axis=1) > 0).mean(0) if have_draws else ppos[ks].mean(0)
        for l in np.argsort(-score)[:10]:
            rows.append([cty["name"][l].replace("&", "\\&"), str(cty["nsys"][l]), f"{score[l]:.2f}", f"{pp[l]:.2f}"])
    write_table("tab_hotspots", ["County", "Systems", "Posterior mean $\\bar\\phi_l$", "$P(\\bar\\phi_l>0\\mid\\mathbf{Y})$"], rows, align="lrrr", groups=groups)
    return pm


def pooled_fit(ch):
    """Posterior mean and sd of pi_ik over all chains (sd combines within-chain moments)."""
    if "pooled_fit" in CACHE:
        return CACHE["pooled_fit"]
    n = len(ch[0]["fit"]["row"])
    pi = np.zeros((n, K)); m2 = np.zeros((n, K))
    for c in ch:
        for k in range(K):
            m = c["fit"][f"pi_{k + 1}"]; s = c["fit"][f"sd_{k + 1}"]
            pi[:, k] += m / len(ch); m2[:, k] += (s ** 2 + m ** 2) / len(ch)
    out = dict(pi=pi, sd=np.sqrt(np.clip(m2 - pi ** 2, 0, None)), row=ch[0]["fit"]["row"].astype(int))
    CACHE["pooled_fit"] = out
    return out


# =============================================================================
# 5. fit, calibration, WAIC, PPC, fitted maps
# =============================================================================
def fit_quality(ch, Y, area, cty):
    """In-sample fit: tab_fit (AUC, AP, Brier, log score, ECE, WAIC), calibration and ROC
    small multiples, fitted county maps, and posterior sd of pi against county size."""
    fit = pooled_fit(ch)
    assert np.all(fit["row"] == np.arange(1, len(Y) + 1))
    pi = fit["pi"]
    rows, cache = [], []
    # WAIC computed WITHIN each chain (its own lppd from its own posterior-mean pi,
    # and its own p_WAIC), then averaged over chains
    lppd_c = np.array([[np.sum(np.log(np.where(Y[:, k] == 1, c["fit"][f"pi_{k + 1}"], 1 - c["fit"][f"pi_{k + 1}"])))
                        for k in range(K)] for c in ch])
    pw_c = np.array([c["waic"]["p_waic"] for c in ch])
    for k in range(K):
        y = Y[:, k]; p = pi[:, k]
        lppd = float(lppd_c[:, k].mean()); pwk = float(pw_c[:, k].mean())
        cb = alib.calib_bins(p, y, 10)
        slope = np.polyfit(np.log(p / (1 - p)), y - p + p, 1)[0] if False else np.nan
        d = dict(prev=y.mean(), pbar=p.mean(), auc=alib.auc(p, y), ap=alib.pr_auc(p, y), brier=alib.brier(p, y),
                 bss=alib.brier_skill(p, y, y.mean()), ls=alib.logscore(p, y), lppd=lppd, pwaic=pwk,
                 waic=float(np.mean(-2 * (lppd_c[:, k] - pw_c[:, k]))), ece=float(np.sum(cb[:, 2] * np.abs(cb[:, 0] - cb[:, 1])) / len(y)))
        cache.append(d)
        rows.append([OUT[k], f"{100 * d['prev']:.1f}", f"{100 * d['pbar']:.1f}", f"{d['auc']:.3f}", f"{d['ap']:.3f}",
                     f"{d['brier']:.4f}", f"{d['bss']:.3f}", f"{d['ls']:.4f}", f"{d['ece']:.4f}", f"{d['lppd']:.1f}",
                     f"{d['pwaic']:.1f}", f"{d['waic']:.1f}"])
    tot = [sum(c[x] for c in cache) for x in ("lppd", "pwaic", "waic")]
    rows.append(["Total", "", "", "", "", "", "", "", "", f"{tot[0]:.1f}", f"{tot[1]:.1f}", f"{tot[2]:.1f}"])
    write_table("tab_fit", ["Outcome", "Obs. (\\%)", "Fitted (\\%)", "AUC", "AP", "Brier", "BSS", "Log score", "ECE", "lppd",
                            "$p_\\mathrm{WAIC}$", "WAIC"], rows)
    CACHE["fit"] = cache
    # calibration small multiples
    fig, axs = plt.subplots(3, 3, figsize=(6.6, 6.0), sharex=True, sharey=True)
    for k, ax in enumerate(axs.ravel()):
        cb = alib.calib_bins(pi[:, k], Y[:, k], 10)
        ax.plot([0, 1], [0, 1], color=style.MUTED, lw=0.8)
        ax.errorbar(cb[:, 0], cb[:, 1], yerr=np.vstack([cb[:, 1] - cb[:, 4], cb[:, 5] - cb[:, 1]]), fmt="o",
                    color=style.OURS, ms=3.5, lw=0.9, capsize=0)
        ax.plot(cb[:, 0], cb[:, 1], color=style.OURS, lw=0.9)
        ax.set_title(OUT[k], fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for ax in axs[-1]:
        ax.set_xlabel("Mean fitted probability")
    for ax in axs[:, 0]:
        ax.set_ylabel("Observed frequency")
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_calibration"))
    # ROC small multiples
    fig, axs = plt.subplots(3, 3, figsize=(6.6, 6.0), sharex=True, sharey=True)
    for k, ax in enumerate(axs.ravel()):
        p = pi[:, k]; y = Y[:, k]
        o = np.argsort(-p); tp = np.cumsum(y[o]) / y.sum(); fp = np.cumsum(1 - y[o]) / (1 - y).sum()
        ax.plot([0, 1], [0, 1], color=style.MUTED, lw=0.8)
        ax.plot(np.r_[0, fp], np.r_[0, tp], color=style.OURS, lw=1.3)
        ax.set_title(f"{OUT[k]}  (AUC {cache[k]['auc']:.3f})", fontsize=7.5)
    for ax in axs[-1]:
        ax.set_xlabel("False-positive rate")
    for ax in axs[:, 0]:
        ax.set_ylabel("True-positive rate")
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_roc"))
    # fitted county-average probability maps
    L = len(cty["lon"]); cnt = np.bincount(area - 1, minlength=L)
    msk = style.contiguous_mask(cty["state"])
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 4.9))
    for k, ax in enumerate(axs.ravel()):
        v = np.bincount(area - 1, weights=pi[:, k], minlength=L) / cnt
        sc = style.dotmap(ax, cty["lon"][msk], cty["lat"][msk], v[msk], style.SEQ, 0, 1, size=2.2, title=OUT[k])
    cax = fig.add_axes([0.25, 0.04, 0.5, 0.018])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal"); cb.outline.set_visible(False)
    cb.set_label("County mean of posterior mean detection probability", color=style.INK2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.1, wspace=0.03, hspace=0.18)
    style.save(fig, os.path.join(F, "fig_fitted_maps"))
    # uncertainty of fitted probabilities vs county sample size
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ns = cnt[area - 1]
    sdm = fit["sd"].mean(1)
    bins = [1, 2, 3, 5, 10, 20, 50, 300]
    b = np.digitize(ns, bins) - 1
    mids, med, q1, q3 = [], [], [], []
    for j in range(len(bins) - 1):
        s = sdm[b == j]
        if len(s):
            mids.append(j); med.append(np.median(s)); q1.append(np.quantile(s, 0.25)); q3.append(np.quantile(s, 0.75))
    ax.vlines(mids, q1, q3, color=style.OURS, lw=3.5)
    ax.plot(mids, med, "o", color="white", mec=style.OURS, mew=1.2, ms=4.5)
    def blab(j):
        lo_, hi_ = bins[j], bins[j + 1] - 1
        if j == len(bins) - 2:
            return f"$\\geq${lo_}"
        return f"{lo_}" if hi_ == lo_ else f"{lo_}-{hi_}"
    ax.set_xticks(mids); ax.set_xticklabels([blab(j) for j in mids], fontsize=7)
    ax.set_xlabel("Systems in the county"); ax.set_ylabel("Posterior SD of $\\pi_{ik}$ (mean over $k$)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_uncertainty_n"))


def ppc(ch, Y):
    """Posterior predictive checks of prevalence and pairwise co-detection, with
    one-sided posterior predictive p-values P(T_rep >= T_obs)."""
    if not all("ppc" in c for c in ch):
        return
    P = {k: np.concatenate([c["ppc"][k] for c in ch]) for k in ch[0]["ppc"] if k != "draw"}
    n = len(Y)
    rows, cache = [], {}
    # replicated fractions are stored to 6 significant digits: compare integer COUNTS
    cnt = lambda v: np.rint(np.asarray(v) * n).astype(int)
    for k in range(K):
        obs = Y[:, k].mean(); rep = P[f"prev_{k + 1}"]
        ppp = np.mean(cnt(rep) >= int(Y[:, k].sum()))
        cache[f"prev_{k + 1}"] = (obs, rep.mean(), np.quantile(rep, 0.025), np.quantile(rep, 0.975), ppp)
        rows.append([OUT[k], f"{100 * obs:.2f}", f"{100 * rep.mean():.2f}", f"({100 * np.quantile(rep, 0.025):.2f}, {100 * np.quantile(rep, 0.975):.2f})", f"{ppp:.3f}"])
    write_table("tab_ppc_prev", ["Outcome", "Observed (\\%)", "Replicated mean (\\%)", "95\\% interval", "$P(T^{rep}\\ge T^{obs})$"], rows)
    # co-detection pairs
    obs_co, rep_m, rep_lo, rep_hi, pp = [], [], [], [], []
    labels = []
    for a in range(K):
        for b in range(a + 1, K):
            o = np.mean(Y[:, a] & Y[:, b]); r = P[f"co_{a + 1}_{b + 1}"]
            obs_co.append(o); rep_m.append(r.mean()); rep_lo.append(np.quantile(r, 0.025)); rep_hi.append(np.quantile(r, 0.975))
            pp.append(np.mean(cnt(r) >= int(np.sum(Y[:, a] & Y[:, b])))); labels.append(f"{OUT[a]}-{OUT[b]}")
    obs_co, rep_m, rep_lo, rep_hi, pp = map(np.array, (obs_co, rep_m, rep_lo, rep_hi, pp))
    cache["co"] = dict(labels=labels, obs=obs_co.tolist(), rep=rep_m.tolist(), lo=rep_lo.tolist(), hi=rep_hi.tolist(), ppp=pp.tolist())
    CACHE["ppc"] = cache
    rows = [[labels[i].replace("-", "--"), f"{100 * obs_co[i]:.2f}", f"{100 * rep_m[i]:.2f}", f"({100 * rep_lo[i]:.2f}, {100 * rep_hi[i]:.2f})", f"{pp[i]:.3f}"]
            for i in range(len(labels))]
    write_table("tab_ppc_co", ["Pair", "Observed (\\%)", "Replicated mean (\\%)", "95\\% interval", "$P(T^{rep}\\ge T^{obs})$"], rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, o, m, lo, hi, ttl in ((a1, [Y[:, k].mean() for k in range(K)], [P[f"prev_{k + 1}"].mean() for k in range(K)],
                                   [np.quantile(P[f"prev_{k + 1}"], 0.025) for k in range(K)], [np.quantile(P[f"prev_{k + 1}"], 0.975) for k in range(K)],
                                   "Prevalence"), (a2, obs_co, rep_m, rep_lo, rep_hi, "Pairwise co-detection")):
        o, m, lo, hi = map(lambda v: 100 * np.asarray(v), (o, m, lo, hi))
        mx = max(o.max(), hi.max()) * 1.08
        ax.plot([0, mx], [0, mx], color=style.MUTED, lw=0.8)
        ax.vlines(o, lo, hi, color=style.OURS, lw=1.0)
        ax.plot(o, m, "o", color=style.OURS, ms=3.5)
        ax.set_xlim(0, mx); ax.set_ylim(0, mx)
        ax.set_xlabel("Observed (%)"); ax.set_ylabel("Posterior predictive (%)")
        ax.set_title(ttl, loc="left")
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_ppc"))


def mcmc_table(ch):
    """tab_mcmc (chain lengths, seeds, timing, acceptance rates) and tab_ensembles."""
    rows = []
    for j, c in enumerate(ch):
        i = c["info"]
        rows.append([str(j + 1), f"{int(i['niter']):,}", f"{int(i['burnin']):,}", i["thin"], f"{int(i['S']):,}", i["seed"], f"{float(i['s_per_sweep_kept']):.3f}",
                     f"{float(i['runtime_s']) / 3600:.2f}", f"{float(i['rho_accept_rate']):.3f}",
                     f"{float(i.get('tau_collapsed_accept_rate', 'nan')):.3f}"])
    write_table("tab_mcmc", ["Chain", "Sweeps", "Burn-in", "Thin", "Kept", "Seed", "s/sweep", "Hours", "$\\rho$ acc.", "$\\tau^2$ acc."], rows)
    i = ch[0]["info"]
    ens = [(k[len("ensemble_"):], v) for k, v in i.items() if k.startswith("ensemble_")]
    rows = [[style.COMP_LABELS.get(e, e), v.split(";")[0].replace(" trees", ""), f"{float(v.split(';')[1].replace(' leaf sd ', '')):.4f}",
             v.split(";")[2].replace(" cols", "").strip()] for e, v in ens]
    write_table("tab_ensembles", ["Ensemble", "Trees", "Leaf prior SD", "Columns"], rows, align="lrrr")
    CACHE["mcmc"] = [c["info"] for c in ch]


def main():
    """Load the chains and the data, then build every section in turn."""
    pat = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "fits", "main", "c*")
    dirs = sorted(d for d in glob.glob(pat) if os.path.exists(os.path.join(d, "trace.csv")))
    if not dirs:
        sys.exit("no fits found for " + pat)
    print("chains:", dirs)
    ch = load(dirs)
    Y, area, cty, edges, gr = data()
    params_table(ch); print("params")
    trace_figure(ch); density_figure(ch); tau_mu_figure(ch); print("traces/densities")
    vardec(ch); print("vardec")
    pdp(ch, gr); print("pdp")
    areal(ch, cty, edges, Y, area); print("areal")
    fit_quality(ch, Y, area, cty); print("fit")
    ppc(ch, Y); print("ppc")
    mcmc_table(ch)
    CACHE.pop("pooled_fit", None)
    with open(os.path.join(C, "analysis.json"), "w") as f:
        json.dump(CACHE, f, indent=1, default=float)
    print("analysis: done")


if __name__ == "__main__":
    main()
