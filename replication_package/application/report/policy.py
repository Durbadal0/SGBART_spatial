"""policy.py: policy-relevant tables and figures for the SG-BART UCMR 5 fit.

    python3 policy.py

Main fit (../fits/main/c*, needs pdp_draws.csv and phi_draws.f32): factor effects on
detection probability, exposure-group importance, variable importance within groups,
PFAS burden map and unexplained multi-PFAS excess map.  Policy chains
(../fits/policy/c*: the same model run with --pdp2 and --agg-file ../data/state_id.csv
weighted by population served): two-way partial dependence plots, population served
by systems with detections (national and by state, with credible intervals) and
priority counties.  Writes report/tables, report/figures and report/cache/policy.json.
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

import alib
import style
import descriptive
from analysis import load, data, write_table

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
T = os.path.join(HERE, "tables"); F = os.path.join(HERE, "figures"); C = os.path.join(HERE, "cache")
style.setup()
OUT = style.OUTCOMES; K = len(OUT)
PFAS = list(range(1, K))       # outcome indices of the 8 PFAS (0 = lithium)
SHORT = descriptive.SHORT
CACHE = {}

# covariates contrasted in tab_policy_effects / fig_policy_effects
FACTORS = [("g2_src_yes_any", "Any potential PFAS source reported"), ("g2_src_military", "Military base cited"),
           ("g2_src_airport", "Airport cited"), ("g2_src_firefighting", "Fire training/public safety cited"),
           ("g2_src_industrial", "Manufacturing/industry cited"), ("g2_src_waste", "Waste/wastewater cited"),
           ("g1_frac_ep_gw", "Groundwater share of entry points"), ("g1_purchased", "Purchased water"),
           ("g3_trt_pfas_capable_frac", "GAC/PAC/IX treatment share"), ("g3_disinf_chloramine_frac", "Chloramine share"),
           ("g3_log_pop_served", "Population served (2nd to 98th pct)"), ("g4_log_county_pop", "County population (2nd to 98th pct)")]


def pdp_arrays(ch):
    """Probability-scale PDP draws (draws x K x p x Q), the grid in natural units, column index."""
    P = [c["pdp"] for c in ch]
    names = sorted(set(P[0]["name"]), key=lambda nm: int(P[0]["col"][list(P[0]["name"]).index(nm)]))
    col_of = {nm: int(P[0]["col"][list(P[0]["name"]).index(nm)]) - 1 for nm in names}
    p = len(names); Q = int(max(P[0]["q"]))
    arrs, xg = [], np.zeros((p, Q))
    for pdd in P:
        nd = int(max(pdd["pdraw"]))
        a = np.zeros((nd, K, p, Q))
        a[pdd["pdraw"].astype(int) - 1, pdd["outcome"].astype(int) - 1, pdd["col"].astype(int) - 1, pdd["q"].astype(int) - 1] = pdd["prob"]
        xg[pdd["col"].astype(int) - 1, pdd["q"].astype(int) - 1] = pdd["x_raw"]
        arrs.append(a)
    return np.concatenate(arrs), xg, col_of


def effects(ch):
    """Change in partial-dependence probability from the lowest to the highest grid value of
    each factor (0 to 1 for indicators and shares, 2nd to 98th percentile otherwise)."""
    prob, xg, col_of = pdp_arrays(ch)
    rows, cache = [], {}
    E = np.zeros((len(FACTORS), K)); SIG = np.zeros((len(FACTORS), K), bool)
    for r, (nm, lab) in enumerate(FACTORS):
        j = col_of[nm]
        x = np.round(xg[j], 6) + 0.0; lo_i = int(np.argmin(x)); hi_i = int(np.argmax(x))
        d = 100 * (prob[:, :, j, hi_i] - prob[:, :, j, lo_i])          # draws x K, percentage points
        E[r] = d.mean(0)
        SIG[r] = (np.quantile(d, 0.025, 0) > 0) | (np.quantile(d, 0.975, 0) < 0)
        dp = d[:, PFAS].mean(1)
        def ci(v):
            return f"{v.mean():.1f} ({np.quantile(v, 0.025):.1f}, {np.quantile(v, 0.975):.1f})"
        rows.append([lab, f"{x[lo_i]:g}$\\to${x[hi_i]:g}" if x.max() <= 1 else f"{np.exp(x[lo_i]):,.0f}$\\to${np.exp(x[hi_i]):,.0f}",
                     ci(dp), ci(d[:, OUT.index("PFOA")]), ci(d[:, OUT.index("PFOS")]), ci(d[:, 0])])
        cache[nm] = dict(pfas_mean=float(dp.mean()), by_outcome=E[r].tolist())
    write_table("tab_policy_effects", ["Factor", "Change", "Mean of 8 PFAS", "PFOA", "PFOS", "Lithium"], rows, align="llrrrr")
    CACHE["effects"] = cache
    # heatmap
    fig, ax = plt.subplots(figsize=(6.9, 3.6))
    vm = np.abs(E).max()
    im = ax.imshow(E, cmap=style.DIV, vmin=-vm, vmax=vm, aspect="auto")
    for r in range(len(FACTORS)):
        for k in range(K):
            ax.text(k, r, f"{E[r, k]:.1f}" + ("*" if SIG[r, k] else ""), ha="center", va="center", fontsize=6.3,
                    color="white" if abs(E[r, k]) > 0.6 * vm else style.INK)
    ax.set_xticks(range(K)); ax.set_xticklabels(OUT, rotation=30, ha="right"); ax.set_yticks(range(len(FACTORS)))
    ax.set_yticklabels([lab for _, lab in FACTORS], fontsize=7); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01); cb.outline.set_visible(False)
    cb.set_label("Change in P(detection), pp", color=style.INK2)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_policy_effects"))


def group_importance(ch):
    """fig_group_importance: each exposure group's share of the summed exposure-group variance."""
    V = np.concatenate([c["vardec"] for c in ch], axis=0)[:, :, :4]
    sh = V / V.sum(axis=2, keepdims=True)                              # among exposure groups only
    fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.9), sharey=True)
    yy = np.arange(K)[::-1]
    for g, ax in enumerate(axs):
        q = np.quantile(100 * sh[:, :, g], [0.025, 0.5, 0.975], axis=0)
        ax.hlines(yy, q[0], q[2], color=style.SLOT[g], lw=1.4)
        ax.plot(q[1], yy, "o", color=style.SLOT[g], ms=4)
        ax.set_title(style.GROUP_LABELS[g + 1], fontsize=7.5, loc="left")
        ax.set_xlim(0, 100); ax.grid(axis="y", visible=False)
        ax.set_xlabel("% of exposure-group variance", fontsize=7)
    axs[0].set_yticks(yy); axs[0].set_yticklabels(OUT)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_group_importance"))
    CACHE["group_importance_median"] = np.median(100 * sh, axis=0).tolist()


def within_group(ch, gr):
    """fig_within_group: PDP range per covariate within each exposure group (PFAS mean, lithium)."""
    prob, xg, col_of = pdp_arrays(ch)
    rng = 100 * (prob.max(axis=3) - prob.min(axis=3))                 # draws x K x p
    grp = {r[0]: int(r[1]) for r in gr}
    fig, axs = plt.subplots(2, 2, figsize=(6.9, 5.2))
    for g, ax in zip(range(1, 5), axs.ravel()):
        cols = [nm for nm in col_of if grp[nm] == g]
        pf = np.array([rng[:, PFAS, col_of[nm]].mean(1) for nm in cols])   # cols x draws
        li = np.array([rng[:, 0, col_of[nm]] for nm in cols])
        o = np.argsort(pf.mean(1))
        yy = np.arange(len(cols))
        m = pf.mean(1)[o]; lo = np.quantile(pf, 0.025, 1)[o]; hi = np.quantile(pf, 0.975, 1)[o]
        ax.barh(yy, m, height=0.6, color=style.SLOT[g - 1], alpha=0.85, label="mean of 8 PFAS")
        ax.hlines(yy, lo, hi, color=style.INK2, lw=0.9)
        ax.plot(li.mean(1)[o], yy, "D", color=style.INK, ms=3.5, label="lithium")
        ax.set_yticks(yy); ax.set_yticklabels([SHORT[cols[i]] for i in o], fontsize=6.5)
        ax.set_title(style.GROUP_LABELS[g], loc="left", fontsize=8)
        ax.grid(axis="y", visible=False); ax.set_xlabel("PDP range (pp)", fontsize=7)
    axs[0, 1].legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_within_group"))


def maps(ch, cty, area):
    """fig_policy_maps: county mean expected number of PFAS detected per system, and the number
    of PFAS with P(phi_kl > 0) > 0.9.  Returns the pooled pi and that count per county."""
    L = len(cty["lon"]); cnt = np.bincount(area - 1, minlength=L)
    msk = style.contiguous_mask(cty["state"])
    n = len(area)
    pi = np.zeros((n, K))
    for c in ch:
        for k in range(K):
            pi[:, k] += c["fit"][f"pi_{k + 1}"] / len(ch)
    burden = pi[:, PFAS].sum(1)                                        # E[# PFAS detected] per system
    cb_ = np.bincount(area - 1, weights=burden, minlength=L) / cnt
    ph = np.concatenate([c["phi"] for c in ch], axis=0)
    ppos = (ph > 0).mean(0)                                            # K x L
    nex = (ppos[PFAS] > 0.9).sum(0)
    CACHE["n_counties_multi_pfas_excess_ge4"] = int((nex >= 4).sum())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    sc = style.dotmap(a1, cty["lon"][msk], cty["lat"][msk], cb_[msk], style.SEQ, 0, float(np.quantile(cb_, 0.99)), size=3,
                      title="Expected number of PFAS detected per system")
    c1 = fig.colorbar(sc, ax=a1, shrink=0.7, pad=0.01, extend="max"); c1.outline.set_visible(False)
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cmap = ListedColormap(["#ecebe7"] + style.BLUE_RAMP[3::1][:8])
    norm = BoundaryNorm(np.arange(-0.5, 9.5, 1), cmap.N)
    o = np.argsort(nex[msk])
    s2 = a2.scatter(cty["lon"][msk][o], cty["lat"][msk][o], c=nex[msk][o], cmap=cmap, norm=norm, s=3, linewidths=0, rasterized=True)
    a2.set_xlim(-125, -66.5); a2.set_ylim(24, 50); a2.set_aspect(1.25); a2.set_xticks([]); a2.set_yticks([]); a2.grid(False)
    for sp in a2.spines.values():
        sp.set_visible(False)
    a2.set_title("PFAS with unexplained excess, $P(\\phi_{kl}>0)>0.9$", fontsize=8.5)
    c2 = fig.colorbar(s2, ax=a2, shrink=0.7, pad=0.01, ticks=range(0, 9)); c2.outline.set_visible(False)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_policy_maps"))
    return pi, nex


# ---------------------------------------------------------------- policy chains
# short labels for the two-way PDP covariates; LOGC are on the log scale and are plotted as exp()
ISHORT = {"g2_src_yes_any": "PFAS source reported", "g1_frac_ep_gw": "Groundwater share", "g3_log_pop_served": "Population served",
          "g3_trt_pfas_capable_frac": "GAC/PAC/IX share", "g4_log_county_pop": "County population"}
LOGC = ("g3_log_pop_served", "g4_log_county_pop")


def interactions(pc):
    """fig_interactions from pdp2_draws.csv: one row per covariate pair, curves of P(detection)
    against covariate B at two or three levels of covariate A."""
    files = [os.path.join(d, "pdp2_draws.csv") for d in pc]
    D = [alib.read_csv(f) for f in files if os.path.exists(f)]
    if not D:
        return
    pairs = sorted(set(D[0]["pair"].astype(int)))
    cols = [("8-PFAS mean", PFAS), ("PFOA", [OUT.index("PFOA")]), ("PFOS", [OUT.index("PFOS")]), ("lithium", [0])]
    fig, axs = plt.subplots(len(pairs), len(cols), figsize=(6.9, 2.05 * len(pairs) + 0.2), squeeze=False)
    for r, pr in enumerate(pairs):
        arrs = []
        for d in D:
            m = d["pair"] == pr
            nd = int(d["pdraw"][m].max()); na = int(d["a"][m].max()); nb = int(d["b"][m].max())
            a = np.zeros((nd, K, na, nb))
            a[d["pdraw"][m].astype(int) - 1, d["outcome"][m].astype(int) - 1, d["a"][m].astype(int) - 1, d["b"][m].astype(int) - 1] = d["prob"][m]
            xa = np.zeros(na); xb = np.zeros(nb)
            xa[d["a"][m].astype(int) - 1] = d["xA"][m]; xb[d["b"][m].astype(int) - 1] = d["xB"][m]
            arrs.append(a)
        A = np.concatenate(arrs)
        colA = D[0]["colA"][D[0]["pair"] == pr][0]; colB = D[0]["colB"][D[0]["pair"] == pr][0]
        xa = np.round(xa, 6); xb = np.round(xb, 6)
        ua, ia = np.unique(xa, return_index=True); ub, ib = np.unique(xb, return_index=True)
        # the line variable: the binary one if any, else A at its min / middle / max
        if len(ub) == 2 and len(ua) > 2:
            A = np.swapaxes(A, 2, 3); ua, ub, ia, ib = ub, ua, ib, ia; colA, colB = colB, colA
        if len(ua) == 2:
            lev = [0, 1]
        else:
            lev = [0, len(ua) // 2, len(ua) - 1]
        for cidx, (ttl, ks) in enumerate(cols):
            ax = axs[r, cidx]
            for li, lv in enumerate(lev):
                y = 100 * A[:, ks][:, :, ia[lv], :][:, :, ib].mean(1)   # draws x len(ub)
                m = y.mean(0); lo = np.quantile(y, 0.025, 0); hi = np.quantile(y, 0.975, 0)
                xl = ub if colB not in LOGC else np.exp(ub)
                ax.fill_between(xl, lo, hi, color=style.SLOT[li], alpha=0.18, lw=0)
                if colA == "g2_src_yes_any":
                    labv = "yes" if ua[lv] > 0.5 else "no"
                elif colA in LOGC:
                    labv = f"{np.exp(ua[lv]):,.0f}"
                else:
                    labv = f"{ua[lv]:.2g}"
                ax.plot(xl, m, color=style.SLOT[li], lw=1.3, label=labv)
            if colB in LOGC:
                ax.set_xscale("log")
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(ttl, fontsize=8)
            if cidx == 0:
                ax.set_ylabel("P(detection) %", fontsize=7)
            ax.set_xlabel(ISHORT[colB], fontsize=7)
        h, l = axs[r, 0].get_legend_handles_labels()
        axs[r, -1].legend(h, l, title=ISHORT[colA], fontsize=6, title_fontsize=6.5, loc="center left",
                          bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout(w_pad=0.6)
    style.save(fig, os.path.join(F, "fig_interactions"))


def population(pc, meta_state, cty, area, pi_main, nex, Xpop):
    """Population served by systems with detections, from agg_draws.csv (draws of the
    population-weighted sum of pi over all systems and by state): tab_population, fig_states,
    and tab_priority_counties (expected residents served by a system with >= 1 PFAS detection)."""
    files = [os.path.join(d, "agg_draws.csv") for d in pc]
    if not all(os.path.exists(f) for f in files):
        return
    ids = alib.read_csv(os.path.join(ROOT, "data", "state_ids_map.csv"), numeric=False)[1]
    sname = {int(a): b for a, b in ids}
    G = len(sname)
    arrs = []
    for f in files:
        d = alib.read_csv(f)
        nd = int(d["draw"].max())
        a = np.zeros((nd, G + 1, K + 1))
        a[d["draw"].astype(int) - 1, d["group"].astype(int), d["outcome"].astype(int) - 1] = d["weighted_expected"]
        arrs.append(a)
    A = np.concatenate(arrs) / 1e6                                       # millions of people
    tot = Xpop.sum() / 1e6
    labels = OUT + ["Any of 8 PFAS"]
    rows = []
    for k in list(range(K)) + [K]:
        v = A[:, 0, k]
        rows.append([labels[k], f"{v.mean():.1f} ({np.quantile(v, 0.025):.1f}, {np.quantile(v, 0.975):.1f})", f"{100 * v.mean() / tot:.1f}"])
    write_table("tab_population", ["Contaminant", "People served (millions), 95\\% CrI", "\\% of population served"], rows)
    CACHE["pop_total_millions"] = float(tot)
    CACHE["pop_any_pfas"] = [float(A[:, 0, K].mean()), float(np.quantile(A[:, 0, K], 0.025)), float(np.quantile(A[:, 0, K], 0.975))]
    # states: top 15 by expected people served by systems with >= 1 PFAS detection
    popst = np.bincount(meta_state, weights=Xpop, minlength=G + 1) / 1e6
    m = A[:, 1:, K].mean(0)
    o = np.argsort(-m)[:15]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 3.2), sharey=True)
    yy = np.arange(len(o))[::-1]
    lo = np.quantile(A[:, 1:, K], 0.025, 0); hi = np.quantile(A[:, 1:, K], 0.975, 0)
    a1.barh(yy, m[o], height=0.62, color=style.OURS)
    a1.hlines(yy, lo[o], hi[o], color=style.INK2, lw=0.9)
    a1.set_yticks(yy); a1.set_yticklabels([sname[g + 1] for g in o]); a1.grid(axis="y", visible=False)
    a1.set_xlabel("People served (millions)"); a1.set_title("Served by a system with $\\geq$1 PFAS", loc="left", fontsize=8)
    frac = 100 * A[:, 1:, K] / np.maximum(popst[1:], 1e-9)
    a2.barh(yy, frac.mean(0)[o], height=0.62, color=style.SLOT[1])
    a2.hlines(yy, np.quantile(frac, 0.025, 0)[o], np.quantile(frac, 0.975, 0)[o], color=style.INK2, lw=0.9)
    a2.set_xlabel("% of state population served by UCMR 5 systems"); a2.grid(axis="y", visible=False)
    a2.set_title("Share of served population", loc="left", fontsize=8)
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_states"))
    # priority counties: expected residents served by a system with >= 1 PFAS detection
    anyp = np.zeros(len(area))
    for d in pc:
        a = alib.read_csv(os.path.join(d, "any_train.csv"))
        anyp += a["p_any"] / len(pc)
    L = len(cty["lon"])
    exp_people = np.bincount(area - 1, weights=Xpop * anyp, minlength=L)
    popc = np.bincount(area - 1, weights=Xpop, minlength=L)
    o = np.argsort(-exp_people)[:15]
    rows = [[cty["name"][l].replace("&", "\\&"), f"{cty['nsys'][l]}", f"{popc[l] / 1e3:,.0f}", f"{exp_people[l] / 1e3:,.0f}",
             f"{exp_people[l] / popc[l]:.2f}", f"{nex[l]}"] for l in o]
    write_table("tab_priority_counties", ["County", "Systems", "Pop.\\ (000s)", "Exposed (000s)", "P(any PFAS)", "Excess PFAS"],
                rows, align="lrrrrr")


def main():
    """Main-fit summaries, then the policy-chain summaries if those chains exist."""
    main_dirs = sorted(glob.glob(os.path.join(ROOT, "fits", "main", "c*")))
    ch = load(main_dirs)
    Y, area, cty, edges, gr = data()
    effects(ch); group_importance(ch); within_group(ch, gr)
    pi_main, nex = maps(ch, cty, area)
    Xd = alib.read_csv(os.path.join(ROOT, "data", "X.csv"))
    Xpop = np.exp(Xd["g3_log_pop_served"])
    sid = np.array([int(r[0]) for r in alib.read_csv(os.path.join(ROOT, "data", "state_id.csv"), numeric=False)[1]])
    pc = sorted(d for d in glob.glob(os.path.join(ROOT, "fits", "policy", "c*")) if os.path.exists(os.path.join(d, "run_info.csv")))
    if pc:
        interactions(pc)
        population(pc, sid, cty, area, pi_main, nex, Xpop)
    with open(os.path.join(C, "policy.json"), "w") as f:
        json.dump(CACHE, f, indent=1, default=float)
    print("policy: done", "policy chains:", len(pc))


if __name__ == "__main__":
    main()
