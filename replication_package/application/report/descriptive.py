"""descriptive.py: descriptive tables and figures of the analysis data (no model fit needed).

    python3 descriptive.py

Reads ../data/{X,Y,groups,column_dictionary,area,counties,adjacency}.csv.
Writes report/tables/{tab_data,tab_covariates,tab_outcomes,tab_cooccur}.tex,
report/figures/{fig_counties,fig_detect_maps,fig_prev_cooccur}.{pdf,png} and
report/cache/descriptive.json with every number used.  SHORT (covariate display
names) and tex_escape are also imported by analysis.py and policy.py.
"""
import csv
import json
import os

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

SHORT = {
    "g1_frac_ep_gw": "Share of entry points on groundwater", "g1_frac_ep_sw": "Share of entry points on surface water",
    "g1_purchased": "Primary source is purchased water", "g1_frac_src_purchased": "Share of sources that are purchased connections",
    "g1_log1p_n_gw_sources": "log(1 + wells and springs)", "g1_log1p_n_sw_intakes": "log(1 + surface intakes/reservoirs)",
    "g2_src_yes_any": "Any potential PFAS source reported", "g2_src_dk_frac": "Share of entry points answering don't know",
    "g2_src_military": "Military base cited", "g2_src_airport": "Airport cited", "g2_src_firefighting": "Fire training/public safety cited",
    "g2_src_industrial": "Manufacturing/industry cited", "g2_src_waste": "Waste/wastewater cited",
    "g3_log_pop_served": "log population served", "g3_log_pop_per_conn": "log persons per connection",
    "g3_owner_private": "Private ownership", "g3_wholesaler": "Wholesaler",
    "g3_trt_pfas_capable_frac": "Share of entry points with GAC/PAC/IX", "g3_trt_filtration_frac": "Share with filtration",
    "g3_disinf_chloramine_frac": "Share using chloramine", "g3_missing": "Treatment information missing",
    "g4_log_county_pop": "log county population", "g4_pct_snap": "% adults receiving SNAP",
    "g4_pct_housing_insecure": "% adults housing-insecure", "g4_pct_uninsured": "% adults 18-64 uninsured",
    "g4_pct_teeth_lost": "% adults 65+ with all teeth lost", "g4_sdoh_imputed": "SNAP/housing imputed",
    "g4_brfss2023_imputed": "Uninsured imputed",
    "c_log_n_ep": "log number of entry points", "c_sampling_completeness": "Sampling completeness",
    "c_size_small": "Small system (UCMR size S)", "c_first_sample_year": "Year of first sample",
}
# UCMR 5 minimum reporting levels (ug/L) and analytical methods, for tab_outcomes
MRL = {"lithium": "9", "PFPeA": "0.003", "PFBA": "0.005", "PFHxA": "0.003", "PFBS": "0.003",
       "PFOS": "0.004", "PFOA": "0.004", "PFHxS": "0.003", "PFHpA": "0.003"}
METHOD = {"lithium": "EPA 200.7"}


def nfmt(v):
    """Fixed-point format with fewer decimals for larger magnitudes."""
    a = abs(v)
    d = 3 if a < 10 else (2 if a < 1000 else 1)
    return f"{v:.{d}f}"


def zfmt(v):
    """Two decimals, without a negative zero."""
    v = round(float(v), 2) + 0.0
    return f"{v:.2f}"


def pfmt(p, B=999):
    """Permutation p-value; values at the floor 1/(B+1) print as an upper bound."""
    pmin = 1.0 / (B + 1)
    return f"$\\le${pmin:.3f}" if p <= pmin + 1e-12 else f"{p:.3f}"


def tex_escape(s):
    """Escape the LaTeX special characters that occur in covariate names."""
    return s.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace("#", r"\#")


def main():
    """Build every descriptive table and figure."""
    Xd = alib.read_csv(os.path.join(D, "X.csv"))
    Yh, Yr = alib.read_csv(os.path.join(D, "Y.csv"), numeric=False)
    Y = np.array(Yr, int)
    K = Y.shape[1]
    gh, gr = alib.read_csv(os.path.join(D, "groups.csv"), numeric=False)
    dh, dr = alib.read_csv(os.path.join(D, "column_dictionary.csv"), numeric=False)
    dic = {r[0]: r for r in dr}
    area = np.array([int(r[0]) for r in alib.read_csv(os.path.join(D, "area.csv"), numeric=False)[1]])
    ch, cr = alib.read_csv(os.path.join(D, "counties.csv"), numeric=False)
    ci = {h: j for j, h in enumerate(ch)}
    L = len(cr)
    lon = np.array([float(r[ci["lon"]]) for r in cr]); lat = np.array([float(r[ci["lat"]]) for r in cr])
    cstate = np.array([r[ci["state"]] for r in cr]); nsys = np.array([int(r[ci["n_systems"]]) for r in cr])
    comp = np.array([int(r[ci["component"]]) for r in cr]); deg = np.array([int(r[ci["degree"]]) for r in cr])
    edges = []
    with open(os.path.join(D, "adjacency.csv")) as f:
        next(f)
        for line in f:
            a, b = map(int, line.split(",")); edges.append((a - 1, b - 1))
    n = Y.shape[0]
    out = {"n": n, "K": K, "L": L, "edges": len(edges)}

    # ---- Table: data overview (column counts and multi-county systems as in data_summary.txt)
    ncomp = len(set(comp)); niso = int((deg == 0).sum())
    q = np.percentile(nsys, [25, 50, 75])
    rows = [("Public water systems ($n$)", f"{n:,}"), ("Outcomes ($K$): lithium + 8 PFAS", f"{K}"),
            ("Counties with $\\ge 1$ system ($L$)", f"{L:,}"), ("States (incl. DC)", f"{len(set(cstate))}"),
            ("Adjacency edges / mean degree", f"{len(edges):,} / {2 * len(edges) / L:.2f}"),
            ("Connected components / isolated counties", f"{ncomp} / {niso}"),
            ("Systems per county: median (IQR), max", f"{q[1]:.0f} ({q[0]:.0f}--{q[2]:.0f}), {nsys.max()}"),
            ("Counties with one system", f"{(nsys == 1).sum():,} ({100 * (nsys == 1).mean():.1f}\\%)"),
            ("Exposure columns (G1 / G2 / G3 / G4)", "6 / 7 / 8 / 7"), ("Confounder columns", "4"),
            ("Systems serving $>1$ county", "82")]
    with open(os.path.join(T, "tab_data.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lr@{}}\n\\toprule\n")
        for a, b in rows:
            f.write(f"{a} & {b} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    out.update(ncomp=ncomp, niso=niso)

    # ---- Table: covariates by group ---------------------------------------------------------
    with open(os.path.join(T, "tab_covariates.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}llrrr@{}}\n\\toprule\nGroup & Covariate & Mean & SD & Missing (\\%) \\\\\n\\midrule\n")
        last = None
        for r in gr:
            name, g = r[0], int(r[1])
            x = Xd[name]
            glab = style.GROUP_LABELS[g] if g != last else ""
            if last is not None and g != last:
                f.write("\\addlinespace\n")
            last = g
            f.write(f"{glab} & {tex_escape(SHORT[name])} & {nfmt(x.mean())} & {nfmt(x.std())} & {float(dic[name][4]):.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- Table: outcomes, incl. Moran's I of county detection proportions ------------------
    # two-sided permutation p-value from 999 permutations; its smallest value is 0.002
    rng = np.random.default_rng(7)
    prop = np.zeros((L, K))
    for k in range(K):
        prop[:, k] = np.bincount(area - 1, weights=Y[:, k], minlength=L) / np.bincount(area - 1, minlength=L)
    ea = np.array(edges)
    def moran(v):
        z = v - v.mean()
        return (L / (2.0 * len(edges))) * (2 * np.sum(z[ea[:, 0]] * z[ea[:, 1]])) / np.sum(z ** 2)
    orows = []
    for k in range(K):
        I = moran(prop[:, k])
        perm = np.array([moran(rng.permutation(prop[:, k])) for _ in range(999)])
        pu = (1 + np.sum(perm >= I)) / 1000.0; pl = (1 + np.sum(perm <= I)) / 1000.0
        pval = min(1.0, 2 * min(pu, pl))
        orows.append(dict(name=Yh[k], det=int(Y[:, k].sum()), prev=Y[:, k].mean(),
                          cty=(np.bincount(area - 1, weights=Y[:, k], minlength=L) > 0).mean(),
                          I=I, p=pval))
    out["outcomes"] = orows
    with open(os.path.join(T, "tab_outcomes.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}lllrrrrr@{}}\n\\toprule\nContaminant & Method & MRL ($\\mu$g/L) & Detections & Prevalence (\\%) & "
                "Counties with detection (\\%) & Moran's $I$ & $p$ \\\\\n\\midrule\n")
        for r in orows:
            f.write(f"{r['name']} & {METHOD.get(r['name'], 'EPA 533')} & {MRL[r['name']]} & {r['det']:,} & {100 * r['prev']:.1f} & "
                    f"{100 * r['cty']:.1f} & {r['I']:.3f} & {pfmt(r['p'], 499)} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- co-occurrence: tetrachoric correlation (lower triangle) + log odds ratio (upper) -----
    TC = np.eye(K); LOR = np.zeros((K, K))
    for a in range(K):
        for b in range(a + 1, K):
            TC[a, b] = TC[b, a] = alib.tetrachoric(Y[:, a], Y[:, b])
            LOR[a, b] = LOR[b, a] = alib.odds_ratio(Y[:, a], Y[:, b])[1]
    out["tetrachoric"] = TC.tolist(); out["logOR"] = LOR.tolist()
    with open(os.path.join(T, "tab_cooccur.tex"), "w") as f:
        f.write("\\begin{tabular}{@{}l" + "r" * K + "@{}}\n\\toprule\n & " + " & ".join(Yh) + " \\\\\n\\midrule\n")
        for a in range(K):
            cells = []
            for b in range(K):
                if a == b: cells.append("--")
                elif a > b: cells.append(zfmt(TC[a, b]))
                else: cells.append(f"\\textit{{{zfmt(LOR[a, b])}}}")
            f.write(Yh[a] + " & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    ndet = Y.sum(1)
    out["n_detected_dist"] = np.bincount(ndet, minlength=K + 1).tolist()

    # ---- Figure: systems per county ---------------------------------------------------------------
    m = style.contiguous_mask(cstate)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    sc = style.dotmap(ax, lon[m], lat[m], np.log10(nsys[m]), style.SEQ, 0, np.log10(nsys.max()), size=5)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.01)
    cb.set_ticks(np.log10([1, 3, 10, 30, 100, 261])); cb.set_ticklabels(["1", "3", "10", "30", "100", "261"])
    cb.set_label("Systems per county", color=style.INK2); cb.outline.set_visible(False)
    style.save(fig, os.path.join(F, "fig_counties"))

    # ---- Figure: county detection proportion, small multiples ------------------------------------
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 4.9))
    for k, ax in enumerate(axs.ravel()):
        sc = style.dotmap(ax, lon[m], lat[m], prop[m, k], style.SEQ, 0, 1, size=2.2, title=Yh[k])
    cax = fig.add_axes([0.25, 0.04, 0.5, 0.018])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal"); cb.outline.set_visible(False)
    cb.set_label("Share of systems in county with a detection", color=style.INK2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.1, wspace=0.03, hspace=0.18)
    style.save(fig, os.path.join(F, "fig_detect_maps"))

    # ---- Figure: prevalence + co-occurrence heatmap -----------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1, 1.25]))
    prev = Y.mean(0) * 100
    yy = np.arange(K)[::-1]
    a1.barh(yy, prev, height=0.62, color=style.OURS)
    for i, v in zip(yy, prev):
        a1.text(v + 0.6, i, f"{v:.1f}", va="center", fontsize=7, color=style.INK2)
    a1.set_yticks(yy); a1.set_yticklabels(Yh); a1.set_xlabel("Systems with a detection (%)")
    a1.grid(axis="y", visible=False); a1.set_xlim(0, 42)
    a1.set_title("Detection prevalence", loc="left")
    im = a2.imshow(TC, cmap=style.DIV, vmin=-1, vmax=1)
    a2.set_xticks(range(K)); a2.set_xticklabels(Yh, rotation=60, ha="right"); a2.set_yticks(range(K)); a2.set_yticklabels(Yh)
    a2.grid(False)
    for a in range(K):
        for b in range(K):
            if a != b:
                a2.text(b, a, f"{TC[a, b]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(TC[a, b]) > 0.6 else style.INK)
    cb = fig.colorbar(im, ax=a2, shrink=0.8, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("Tetrachoric correlation", color=style.INK2)
    a2.set_title("Pairwise co-occurrence", loc="left")
    fig.tight_layout()
    style.save(fig, os.path.join(F, "fig_prev_cooccur"))

    # ---- cache every number used in the text ------------------------------------------------------
    with open(os.path.join(C, "descriptive.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("descriptive: done", {k: out[k] for k in ("n", "K", "L", "edges", "ncomp", "niso")})


if __name__ == "__main__":
    main()
