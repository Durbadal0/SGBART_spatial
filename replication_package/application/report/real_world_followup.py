"""County follow-up priorities and source-reporting gaps from the saved main chains (no refit).

    python3 real_world_followup.py [--map-only]

For each county l, q_l = P(at least 4 of the 8 PFAS have phi_kl > 0 | Y), computed from
the joint draws (phi_draws.f32 of the four main chains in ../fits/main/c*), never from
products of marginal probabilities.  Writes the follow-up map, contaminant profiles and
source-reporting-gap figures, two tables, cache/followup_counties.csv,
cache/source_reporting_gap.csv, cache/real_world_followup.json (with input hashes) and a
LaTeX fragment plus a standalone document.  --map-only redraws the map from the cached
county probabilities.  Rankings are exploratory summaries of the fitted study sample.
"""
from pathlib import Path
import csv
import argparse
import hashlib
import json
import numpy as np
import matplotlib.pyplot as plt
import alib
import style

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
F = HERE / "figures"
T = HERE / "tables"
C = HERE / "cache"
OUT = style.OUTCOMES[1:]       # the 8 PFAS
DATE = "2026-10-14"            # stamp used in the JSON summary and the standalone file name
style.setup()


def table(name, header, rows, align):
    """Write a booktabs tabular to tables/<name>.tex and return its text."""
    body = ("\\begin{tabular}{@{}" + align + "@{}}\n\\toprule\n"
            + " & ".join(header) + " \\\\\n\\midrule\n"
            + "".join(" & ".join(r) + " \\\\\n" for r in rows)
            + "\\bottomrule\n\\end{tabular}\n")
    (T / (name + ".tex")).write_text(body)
    return body


def csv_write(path, rows):
    """Write a list of dicts as CSV."""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_followup_map(counties, q):
    """Render the county map from existing probabilities, without refitting."""
    lon = np.array([float(c["lon"]) for c in counties])
    lat = np.array([float(c["lat"]) for c in counties])
    contiguous = np.array([c["state"] not in ("AK", "HI") for c in counties])
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    im = style.dotmap(ax, lon[contiguous], lat[contiguous], q[contiguous], style.SEQ, 0, 1, size=14,
                      title="Joint support for positive county effects in at least 4 PFAS")
    flag = (q >= .95) & contiguous
    ax.scatter(lon[flag], lat[flag], s=30, facecolors="none", edgecolors=style.SLOT[1], linewidths=.5,
               label=r"$q_l \geq 0.95$")
    ax.legend(loc="lower left", fontsize=8, markerscale=1.2)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=.055, pad=.04)
    cb.set_label("Posterior probability $q_l$", fontsize=8)
    cb.outline.set_visible(False)
    fig.tight_layout()
    style.save(fig, str(F / "fig_followup_map"))


def main():
    """Compute q_l and the follow-up summaries, then write figures, tables, caches and LaTeX."""
    inputs = [ROOT / "data" / f for f in ("X.csv", "Y.csv", "area.csv", "counties.csv", "meta.csv", "column_dictionary.csv")]
    with (ROOT / "data/counties.csv").open() as f:
        counties = list(csv.DictReader(f))
    x = alib.read_csv(ROOT / "data/X.csv")
    y = alib.read_csv(ROOT / "data/Y.csv")
    area = alib.read_csv(ROOT / "data/area.csv")["area"].astype(int) - 1
    meta = alib.read_csv(ROOT / "data/meta.csv")
    n, L = len(area), len(counties)
    assert np.array_equal(meta["area"].astype(int) - 1, area)
    assert all(int(c["area"]) == j + 1 for j, c in enumerate(counties))
    count = np.bincount(area, minlength=L)
    assert np.array_equal(count, [int(c["n_systems"]) for c in counties])
    source = x["g2_src_yes_any"] == 1
    no_source_count = np.bincount(area, weights=~source, minlength=L)
    no_source_pct = 100 * no_source_count / count
    chain_q, chain_npos, chain_ppos, fits, sensitivity = [], [], [], [], []
    verification = []
    # per chain: number of PFAS with phi_kl > 0 in each draw, q_l, P(phi_kl > 0), and the
    # sensitivity events (>= 6 positive; >= 4 above 0.25; >= 4 above 0.5)
    for directory in sorted((ROOT / "fits/main").glob("c*")):
        info = alib.read_kv(directory / "run_info.csv")
        assert int(info["n_train"]) == n and int(info["L"]) == L and int(info["K"]) == 9
        assert info["model"] == "sgbarteq" and info["link"] == "probit"
        S = int(info["S"])
        ph = np.memmap(directory / "phi_draws.f32", mode="r", dtype=np.float32, shape=(S, 9, L))[:, 1:]
        assert np.isfinite(ph).all()
        npos = (ph > 0).sum(axis=1)
        chain_npos.append(npos)
        chain_q.append((npos >= 4).mean(axis=0))
        chain_ppos.append((ph > 0).mean(axis=0))
        sensitivity.append(np.stack([((ph > delta).sum(axis=1) >= m).mean(axis=0)
                                     for delta, m in ((0, 6), (.25, 4), (.5, 4))]))
        # Check the draw layout: P(phi > 0) from the draws must match the chain's phi_summary.csv.
        old = alib.read_csv(directory / "phi_summary.csv")
        k, a = old["outcome"].astype(int) - 1, old["area"].astype(int) - 1
        use = k > 0
        err = np.max(np.abs(chain_ppos[-1][k[use] - 1, a[use]] - old["p_pos"][use]))
        assert err < 1e-5
        fit = alib.read_csv(directory / "fitted_train.csv")
        assert np.array_equal(fit["row"], np.arange(1, n + 1))
        fits.append(np.column_stack([fit[f"pi_{k}"] for k in range(2, 10)]))
        verification.append({"chain": directory.name, "draws": S, "max_saved_ppos_difference": float(err)})
        inputs += [directory / f for f in ("run_info.csv", "phi_draws.f32", "phi_summary.csv", "fitted_train.csv")]
    assert len(chain_q) == 4 and len({len(v) for v in chain_npos}) == 1
    q_by_chain = np.stack(chain_q)
    q = q_by_chain.mean(axis=0)
    ppos = np.mean(chain_ppos, axis=0)
    npos = np.concatenate(chain_npos)
    assert np.allclose(q, (npos >= 4).mean(axis=0))
    pi = np.mean(fits, axis=0)
    assert np.isfinite(pi).all() and np.all((pi >= 0) & (pi <= 1))
    expected_pairs = np.bincount(area, weights=pi.sum(axis=1), minlength=L)
    burden = expected_pairs / count
    selected = q >= .95
    # Among eligible counties, prioritize the expected total system-analyte detections.
    shortlist = sorted(np.flatnonzero(selected), key=lambda j: (-expected_pairs[j], counties[j]["fips"]))[:12]
    # For each cutoff: posterior expected number of false flags sum(1 - q_l) over flagged counties.
    tier_rows, tier_stats = [], []
    for threshold in (.80, .90, .95, .99):
        flag = q >= threshold
        false_count = float((1 - q[flag]).sum())
        false_fraction = float((1 - q[flag]).mean())
        no_report = float(no_source_count[flag].sum() / count[flag].sum())
        tier_rows.append([f"{threshold:.2f}", f"{flag.sum():,}", f"{count[flag].sum():,}",
                          f"{false_count:.1f}", f"{100 * false_fraction:.2f}", f"{100 * no_report:.1f}"])
        tier_stats.append(dict(threshold=threshold, counties=int(flag.sum()), systems=int(count[flag].sum()),
                               expected_false_flags=false_count, posterior_false_fraction=false_fraction,
                               no_affirmative_source_fraction=no_report))
    tier_table = table("tab_followup_thresholds", ["Cutoff", "Counties", "Systems", "False flags", "False (\\%)", "No yes (\\%)"], tier_rows, "rrrrrr")
    county_rows = []
    for j in shortlist:
        prob = "$>0.999$" if q[j] >= .9995 else f"{q[j]:.3f}"
        county_rows.append([counties[j]["name"], f"{count[j]:,}", prob, f"{burden[j]:.2f}",
                            f"{expected_pairs[j]:.1f}", f"{no_source_pct[j]:.0f}"])
    county_table = table("tab_followup_counties", ["County", "Systems", "$q_l$", "PFAS/system", "Total pairs", "No yes (\\%)"], county_rows, "lrrrrr")
    records = [dict(area=j + 1, fips=c["fips"], county=c["name"], systems=int(count[j]),
                    q_four_positive=float(q[j]), q_chain_min=float(q_by_chain[:, j].min()),
                    q_chain_max=float(q_by_chain[:, j].max()), selected_095=bool(selected[j]),
                    mean_pfas_per_system=float(burden[j]), expected_system_analyte_pairs=float(expected_pairs[j]),
                    no_affirmative_source_percent=float(no_source_pct[j]),
                    **{f"p_positive_{nm}": float(ppos[k, j]) for k, nm in enumerate(OUT)})
               for j, c in enumerate(counties)]
    csv_write(C / "followup_counties.csv", records)

    # 1. County follow-up geography.
    plot_followup_map(counties, q)

    # 2. Which analytes contribute to the county signal?
    fig = plt.figure(figsize=(9.2, 4.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[2.5, 1], height_ratios=[1, .055])
    ax = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[1, 0])
    z = ppos[:, shortlist].T
    im = ax.imshow(z, vmin=0, vmax=1, cmap=style.SEQ, aspect="auto")
    ax.set_yticks(range(len(shortlist)), [counties[j]["name"] for j in shortlist], fontsize=8)
    ax.set_xticks(range(8), OUT, rotation=35, ha="right")
    for r in range(len(shortlist)):
        for k in range(8):
            val = z[r, k]
            ax.text(k, r, ">.99" if val >= .995 else f"{val:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if val > .65 else style.INK)
    ax.grid(False); ax.set_title("A  Posterior probability of a positive county effect", loc="left")
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(r"$P(\phi_{kl}>0\mid Y)$", fontsize=8); cb.outline.set_visible(False)
    axb.barh(np.arange(len(shortlist)), burden[shortlist], height=.65, color=style.OURS)
    for r, j in enumerate(shortlist):
        axb.text(burden[j] + .08, r, f"{burden[j]:.1f}", va="center", fontsize=7)
    axb.set_ylim(len(shortlist)-.5, -.5); axb.set_yticks([]); axb.set_xlim(0, 8)
    axb.set_xlabel("Expected PFAS detections\nper monitored system")
    axb.set_title("B  Fitted detection burden", loc="left"); axb.grid(axis="y", visible=False)
    style.save(fig, str(F / "fig_followup_profiles"))

    # 3. Observed detections missed by requiring an affirmative source report.
    positives = np.array([y[k].sum() for k in OUT], int)
    outside = np.array([y[k][~source].sum() for k in OUT], int)
    outside_share = 100 * outside / positives
    prev_yes = np.array([100 * y[k][source].mean() for k in OUT])
    prev_other = np.array([100 * y[k][~source].mean() for k in OUT])
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(9.2, 3.45), sharey=True)
    yy = np.arange(8)
    ax.barh(yy, outside_share, color=style.SLOT[1], height=.65)
    for k in range(8):
        ax.text(outside_share[k] + 1, k, f"{outside_share[k]:.1f}%", va="center", fontsize=8)
    ax.set_yticks(yy, OUT); ax.invert_yaxis(); ax.set_xlim(0, 103)
    ax.set_xlabel("% of observed detections outside source-yes systems")
    ax.set_title("A  A source-yes rule misses most detections", loc="left")
    axb.barh(yy-.17, prev_yes, height=.3, color=style.OURS, label=f"Source yes (n={source.sum():,})")
    axb.barh(yy+.17, prev_other, height=.3, color=style.OTHER, label=f"No affirmative report (n={(~source).sum():,})")
    axb.set_xlabel("Observed detection prevalence (%)")
    axb.set_title("B  Reporting still identifies a higher-rate group", loc="left")
    axb.legend(loc="lower right", fontsize=7)
    for a in (ax, axb): a.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=2)
    style.save(fig, str(F / "fig_source_reporting_gap"))
    csv_write(C / "source_reporting_gap.csv", [dict(pfas=nm, detections=int(positives[k]),
               detections_without_affirmative_source=int(outside[k]), outside_percent=float(outside_share[k]),
               prevalence_source_yes_percent=float(prev_yes[k]), prevalence_no_affirmative_percent=float(prev_other[k])) for k, nm in enumerate(OUT)])

    # Convergence diagnostics for the national number of counties meeting the four-PFAS event.
    national_count = np.stack([(v >= 4).sum(axis=1) for v in chain_npos])
    diag = dict(rhat=float(alib.rhat(national_count)), ess_bulk=float(alib.ess_bulk(national_count)),
                ess_tail=float(alib.ess_tail(national_count)))
    sens = np.mean(sensitivity, axis=0)
    summary = dict(date=DATE, chains=verification, retained_draws=int(npos.shape[0]),
                   n=n, counties=L, source_yes=int(source.sum()), source_not_yes=int((~source).sum()),
                   thresholds=tier_stats, selected_with_1_or_2_systems=int((selected & (count <= 2)).sum()),
                   sensitivity_095=dict(at_least_6_positive=int((sens[0] >= .95).sum()),
                                        at_least_4_above_025=int((sens[1] >= .95).sum()),
                                        at_least_4_above_05=int((sens[2] >= .95).sum())),
                   max_chain_probability_range_selected=float(np.ptp(q_by_chain[:, selected], axis=0).max()),
                   all_chains_ge_095=int((q_by_chain.min(axis=0) >= .95).sum()), national_count_diagnostics=diag,
                   shortlist=[counties[j]["name"] for j in shortlist],
                   source_gap_range_percent=[float(outside_share.min()), float(outside_share.max())],
                   inputs={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (C / "real_world_followup.json").write_text(json.dumps(summary, indent=2) + "\n")

    # LaTeX fragment; the upper-case placeholders are filled in below
    fragment = r"""\clearpage
\section*{New: county follow-up priorities and source-reporting gaps}
We use the 4,000 saved main-chain draws to identify counties for confirmatory monitoring and source investigation. For the eight PFAS, define
\[
q_l=P\!\left\{\sum_{k\in\mathrm{PFAS}}\mathbf{1}(\phi_{kl}>0)\geq4\mid\mathbf Y\right\}.
\]
The event concerns positive residual county effects under the fitted SG-BART decomposition; it does not require four observed detections in the same system. Joint draws preserve posterior dependence across PFAS. The four-of-eight rule and the probability cutoff are exploratory planning choices.
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{figures/fig_followup_map.pdf}
\caption{Counties with evidence of multi-PFAS residual excess. Orange outlines mark $q_l\geq0.95$. Map: contiguous U.S.; flags identify candidates for confirmatory sampling.}\label{fig_followup_map}
\end{figure}
\begin{table}[H]\centering\small
\caption{Evidence thresholds and monitoring scope. False flags are the posterior expected number of selected counties where the four-PFAS event is false, $\sum_{l\in S}(1-q_l)$; False (\%) divides by $|S|$. No yes is the percentage of monitored systems without an affirmative PFAS-source report.}\label{tab_followup_thresholds}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{TIER_TABLE}
\end{table}
At the 0.95 cutoff, NCOUNT counties containing NSYSTEM systems qualify; NLOW of these counties have only one or two monitored systems. Spatial borrowing permits county inference with sparse observations, but the selected counties require local confirmation. The expected false fraction is conditional on the model and is not a validated frequentist error rate.

\clearpage
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{figures/fig_followup_profiles.pdf}
\caption{Contaminant profiles for 12 follow-up candidates. Eligible counties have $q_l\geq0.95$ and are ordered by expected total system--PFAS detections. Cells show posterior support for a positive residual effect; bars show the fitted mean number of PFAS detected per system.}\label{fig_followup_profiles}
\end{figure}
\begin{table}[H]\centering\small
\caption{Illustrative follow-up shortlist. Total pairs sums the eight fitted PFAS probabilities over monitored systems in each county; a system can contribute to multiple PFAS. No yes denotes no affirmative source report.}\label{tab_followup_counties}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{COUNTY_TABLE}
\end{table}
The shortlist combines the spatial residual signal with fitted detection burden to organize confirmatory work. The model's grouped nonlinear covariate adjustment and joint county posterior provide both quantities in a common analysis. Rankings favour counties with more monitored systems; rankings do not establish comparative performance against another method. Systems serving multiple counties retain the analysis data's single primary-county assignment.

\clearpage
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{figures/fig_source_reporting_gap.pdf}
\caption{Source reports alone leave a monitoring gap. Left: percentage of observed PFAS detections in systems without an affirmative source report. Right: detection prevalence by reporting group. These are descriptive counts from the fitted sample, not prospective screening results.}\label{fig_source_reporting_gap}
\end{figure}
Only 899 of 10,082 systems have an affirmative potential-source report. Depending on the PFAS, GAPMIN--GAPMAX\% of observed detections occur among the remaining 9,183 systems. Monitoring restricted to reported sources would therefore omit most detections in this sample, despite the higher prevalence in the source-yes group. ``No affirmative report'' includes no, unknown, and missing responses coded as zero during preprocessing (the source indicator had 1.00\% missingness); it does not establish absence of a source.

\paragraph{Scope and uncertainty.}
The outcomes are detections at contaminant-specific reporting limits, not concentrations or individual exposure. EPA distinguishes UCMR reporting limits from health thresholds and UCMR results from compliance determinations.\footnote{\url{https://www.epa.gov/dwucmr/fifth-unregulated-contaminant-monitoring-rule}, accessed 14 October 2026.}
The findings support exploratory monitoring and source-investigation questions. They do not estimate treatment effects, health benefits, or out-of-sample detection gains. Residual effects depend on the covariates, priors, and allocation of geographic variation between the covariate functions and county effects.

\paragraph{Targeted checks and sensitivity.}
Binary draw ordering was checked against the saved county summaries in each chain. The national number of counties satisfying the four-PFAS event has rank-normalized split $\widehat R=RHAT$ and bulk ESS ESSVALUE. The largest between-chain range in $q_l$ among selected counties is CHAINRANGE; ALLCHAINS counties meet the 0.95 cutoff in every chain separately. At the same posterior cutoff, requiring six positive PFAS effects selects SIX counties, while requiring four effects above 0.25 or 0.50 probit units selects DELTA25 or DELTA50 counties. These are sensitivity scenarios, not health-based thresholds. Saved trees were not available; all new summaries use existing posterior output and analysis data, without refitting.
\clearpage
"""
    replacements = {"TIER_TABLE": tier_table, "COUNTY_TABLE": county_table,
                    "NCOUNT": f"{selected.sum():,}", "NSYSTEM": f"{count[selected].sum():,}",
                    "NLOW": str(summary["selected_with_1_or_2_systems"]), "GAPMIN": f"{outside_share.min():.1f}",
                    "GAPMAX": f"{outside_share.max():.1f}", "RHAT": f"{diag['rhat']:.3f}",
                    "ESSVALUE": f"{diag['ess_bulk']:,.0f}", "CHAINRANGE": f"{summary['max_chain_probability_range_selected']:.3f}",
                    "ALLCHAINS": str(summary["all_chains_ge_095"]), "SIX": str(summary["sensitivity_095"]["at_least_6_positive"]),
                    "DELTA25": str(summary["sensitivity_095"]["at_least_4_above_025"]),
                    "DELTA50": str(summary["sensitivity_095"]["at_least_4_above_05"])}
    for key, val in replacements.items():
        fragment = fragment.replace(key, val)
    (HERE / "real_world_followup.tex").write_text(fragment)
    pre = r"""\documentclass[10pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage{booktabs,graphicx,float,caption,amsmath,amssymb}
\usepackage[colorlinks=true,urlcolor=blue]{hyperref}
\captionsetup{font=small,labelfont=bf}
\setlength{\tabcolsep}{4pt}
\begin{document}
"""
    (HERE / f"UCMR5_SGBART_followup_{DATE}.tex").write_text(pre + fragment.lstrip().removeprefix("\\clearpage\n") + "\\end{document}\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-only", action="store_true", help="Redraw Figure 1 using cached county probabilities.")
    args = parser.parse_args()
    if args.map_only:
        with (ROOT / "data/counties.csv").open() as f:
            counties = list(csv.DictReader(f))
        with (C / "followup_counties.csv").open() as f:
            cached = {row["fips"]: row for row in csv.DictReader(f)}
        q = np.array([float(cached[c["fips"]]["q_four_positive"]) for c in counties])
        plot_followup_map(counties, q)
        print("Updated Figure 1 from cached probabilities; no analysis rerun.")
    else:
        main()
