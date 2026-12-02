"""Build the PFAS key-figures document (figures and concise captions only).

    python3 build_short.py [--source-only]

Needs report/figures/<name>.pdf for every entry of FIGS (made by descriptive.py,
analysis.py, prediction.py, policy.py, real_world_followup.py and
../validation/compare.py evaluate).  Writes UCMR5_SGBART_key_figures.tex and,
unless --source-only, compiles it twice with pdflatex (log in *.build.log).
"""
import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PDFLATEX = "pdflatex"   # must be on PATH
PRE = r"""\documentclass[10pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage{graphicx,float,caption,amsmath,amssymb}
\captionsetup{font=small,labelfont=bf,skip=4pt}
\pagestyle{empty}
\begin{document}
"""

# (figure file stem, caption, width), in document order
FIGS = [
    ("fig_followup_map", r"County follow-up probability $q_l=P\{\sum_{k\in\mathrm{PFAS}}\mathbf1(\phi_{kl}>0)\geq4\mid\mathbf Y\}$ for eight PFAS; $\phi_{kl}$ is the adjusted county effect. Orange: $q_l\geq0.95$. Map: contiguous U.S.; flags identify candidates for confirmatory sampling.", r"\linewidth"),
    ("fig_followup_profiles", r"Cells: $P(\phi_{kl}>0\mid\mathbf Y)$, support for a positive adjusted county effect. Bars: $B_l=n_l^{-1}\sum_{i\in l}\sum_{k\in\mathrm{PFAS}}\widehat\pi_{ik}$, expected PFAS detections per system ($n_l$: systems; $\widehat\pi_{ik}$: posterior mean detection probability). Twelve counties with $q_l\geq0.95$, ranked by total expected detections $n_lB_l$.", r"\linewidth"),
    ("fig_county_holdout_pilot", r"Exploratory prediction for 2,048 systems in 500 held-out counties, averaged across eight PFAS. Lower Brier scores and higher AUROC and top-10\% detection capture are better. The short SG-BART chain has inadequate mixing (scalar effective sample sizes 2--20); apparent gains remain provisional.", r"\linewidth"),
    ("fig_detect_maps", r"Observed county detection proportions for lithium and eight PFAS in EPA UCMR~5 (10,082 systems, 2,499 counties). Detection means at least one result at or above the analyte's minimum reporting level. Darker blue indicates a larger proportion; maps show the contiguous U.S.", r"\linewidth"),
    ("fig_traces", r"Parameter traces from four main chains, with 1,000 retained draws per chain; colours identify chains. Overlapping, trend-free traces support mixing assessment but do not establish convergence.", r"\linewidth"),
    ("fig_hyper_posteriors", r"Posterior distributions (bars) and priors (lines) for spatial dependence $\rho$, correlation among contaminant baseline intercepts $\varrho$, and baseline-intercept variance $\sigma^2_\alpha$.", r"\linewidth"),
    ("fig_tau_mu", r"County-effect scale $\tau_k^2$ (left) and overall probit level $\mu_k$ (right), by contaminant. Points: posterior medians; bars: 50\% and 95\% credible intervals. Lower $\mu_k$ indicates rarer detection.", r"0.9\linewidth"),
    ("fig_vardec", r"Posterior mean shares of summed component variance, including county effects (left) and restricted to the four exposure groups (right). Components need not be orthogonal; these shares describe the fitted decomposition, not explained variance or causal importance.", r"\linewidth"),
    ("fig_pdp_matrix", r"Partial dependence of detection probability, averaged over 200 background systems per chain. Lines or points: posterior means; bands: 95\% credible intervals. Curves describe adjusted associations, not causal effects.", r"\linewidth"),
    ("fig_phi_mean", r"Posterior mean county effects on the probit scale, after covariate adjustment. Red indicates higher fitted detection propensity than the covariates alone suggest; blue indicates lower propensity.", r"\linewidth"),
    ("fig_phi_prob", r"Posterior probability of a positive county effect after covariate adjustment. Red supports higher residual detection propensity; blue supports lower propensity; grey indicates uncertainty.", r"\linewidth"),
    ("fig_roc", r"In-sample receiver operating characteristic curves: true-positive versus false-positive rates across fitted-probability thresholds. Curves nearer the upper-left corner indicate better discrimination; titles report area under the curve (AUC).", r"0.66\linewidth"),
    ("fig_pred_dist", r"In-sample fitted detection probabilities for detected (orange) and nondetected (blue) systems. Less overlap indicates greater separation. Each histogram has unit area; heights are densities, not counts.", r"0.8\linewidth"),
    ("fig_gain", r"In-sample share of observed detections captured by selecting systems with the highest fitted probabilities. Diagonal: random ranking; dashed: perfect ranking; vertical dotted line: top 10\% of systems. Titles report top-10\% capture and its maximum possible value.", r"0.78\linewidth"),
    ("fig_county_obsfit", r"In-sample observed versus fitted detection proportions for 585 counties with at least five systems. Point size scales with the square root of system count; $r$ is correlation. County effects contribute directly to this agreement.", r"0.75\linewidth"),
    ("fig_group_importance", r"Each exposure group's share of the summed fitted variances across the four groups. Points: posterior medians; lines: 95\% credible intervals. Shares describe relative contributions within the model, not causal importance.", r"\linewidth"),
    ("fig_within_group", r"Covariate importance measured by the range of partial-dependence probabilities, in percentage points. Bars: posterior mean across eight PFAS; lines: 95\% credible intervals; diamonds: lithium. Larger ranges indicate stronger fitted associations.", r"\linewidth"),
    ("fig_policy_effects", r"Partial-dependence contrasts in detection probability (percentage points). Indicators and shares vary from 0 to 1; system size and county population vary from their 2nd to 98th percentiles. Asterisks mark 95\% credible intervals excluding zero. Contrasts are associations, not causal effects.", r"\linewidth"),
    ("fig_interactions", r"Two-way partial dependence of detection probability; bands show 95\% credible intervals. Nonparallel probability curves describe how fitted associations vary across conditions; they alone establish neither latent-scale interactions nor causal effects.", r"\linewidth"),
    ("fig_policy_maps", r"County mean expected PFAS detections per system (left) and number of PFAS with $>90\%$ posterior support for a positive county effect after covariate adjustment (right). Both summarize the eight PFAS and can guide confirmatory monitoring.", r"\linewidth"),
    ("fig_states", r"Population-weighted model estimates for systems with any of eight PFAS detections: served-population totals (left) and share of monitored-system population (right). Lines: 95\% credible intervals. Served-population sums are not estimates of individual exposure.", r"\linewidth"),
]


def main():
    """Write the .tex source and, unless --source-only, build the PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true", help="Update the open TeX source without compiling.")
    args = parser.parse_args()
    parts = [PRE]
    for name, caption, width in FIGS:
        if not (HERE / "figures" / f"{name}.pdf").is_file():
            raise FileNotFoundError(f"Missing figure: {name}.pdf")
        parts.append(
            "\\begin{figure}[H]\\centering\n"
            f"\\includegraphics[width={width}]{{figures/{name}.pdf}}\n"
            f"\\caption{{{caption}}}\\label{{{name}}}\n"
            "\\end{figure}\n\n"
        )
    parts.append("\\end{document}\n")
    tex = HERE / "UCMR5_SGBART_key_figures.tex"
    tex.write_text("".join(parts))
    print(f"Updated {tex}: {len(FIGS)} figures with captions only.")
    if not args.source_only:
        for _ in range(2):
            result = subprocess.run(
                [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", tex.name],
                cwd=HERE, capture_output=True, text=True,
            )
            tex.with_suffix(".build.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise SystemExit(result.stdout[-2000:])
        print(f"Built {tex.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
