#!/usr/bin/env bash
# Produce every application table and figure from the finished fits (run run_fits.sh first),
# then compile the key-figures PDF. Needs python3 with numpy, scipy and matplotlib;
# scikit-learn for the held-out baselines; pdflatex on PATH for the final PDF.
set -eu
cd "$(dirname "$0")"
mkdir -p report/figures report/tables report/cache
( cd report
  python3 descriptive.py           # raw-data maps and summaries
  python3 analysis.py              # convergence, hyperparameters, county effects, PDP, variance shares
  python3 prediction.py            # in-sample ROC, fitted-probability distributions, gain, county fit
  python3 policy.py                # contrasts, interactions, burden maps, state population totals
  python3 real_world_followup.py   # follow-up counties map and profiles
)
python3 validation/compare.py baselines   # prevalence, ridge logistic, random forest on the same split
python3 validation/compare.py evaluate    # held-out scores and figure
python3 report/build_short.py             # report/UCMR5_SGBART_key_figures.pdf
