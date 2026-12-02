#!/usr/bin/env bash
# Fit SG-BART to the UCMR 5 data: the exact commands and seeds behind the reported results.
#   bash run_fits.sh [P]     P = chains run in parallel (default 4)
# Model: sgbarteq (equal per-group prior scales), probit link, unweighted, assoc = both.
#   fits/main/c1..c4    main fit: 16,000 sweeps, burn-in 4,000, thin 12 (1,000 draws per chain),
#                       with partial dependence and posterior predictive checks.
#   fits/policy/c1..c4  same model, 5,000 sweeps, burn-in 2,000, thin 6, adding two-way partial
#                       dependence and population-weighted state aggregates.
#   validation/sgbart   one chain with 500 primary counties held out (validation/folds.csv).
# A finished fit leaves <out>/.done and is skipped on re-run. Each chain takes about 1-2 hours.
set -eu
cd "$(dirname "$0")"
P=${1:-4}
[ -x cpp/app_fit ] || (cd cpp && make)
mkdir -p logs

PDP2="g2_src_yes_any:g1_frac_ep_gw,g2_src_yes_any:g3_log_pop_served,g3_trt_pfas_capable_frac:g2_src_yes_any,g1_frac_ep_gw:g4_log_county_pop"
COMMON="--data data --model sgbarteq --assoc both --link probit --weight none"

{
  # name | output | seed | chain-specific options
  for c in 1 2 3 4; do
    seed=$(echo "594021 953315 932609 604616" | cut -d' ' -f$c)
    echo "main_c$c|fits/main/c$c|$seed|--niter 16000 --burnin 4000 --thin 12 --pdp 1 --ppc 1 --pdp-every 5 --pdp-grid 15 --pdp-bg 200 --save-phi"
  done
  for c in 1 2 3 4; do
    echo "policy_c$c|fits/policy/c$c|$((7000 + c))|--niter 5000 --burnin 2000 --thin 6 --pdp 0 --ppc 0 --pdp-every 5 --pdp-bg 200 --pdp2 $PDP2 --pdp2-grid 8 --agg-file data/state_id.csv --agg-weight-col g3_log_pop_served --save-phi"
  done
  echo "holdout|validation/sgbart|910143|--niter 2000 --burnin 1000 --thin 5 --folds validation/folds.csv --fold 1 --pdp 0 --ppc 0"
} | while IFS='|' read -r name out seed opts; do
  [ -f "$out/.done" ] && { echo "skip $name (done)" >&2; continue; }
  echo "mkdir -p $out && ./cpp/app_fit $COMMON --out $out --seed $seed $opts > logs/$name.log 2>&1 && touch $out/.done && echo 'finished $name'"
done | xargs -P "$P" -I{} bash -c {}
echo "all fits finished: $(date)"
