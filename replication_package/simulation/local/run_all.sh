#!/usr/bin/env bash
## ===========================================================================
## local/run_all.sh -- run the probit arms of the grid on one machine,
## one scenario at a time.
##
##   bash local/run_all.sh              # run, or resume, everything
##   S32_CORES=8 bash local/run_all.sh  # parallel fits (default 17)
##
## The DGM uses pi = Phi(eta), so only the 24 probit arms of the 48 methods are
## run (6 models x 2 weightings x spatial on/off): 36 scenarios (6 dgm x
## K{2,10} x 3 n) x 30 reps x 24 methods = 25920 fits.  Scenarios run in order
## of increasing cost (K*n); within a scenario, tasks run rep by rep so all
## methods have nearly the same number of finished replications at any time.
## Each fit goes through local/task.sh; finished fits are skipped on re-run.
## Other settings: S32_OUT, S32_REPS, S32_PDP_REPS, S32_NITER/S32_BURN/
## S32_THIN/S32_NTEST (default 6000/3000/15/4000).  Progress: local/state/.
## ===========================================================================
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
. "$HERE/hpc/taskmap.sh"

export S32_OUT=${S32_OUT:-$HERE/out}
export S32_BIN=${S32_BIN:-$HERE/cpp/study32}
export S32_NITER=${S32_NITER:-6000}
export S32_BURN=${S32_BURN:-3000}
export S32_THIN=${S32_THIN:-15}
export S32_NTEST=${S32_NTEST:-4000}
export S32_ON_MISMATCH=${S32_ON_MISMATCH:-rerun}
export S32_PDP_REPS=${S32_PDP_REPS:-8}
NCORES=${S32_CORES:-17}
NREP=${S32_REPS:-30}
STATE="$HERE/local/state"
mkdir -p "$STATE" "$S32_OUT"

## method 1..48 -> probit iff ((m-1) % 8) < 4   (taskmap.sh: link is bit 2)
PROBIT_METHODS=""
for m in $(seq 1 48); do
  [ $(( ((m - 1) % 8) / 4 )) -eq 0 ] && PROBIT_METHODS="$PROBIT_METHODS $m"
done
NMETH=$(echo $PROBIT_METHODS | wc -w | tr -d ' ')

[ -x "$S32_BIN" ] || { echo "FATAL: engine not built ($S32_BIN); run: cd cpp && make" >&2; exit 1; }

## ---- the scenario list, ascending cost -------------------------------------
SCEN="$STATE/scenarios.txt"
: > "$SCEN"
for dgm in $S32_DGM_LIST; do
  for K in 2 10; do
    for n in $(s32_n_ladder "$dgm"); do
      printf '%012d %s %s %s\n' $((K * n)) "$dgm" "$K" "$n" >> "$SCEN"
    done
  done
done
sort -k1,1n -o "$SCEN" "$SCEN"
NSCEN=$(wc -l < "$SCEN" | tr -d ' ')

echo "=================================================================="
echo "study32 -- full grid, local, probit arms only"
echo "  engine    : $S32_BIN"
echo "  out       : $S32_OUT"
echo "  chain     : niter=$S32_NITER burnin=$S32_BURN thin=$S32_THIN ntest=$S32_NTEST"
echo "              -> S=$(( (S32_NITER - S32_BURN - 1) / S32_THIN + 1 )) kept draws"
echo "  scenarios : $NSCEN   reps: $NREP   methods: $NMETH (probit only)"
echo "  fits      : $((NSCEN * NREP * NMETH))"
echo "  cores     : $NCORES"
echo "  pdp       : focus arms (*_probit_none_on), reps 1..$S32_PDP_REPS"
echo "  started   : $(date)"
echo "=================================================================="

si=0
while read -r cost dgm K n; do
  si=$((si + 1))
  TAG="${dgm}_K${K}_n${n}"
  LIST="$STATE/tasks_$TAG.txt"
  : > "$LIST"
  for rep in $(seq 1 "$NREP"); do
    for m in $PROBIT_METHODS; do
      s32_index "$dgm" "$K" "$n" "$rep" "$m" >> "$LIST" || exit 2
    done
  done
  NT=$(wc -l < "$LIST" | tr -d ' ')
  echo
  echo "---- scenario $si/$NSCEN : $TAG  ($NT tasks)  $(date) ----"
  echo "$TAG" > "$STATE/current.txt"
  date +%s > "$STATE/current_start.txt"
  xargs -P "$NCORES" -I{} bash "$HERE/local/task.sh" {} < "$LIST"
  nd=$(find "$S32_OUT/cpp/$dgm/summary/K${K}_n${n}" -name '*.metrics.csv' 2>/dev/null | wc -l | tr -d ' ')
  echo "---- scenario $si/$NSCEN : $TAG DONE -- $nd/$NT metrics files  $(date) ----"
  echo "$TAG $nd/$NT $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$STATE/completed.txt"
done < "$SCEN"

echo
echo "ALL SCENARIOS FINISHED  $(date)"
echo "finished fits: $(find "$S32_OUT/cpp" -name '*.done' 2>/dev/null | wc -l | tr -d ' ')"
rm -f "$STATE/current.txt"
