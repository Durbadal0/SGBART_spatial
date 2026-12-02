#!/usr/bin/env bash
## ===========================================================================
## local/run_competitors.sh -- fit the RF and BKMR competitors with the
## cpp/competitors binary (build it with: cd cpp && make competitors).
##
##   bash local/run_competitors.sh              # run, or resume, now
##   bash local/run_competitors.sh --after-grid # first wait for run_all.sh
##
## Uses the same 36 scenarios (in local/state/scenarios.txt, written by
## run_all.sh), 30 replications and chain (6000/3000/15/4000) as the BART grid,
## and writes into the same output tree, so report/aggregate.sh sees one chain.
##
## Arms (all probit):
##   rf    8 arms  weight{none,balanced} x cluster{none,iid} x component{on,off}
##   bkmr  2 arms  weight=none, component=on, cluster{none,iid}
##                 (the two reference arms used by the report; BKMR is costly)
##
## Environment: S32_COMP_MODELS ("rf bkmr"), S32_COMP_ONLY (file of scenario
## tags to restrict to), S32_CORES (17), S32_REPS (30), S32_KNOTS (100),
## S32_NTREE (200), S32_OUT, S32_COMP_BIN.
## ===========================================================================
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
. "$HERE/hpc/taskmap.sh"

if [ "${1:-}" = "--after-grid" ]; then
  echo "waiting for the BART grid (local/run_all.sh) to finish ..."
  while pgrep -f 'local/run_all.sh' > /dev/null 2>&1; do sleep 120; done
  echo "BART grid finished at $(date); starting the competitor pass"
fi

export S32_OUT=${S32_OUT:-$HERE/out}
export S32_COMP_BIN=${S32_COMP_BIN:-$HERE/cpp/competitors}
export S32_NITER=${S32_NITER:-6000} S32_BURN=${S32_BURN:-3000}
export S32_THIN=${S32_THIN:-15} S32_NTEST=${S32_NTEST:-4000}
export S32_KNOTS=${S32_KNOTS:-100} S32_NTREE=${S32_NTREE:-200}
NCORES=${S32_CORES:-17}
NREP=${S32_REPS:-30}
STATE="$HERE/local/state"; mkdir -p "$STATE"
[ -x "$S32_COMP_BIN" ] || { echo "FATAL: not built: $S32_COMP_BIN"; exit 1; }

## S32_COMP_MODELS selects the competitors for this pass (e.g. "rf" first, as it
## is much cheaper than BKMR).  S32_COMP_ONLY, if set, names a file of scenario
## tags (dgm_K<K>_n<n>, one per line) and restricts the pass to those cells.
COMP_MODELS=${S32_COMP_MODELS:-"rf bkmr"}
ONLY=${S32_COMP_ONLY:-}
[ -z "$ONLY" ] || [ -f "$ONLY" ] || { echo "FATAL: S32_COMP_ONLY=$ONLY not found"; exit 1; }

ARMS=""
case " $COMP_MODELS " in *" rf "*)
  for wt in none balanced; do for cl in none iid; do for cp in on off; do
    ARMS="$ARMS rf:$wt:$cl:$cp"
  done; done; done ;;
esac
case " $COMP_MODELS " in *" bkmr "*)
  for cl in none iid; do ARMS="$ARMS bkmr:none:$cl:on"; done ;;
esac
[ -n "$ARMS" ] || { echo "FATAL: S32_COMP_MODELS='$COMP_MODELS' selects no arms"; exit 2; }
NARM=$(echo $ARMS | wc -w | tr -d ' ')

SCEN="$STATE/scenarios.txt"
[ -s "$SCEN" ] || { echo "FATAL: $SCEN missing (run run_all.sh first)"; exit 1; }
NSCEN=$(wc -l < "$SCEN" | tr -d ' ')

echo "=================================================================="
echo "study32 -- COMPETITOR pass (RF + BKMR)"
echo "  out       : $S32_OUT"
echo "  chain     : niter=$S32_NITER burnin=$S32_BURN thin=$S32_THIN ntest=$S32_NTEST knots=$S32_KNOTS"
echo "  models    : $COMP_MODELS"
echo "  arms      : $NARM  ($ARMS)"
echo "  scenarios : ${ONLY:-all}"
echo "  scenarios : $NSCEN   reps: $NREP   fits: $((NSCEN * NREP * NARM))"
echo "  cores     : $NCORES"
echo "  started   : $(date)"
echo "=================================================================="

si=0
while read -r cost dgm K n; do
  si=$((si + 1))
  TAG="${dgm}_K${K}_n${n}"
  if [ -n "$ONLY" ] && ! grep -qx "$TAG" "$ONLY"; then continue; fi
  LIST="$STATE/comp_tasks_$TAG.txt"
  : > "$LIST"
  for rep in $(seq 1 "$NREP"); do
    for a in $ARMS; do
      IFS=: read -r model wt cl cp <<EOF
$a
EOF
      echo "$dgm $K $n $rep $model $wt $cl $cp" >> "$LIST"
    done
  done
  NT=$(wc -l < "$LIST" | tr -d ' ')
  echo
  echo "---- competitors $si/$NSCEN : $TAG  ($NT fits)  $(date) ----"
  echo "$TAG ($COMP_MODELS)" > "$STATE/comp_current.txt"
  ## -I passes each whole line (dgm K n rep model weight cluster component) as
  ## one argument; this also works with BSD xargs, which has no -d.
  xargs -P "$NCORES" -I{} bash "$HERE/local/comp_task.sh" "{}" < "$LIST"
  echo "---- competitors $si/$NSCEN : $TAG DONE  $(date) ----"
  echo "$TAG $COMP_MODELS $NT $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$STATE/comp_completed.txt"
done < "$SCEN"

echo
echo "COMPETITOR PASS FINISHED  $(date)"
rm -f "$STATE/comp_current.txt"
