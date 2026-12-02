#!/usr/bin/env bash
## ===========================================================================
## local/comp_task.sh "DGM K N REP MODEL WEIGHT CLUSTER COMPONENT"
##
## One competitor fit (rf or bkmr, probit link) for local/run_competitors.sh.
## As in hpc/run_task.sh, the fit is skipped only if its .done sentinel records
## the requested niter and ntest; otherwise it is (re)run.
## ===========================================================================
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
read -r DGM K N REP MODEL WEIGHT CLUSTER COMPONENT <<EOF
$1
EOF
OUT=${S32_OUT:?comp_task.sh: set S32_OUT}
BIN=${S32_COMP_BIN:-$HERE/cpp/competitors}
NITER=${S32_NITER:-6000}; BURN=${S32_BURN:-3000}; THIN=${S32_THIN:-15}
NTEST=${S32_NTEST:-4000}; KNOTS=${S32_KNOTS:-100}; NTREE=${S32_NTREE:-200}

MNAME=$MODEL; [ "$COMPONENT" = off ] && MNAME="${MODEL}pool"
SP=off; [ "$CLUSTER" = iid ] && SP=iid
STEM="${MNAME}_probit_${WEIGHT}_${SP}"
FITDIR=$(printf '%s/cpp/%s/fits/K%s_n%s/rep%02d' "$OUT" "$DGM" "$K" "$N" "$REP")
DONE="$FITDIR/$STEM.done"

## RF is a point estimator and records niter 0, so only ntest is compared.
if [ "$MODEL" = rf ]; then WANT="niter 0|ntest $NTEST"; else WANT="niter $NITER|ntest $NTEST"; fi
if [ -f "$DONE" ]; then
  HN=$(awk '$1=="niter"{print $2}' "$DONE" 2>/dev/null)
  HT=$(awk '$1=="ntest"{print $2}' "$DONE" 2>/dev/null)
  HAVE="niter ${HN:-?}|ntest ${HT:-?}"
  if [ "$HAVE" = "$WANT" ]; then echo "SKIP $STEM $DGM K$K n$N rep$REP"; exit 0; fi
  echo "MISMATCH $STEM $DGM K$K n$N rep$REP: had '$HAVE', want '$WANT' -- re-running" >&2
  rm -f "$DONE"
fi

"$BIN" fit --dgm "$DGM" --K "$K" --rep "$REP" --n "$N" --ntest "$NTEST" \
    --model "$MODEL" --link probit --weight "$WEIGHT" --cluster "$CLUSTER" \
    --component "$COMPONENT" --niter "$NITER" --burnin "$BURN" --thin "$THIN" \
    --knots "$KNOTS" --ntree "$NTREE" --outdir "$OUT/cpp/$DGM" > /dev/null
rc=$?
[ $rc -eq 0 ] || { rm -f "$DONE"; echo "FAIL $STEM $DGM K$K n$N rep$REP (exit $rc)" >&2; exit $rc; }
exit 0
