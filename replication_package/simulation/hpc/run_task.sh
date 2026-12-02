#!/usr/bin/env bash
## ===========================================================================
## run_task.sh INDEX -- run one task (one fit) of the simulation grid.
##
## Shared by hpc/study32_cpp.lsf, hpc/study32_cpp.slurm, hpc/run_local.sh and
## local/task.sh; they differ only in where INDEX comes from.  The fit writes
## under $S32_OUT/cpp/<dgm>/ (layout in hpc/taskmap.sh).
##
## Required environment: S32_OUT (output root), S32_NITER S32_BURN S32_THIN
##   S32_NTEST (chain settings).
## Optional: S32_BIN (engine, default ../cpp/study32), S32_DRY=1 (decode and
##   print only), S32_ON_MISMATCH (see below).
##
## A fit is skipped only if its .done sentinel records the same dgm, niter,
## burnin, thin and ntest as requested now, so a tree can never mix chain
## lengths.  On a mismatch, S32_ON_MISMATCH decides:
##   rerun (default)  re-run the fit and re-stamp it
##   fail             exit 3, so the task shows as failed in the scheduler
##   skip             keep the old fit (leaves a mixed tree; prints a warning)
## ===========================================================================
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/taskmap.sh"

IDX=${1:?usage: bash run_task.sh INDEX}
OUT=${S32_OUT:?run_task.sh: set S32_OUT}
BIN=${S32_BIN:-$HERE/../cpp/study32}
NITER=${S32_NITER:?run_task.sh: set S32_NITER}
BURN=${S32_BURN:?run_task.sh: set S32_BURN}
THIN=${S32_THIN:?run_task.sh: set S32_THIN}
NTEST=${S32_NTEST:?run_task.sh: set S32_NTEST}
ONMM=${S32_ON_MISMATCH:-rerun}
case "$ONMM" in rerun|fail|skip) ;; *)
  echo "run_task.sh: S32_ON_MISMATCH must be rerun|fail|skip (got '$ONMM')" >&2; exit 2 ;;
esac

s32_decode "$IDX" || exit 2
export S32_NITER="$NITER" S32_BURN="$BURN" S32_THIN="$THIN" S32_NTEST="$NTEST"

FITDIR=$(s32_fitdir_for "$OUT" "$S32_T_DGM" "$S32_T_K" "$S32_T_N" "$S32_T_REP")
STEM=$(s32_stem "$S32_T_MODEL" "$S32_T_LINK" "$S32_T_WEIGHT" "$S32_T_SPATIAL")
DONE="$FITDIR/$STEM.done"
WANT=$(s32_stamp_key "$S32_T_DGM" "$NITER" "$BURN" "$THIN" "$NTEST")

LABEL="task $IDX -> dgm=$S32_T_DGM K=$S32_T_K n=$S32_T_N rep=$S32_T_REP method=$S32_T_METH ($STEM)"

if [ "${S32_DRY:-0}" = 1 ]; then echo "DRY  $LABEL"; echo "     $DONE"; exit 0; fi

## ---- skip, re-run or fail on an existing sentinel -------------------------
if [ -f "$DONE" ]; then
  HAVE=$(s32_stamp_read "$DONE" 2>/dev/null) || HAVE=""
  if [ "$HAVE" = "$WANT" ]; then
    echo "SKIP $LABEL  (sentinel matches: $WANT)"
    exit 0
  fi
  echo "MISMATCH $LABEL" >&2
  echo "  sentinel: ${HAVE:-<no record: empty or legacy sentinel>}" >&2
  echo "  wanted  : $WANT" >&2
  case "$ONMM" in
    fail)
      echo "  S32_ON_MISMATCH=fail -> refusing to skip AND refusing to overwrite." >&2
      exit 3 ;;
    skip)
      echo "  S32_ON_MISMATCH=skip -> accepting the old fit. THIS TREE IS NOW MIXED." >&2
      exit 0 ;;
    rerun)
      echo "  S32_ON_MISMATCH=rerun -> re-running this fit with the settings above." >&2
      rm -f "$DONE" ;;
  esac
fi

[ -x "$BIN" ] || { echo "FATAL: engine not built or not executable: $BIN" >&2; exit 4; }
mkdir -p "$FITDIR" || { echo "FATAL: cannot create $FITDIR" >&2; exit 4; }

echo "RUN  $LABEL"
"$BIN" fit --dgm "$S32_T_DGM" --K "$S32_T_K" --rep "$S32_T_REP" --n "$S32_T_N" \
           --model "$S32_T_MODEL" --link "$S32_T_LINK" --weight "$S32_T_WEIGHT" \
           --spatial "$S32_T_SPATIAL" \
           --niter "$NITER" --burnin "$BURN" --thin "$THIN" --ntest "$NTEST" \
           --outdir "$(s32_outdir_for "$OUT" "$S32_T_DGM")"
rc=$?
if [ $rc -ne 0 ]; then
  ## Remove any partial sentinel so the fit is re-run rather than skipped.
  rm -f "$DONE"
  echo "FAIL $LABEL  (engine exit $rc; sentinel removed, so this fit will be re-run)" >&2
  exit $rc
fi
s32_stamp_annotate "$DONE" "$IDX"
## The sentinel just written must record the requested settings.
GOT=$(s32_stamp_read "$DONE" 2>/dev/null) || GOT=""
if [ "$GOT" != "$WANT" ]; then
  echo "FAIL $LABEL  (the engine's sentinel says '${GOT:-<none>}', not '$WANT')" >&2
  echo "  Removing it so this fit is re-run rather than skipped." >&2
  rm -f "$DONE"
  exit 5
fi
echo "DONE $LABEL"
