#!/usr/bin/env bash
## ===========================================================================
## local/task.sh INDEX -- one grid task for local/run_all.sh:
##
##   1. hpc/run_task.sh INDEX   (decode, skip-if-done check, fit)
##   2. for a reference arm (<model>_probit_none_on) with rep <= S32_PDP_REPS
##      (default 8), run the engine's `pdp` command, writing
##      report/data/pdp/<dgm>_K<K>_n<n>_rep<NN>_<stem>.pdp{1d,2d}.csv
##   3. delete the .bin fit file to save disk space
##
## The .done sentinel and summary CSVs are kept, so a re-run still skips the
## fit.  If the pdp step fails, the .bin is kept so it can be retried.
## ===========================================================================
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
. "$HERE/hpc/taskmap.sh"

IDX=${1:?usage: task.sh INDEX}
s32_decode "$IDX" || exit 2

bash "$HERE/hpc/run_task.sh" "$IDX"
rc=$?
[ $rc -eq 0 ] || exit $rc

FITDIR=$(s32_fitdir_for "${S32_OUT:?}" "$S32_T_DGM" "$S32_T_K" "$S32_T_N" "$S32_T_REP")
STEM=$(s32_stem "$S32_T_MODEL" "$S32_T_LINK" "$S32_T_WEIGHT" "$S32_T_SPATIAL")
FIT="$FITDIR/$STEM.bin"
[ -f "$FIT" ] || exit 0            # already cleaned by an earlier run (SKIP path)

pdp_ok=1
if [ "$S32_T_LINK" = probit ] && [ "$S32_T_WEIGHT" = none ] && [ "$S32_T_SPATIAL" = on ] \
   && [ "$S32_T_REP" -le "${S32_PDP_REPS:-8}" ]; then
  PDIR="${S32_PDP_DIR:-$HERE/report/data/pdp}"
  mkdir -p "$PDIR"
  PRE=$(printf '%s/%s_K%s_n%s_rep%02d_%s' "$PDIR" "$S32_T_DGM" "$S32_T_K" "$S32_T_N" "$S32_T_REP" "$STEM")
  if [ ! -s "$PRE.pdp1d.csv" ] || [ ! -s "$PRE.pdp2d.csv" ]; then
    if "$HERE/cpp/study32" pdp --fit "$FIT" --out "$PRE" \
         --nbg "${S32_PDP_NBG:-150}" --stride "${S32_PDP_STRIDE:-5}" >/dev/null 2>&1; then
      echo "PDP  $(basename "$PRE")"
    else
      pdp_ok=0
      rm -f "$PRE.pdp1d.csv" "$PRE.pdp2d.csv"
      echo "PDPFAIL $PRE  (.bin KEPT for a retry)" >&2
    fi
  fi
fi

if [ "$pdp_ok" = 1 ]; then rm -f "$FIT"; fi
exit 0
