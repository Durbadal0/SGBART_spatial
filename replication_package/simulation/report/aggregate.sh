#!/usr/bin/env bash
# ===========================================================================
# aggregate.sh -- concatenate the per-fit summary CSVs written by the engine
# into report/data/{metrics,params,calib,roc,runtime}.csv.
#
#   bash report/aggregate.sh OUT/cpp/graded                  one DGM (usual)
#   bash report/aggregate.sh OUT/cpp/graded OUT/cpp/sparse   several, stacked
#   bash report/aggregate.sh OUT/cpp                         every DGM under it
#
# Reads <root>/summary/K*_n*/rep??/*.csv and the .done sentinels under
# <root>/fits.  Also writes report/data/chain_stamp.txt (chain settings found).
# Every row carries a dgm column.  Two checks are fatal: all files of one kind
# must share a header, and all MCMC sentinels must record the same chain
# settings (override with S32_ALLOW_MIXED_CHAIN=1).
# ===========================================================================
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: bash aggregate.sh OUT/cpp/<dgm> [more roots...]"; exit 2; }

## Resolve the arguments to absolute paths before the cd below.  An argument
## is either one DGM root (has summary/) or a folder of DGM roots.
ROOTS=""
for a in "$@"; do
  [ -d "$a" ] || { echo "ERROR: $a does not exist"; exit 1; }
  abs=$(cd "$a" && pwd)
  if [ -d "$abs/summary" ]; then
    ROOTS="$ROOTS $abs"
  else
    found=""
    for d in "$abs"/*/; do [ -d "$d/summary" ] && { found="$found ${d%/}"; }; done
    [ -n "$found" ] || { echo "ERROR: neither $abs/summary nor any $abs/<dgm>/summary exists"; exit 1; }
    ROOTS="$ROOTS$found"
  fi
done
cd "$(dirname "$0")"
mkdir -p data
echo "reading  :$ROOTS"
echo "writing  : $(pwd)/data"

# ---- check: one set of chain settings across the tree ---------------------
## Sentinels are `key value` lines (see hpc/taskmap.sh).  FNR==1 marks a new
## file (portable replacement for GNU awk's ENDFILE).
STAMPS=$(for r in $ROOTS; do
           find "$r/fits" -name '*.done' 2>/dev/null | xargs -n 100 awk '
             FNR==1 && NR>1 { emit() }
             FNR==1 { d=n=b=t=x=e="" }
             { k=$1; v=$2; if (index($1,"=")>0) { split($0,a,"="); k=a[1]; v=a[2] }
               if (k=="dgm") d=v; else if (k=="niter") n=v; else if (k=="burnin") b=v;
               else if (k=="thin") t=v; else if (k=="ntest") x=v
               else if (k=="estimator") e=v }
             END { emit() }
             function emit() {
               ## A point estimator (RF) runs no chain: list it, but leave it
               ## out of the one-chain check below.
               if (e=="point") { printf("POINT-ESTIMATOR-NO-CHAIN dgm=%s ntest=%s\n",d,x); return }
               if (d!="" && n!="") printf("dgm=%s niter=%s burnin=%s thin=%s ntest=%s\n",d,n,b,t,x);
               else print "UNSTAMPED-SENTINEL" }' 2>/dev/null
         done | sort | uniq -c | sed 's/^ *//')
if [ -z "$STAMPS" ]; then
  echo "NOTE: no .done sentinels found next to the summary CSVs -- cannot verify chain settings."
  echo "no sentinels found under:$ROOTS" > data/chain_stamp.txt
else
  ## Point estimators are written to chain_stamp.txt but not counted.
  NSTAMP=$(printf '%s\n' "$STAMPS" | grep -cv 'POINT-ESTIMATOR-NO-CHAIN' || true)
  [ -n "$NSTAMP" ] || NSTAMP=0
  printf '%s\n' "$STAMPS" > data/chain_stamp.txt
  printf '%s\n' "$STAMPS" | sed 's/^/  chain: /'
  if [ "$NSTAMP" -gt 1 ] && [ "${S32_ALLOW_MIXED_CHAIN:-0}" != 1 ]; then
    echo "ERROR: this tree mixes $NSTAMP distinct chain settings (or has unstamped sentinels)."
    echo "       Aggregating it would average fits that are not comparable."
    echo "       Re-run the odd cells (submit_all.sh re-runs them automatically), or set"
    echo "       S32_ALLOW_MIXED_CHAIN=1 if you know why the tree is mixed."
    exit 1
  fi
fi

# ---- check: one header per kind; then concatenate -------------------------
for kind in metrics params calib roc runtime; do
  files=$(for r in $ROOTS; do find "$r/summary" -name "*.${kind}.csv"; done | sort)
  if [ -z "$files" ]; then
    echo "WARN: no ${kind} files under$ROOTS"
    continue
  fi
  first=$(printf '%s\n' "$files" | head -1)
  head -1 "$first" > "data/${kind}.csv"
  nhdr=$(printf '%s\n' "$files" | xargs -n 200 awk 'FNR == 1' | sort -u | wc -l | tr -d ' ')
  if [ "$nhdr" -ne 1 ]; then
    echo "ERROR: ${kind} files do not share one header ($nhdr distinct) -- the tree mixes"
    echo "       engine versions; re-run those fits or aggregate them separately:"
    printf '%s\n' "$files" | xargs -n 200 awk 'FNR == 1' | sort -u | sed 's/^/         /'
    exit 1
  fi
  printf '%s\n' "$files" | xargs -n 200 awk 'FNR > 1' >> "data/${kind}.csv"
  echo "data/${kind}.csv: $(( $(wc -l < "data/${kind}.csv") - 1 )) rows from $(printf '%s\n' "$files" | wc -l | tr -d ' ') files"
done
