#!/usr/bin/env bash
## ===========================================================================
## run_local.sh -- run grid tasks on one machine, without a scheduler.
##
##   bash run_local.sh OUTROOT [NCORES] [FIRST LAST]
##
## Runs task indices FIRST..LAST (default all 51840) through hpc/run_task.sh,
## NCORES at a time (default: detected cores - 2), with the same task map,
## output layout and .done checkpointing as the cluster drivers, so it is safe
## to re-run.  S32_DGMS restricts the run to whole DGMs; S32_NITER, S32_BURN,
## S32_THIN, S32_NTEST override the chain (default 30000/15000/50/4000).
##
## Smoke test (graded, K=2, n=500, rep 1, all 48 methods, short chains):
##   S32_NITER=300 S32_BURN=100 S32_THIN=10 S32_NTEST=400 \
##       bash run_local.sh /tmp/x 8 1 48
## ===========================================================================
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/taskmap.sh"

OUT=${1:?usage: bash run_local.sh OUTROOT [NCORES] [FIRST LAST]}
mkdir -p "$OUT" || { echo "FATAL: cannot create $OUT" >&2; exit 1; }
OUT=$(cd "$OUT" && pwd)

## cores: explicit arg, else detected - 2, else 1
DETECTED=$( (command -v nproc >/dev/null 2>&1 && nproc) \
            || sysctl -n hw.ncpu 2>/dev/null \
            || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4 )
NCORES=${2:-}                                   # empty argument = auto
[ -n "$NCORES" ] || NCORES=$((DETECTED - 2))
[ "$NCORES" -lt 1 ] 2>/dev/null && NCORES=1

FIRST=${3:-}; LAST=${4:-}

## Without FIRST/LAST, S32_DGMS selects whole DGMs (each is one contiguous
## block of 8640 indices).
RANGES=""
if [ -z "$FIRST" ] && [ -n "${S32_DGMS:-}" ]; then
  for g in $S32_DGMS; do
    r=$(s32_dgm_range "$g") || exit 2
    RANGES="$RANGES$r
"
  done
else
  [ -n "$FIRST" ] || FIRST=1
  [ -n "$LAST"  ] || LAST=$S32_TOTAL
  RANGES="$FIRST $LAST"
fi

## Validate NCORES and every range before starting.
case "$NCORES" in ''|*[!0-9]*) echo "FATAL: NCORES must be a positive integer, got '$NCORES'" >&2; exit 2 ;; esac
while read -r lo hi; do
  [ -z "$lo" ] && continue
  for v in "$lo" "$hi"; do
    case "$v" in ''|*[!0-9]*) echo "FATAL: task range must be integers, got '$lo..$hi'" >&2; exit 2 ;; esac
  done
  if [ "$lo" -lt 1 ] || [ "$hi" -gt "$S32_TOTAL" ] || [ "$lo" -gt "$hi" ]; then
    echo "FATAL: task range $lo..$hi is outside 1..$S32_TOTAL (or inverted)" >&2; exit 2
  fi
done <<EOF
$RANGES
EOF

export S32_OUT="$OUT"
export S32_BIN=${S32_BIN:-$HERE/../cpp/study32}
export S32_NITER=${S32_NITER:-30000}
export S32_BURN=${S32_BURN:-15000}
export S32_THIN=${S32_THIN:-50}
export S32_NTEST=${S32_NTEST:-4000}
export S32_ON_MISMATCH=${S32_ON_MISMATCH:-rerun}
[ -x "$S32_BIN" ] || { echo "FATAL: engine not built: $S32_BIN"; echo "  run:  cd $HERE/../cpp && make"; exit 1; }

echo "study32 local run"
echo "  engine   : $S32_BIN"
echo "  writes   : $OUT/cpp/<dgm>/{fits,summary}/..."
echo "  cores    : $NCORES"
echo "  chain    : niter=$S32_NITER burnin=$S32_BURN thin=$S32_THIN ntest=$S32_NTEST"
echo "  mismatch : S32_ON_MISMATCH=$S32_ON_MISMATCH"
echo "  ranges   :"
while read -r lo hi; do
  [ -z "$lo" ] && continue
  s32_decode "$lo" >/dev/null
  printf '    %6s .. %-6s  (%s)\n' "$lo" "$hi" "$S32_T_DGM"
done <<EOF
$RANGES
EOF

RC=0
while read -r lo hi; do
  [ -z "$lo" ] && continue
  seq "$lo" "$hi" | xargs -P "$NCORES" -I{} bash "$HERE/run_task.sh" {} || RC=1
done <<EOF
$RANGES
EOF

echo "done. finished fits: $(find "$OUT/cpp" -name '*.done' 2>/dev/null | wc -l | tr -d ' ')"
exit $RC
