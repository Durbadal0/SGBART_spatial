#!/usr/bin/env bash
## ===========================================================================
## submit_all.sh -- run the full simulation grid on a cluster (or locally).
##
##   bash submit_all.sh              submit job arrays (LSF or Slurm, auto-detected)
##   bash submit_all.sh --dry-run    print the submit commands, submit nothing
##   bash submit_all.sh --status     count finished fits per (dgm, K, n) cell
##   bash submit_all.sh --local N    run on this machine with N cores
##   bash submit_all.sh --collect    pack the summary CSVs into one .tar.gz
##   bash submit_all.sh --check      run the task-map and engine self-tests
##
## Grid (hpc/taskmap.sh): 6 DGMs x K{2,10} x 3 sample sizes x 30 reps x 48
## methods = 51840 fits; each DGM is one contiguous block of 8640 task indices.
## Re-running resumes: a fit is skipped only if its .done sentinel records the
## same chain settings (hpc/run_task.sh).  All output goes under out/.
##
## Optional environment: S32_OUT (output root), S32_DGMS (e.g. "sparse highdim"),
##   S32_FIRST/S32_LAST (index subrange, overrides S32_DGMS), S32_SCHED
##   (lsf|slurm|auto), S32_QUEUE, S32_PROJECT, S32_THROTTLE (max running tasks,
##   default 300, 0 = none), S32_MAX_ARRAY (site array-size cap, default 8640),
##   S32_WALL (24:00), S32_MEM (MB, 8000), S32_NITER/S32_BURN/S32_THIN/S32_NTEST
##   (30000/15000/50/4000), S32_ON_MISMATCH (rerun|fail|skip),
##   S32_ALLOW_LOCAL_OUT=1 (submit even if out/ looks node-local).
## ===========================================================================
set -u

MODE=submit; NCORES=""
case "${1:-}" in
  "")         ;;
  --dry-run)  MODE=dry ;;
  --status)   MODE=status ;;
  --local)    MODE=local; NCORES="${2:-}" ;;
  --collect)  MODE=collect ;;
  --check)    MODE=check ;;
  *) echo "usage: bash submit_all.sh [--dry-run | --status | --local [NCORES] | --collect | --check]"; exit 2 ;;
esac

## ---- locations, all relative to this script's folder ------------------------
HERE="$(cd "$(dirname "$0")" && pwd)"              # .../simulation/study32
BIN="$HERE/cpp/study32"
LSF="$HERE/hpc/study32_cpp.lsf"
SLURM="$HERE/hpc/study32_cpp.slurm"
LOGDIR="$HERE/hpc/logs"
[ -f "$HERE/hpc/taskmap.sh" ] || { echo "FATAL: $HERE/hpc/taskmap.sh missing -- is this a study32 folder?" >&2; exit 1; }
. "$HERE/hpc/taskmap.sh"
TOTAL=$S32_TOTAL
export S32_HOME="$HERE"

## ---- which DGMs, i.e. which contiguous index ranges -------------------------
DGMS=${S32_DGMS:-$S32_DGM_LIST}
for g in $DGMS; do s32_dgm_slot "$g" >/dev/null || exit 2; done
RANGES=""; NSEL=0
if [ -n "${S32_FIRST:-}${S32_LAST:-}" ]; then
  F=${S32_FIRST:-1}; L=${S32_LAST:-$TOTAL}
  RANGES="$F $L"; NSEL=$((L - F + 1)); DGMS="(explicit range $F..$L)"
else
  for g in $DGMS; do
    RANGES="$RANGES$(s32_dgm_range "$g")
"
    NSEL=$((NSEL + S32_STRIDE_DGM))
  done
fi

## ---- output root (default out/ in this folder) ----------------------------
## The .bin fit files of the full grid need about 3 TB, so on a cluster make
## out/ a symlink to shared scratch (ln -sfn /scratch/$USER/study32 out) or set
## S32_OUT.
: "${S32_OUT:=$HERE/out}"
if [ "$MODE" = submit ] || [ "$MODE" = local ] || [ "$MODE" = collect ]; then
  mkdir -p "$S32_OUT/cpp" || { echo "FATAL: cannot create $S32_OUT" >&2; exit 1; }
fi
OUT="$S32_OUT"
OUT_REAL=$([ -d "$OUT" ] && (cd "$OUT" && pwd -P) || echo "$OUT")
export S32_OUT="$OUT"

## Array tasks run on compute nodes, so the output must be on a shared
## filesystem.  Probe the nearest existing ancestor (--dry-run and --status
## create nothing).
PROBE="$OUT_REAL"
while [ -n "$PROBE" ] && [ "$PROBE" != / ] && [ ! -d "$PROBE" ]; do PROBE=$(dirname "$PROBE"); done
FSTYPE=$(df -T "$PROBE" 2>/dev/null | awk 'NR==2{print $2}')
if [ -z "$FSTYPE" ]; then                       # BSD df has no -T; ask mount
  DEV=$(df "$PROBE" 2>/dev/null | awk 'NR==2{print $1}')
  [ -n "$DEV" ] && FSTYPE=$(mount 2>/dev/null | awk -v d="$DEV" '$1==d {for(i=1;i<=NF;i++) if($i ~ /^\(/) {gsub(/[(),]/,"",$i); print $i; exit}}')
fi
case "$FSTYPE" in
  gpfs|lustre|nfs|nfs4|beegfs|panfs|ceph|cephfs|smbfs|cifs|autofs) SHARED=yes ;;
  "")                                                             SHARED=unknown ;;
  *)                                                              SHARED=NO ;;
esac

## ---- chain settings, exported so every task records the same values -------
THROTTLE=${S32_THROTTLE:-300}
WALL=${S32_WALL:-24:00}; MEM=${S32_MEM:-8000}; MAXA=${S32_MAX_ARRAY:-8640}
NITER=${S32_NITER:-30000}; BURN=${S32_BURN:-15000}
THIN=${S32_THIN:-50}; NTEST=${S32_NTEST:-4000}
ONMM=${S32_ON_MISMATCH:-rerun}
export S32_NITER="$NITER" S32_BURN="$BURN" S32_THIN="$THIN" S32_NTEST="$NTEST"
export S32_ON_MISMATCH="$ONMM"
S=$(( (NITER - BURN - 1) / THIN + 1 ))

## ---- build the engine if it is missing or stale ----------------------------
if [ "$MODE" != status ] && { [ ! -x "$BIN" ] || [ "$HERE/cpp/study32.cpp" -nt "$BIN" ]; }; then
  echo "building the engine: cd $HERE/cpp && make"
  ( cd "$HERE/cpp" && make ) || { echo "FATAL: build failed" >&2; exit 1; }
  echo
fi

## ---- scheduler -------------------------------------------------------------
SCHED=${S32_SCHED:-auto}
if [ "$SCHED" = auto ]; then
  if   command -v bsub   >/dev/null 2>&1; then SCHED=lsf
  elif command -v sbatch >/dev/null 2>&1; then SCHED=slurm
  else SCHED=none; fi
fi

## ---- banner: where outputs go and what will run ---------------------------
BAR="+============================================================================+"
echo "$BAR"
echo "  study32   --   WHERE EVERYTHING GOES"
echo "$BAR"
echo "  study root  : $HERE"
echo "  output root : $OUT"
[ "$OUT_REAL" != "$OUT" ] && echo "       symlink -> $OUT_REAL"
echo "  filesystem  : ${FSTYPE:-unknown}   shared=$SHARED"
echo "  fits        : $OUT/cpp/{dgm}/fits/K{K}_n{n}/rep{NN}/{model}_{link}_{weight}_{spatial}.bin"
echo "                (one per replicate x method; ~3 TB for all six DGMs -- stays on the cluster)"
echo "  sentinels   : the same paths with .done -- each RECORDS dgm/niter/burnin/thin/ntest"
echo "  summary     : $OUT/cpp/{dgm}/summary/K{K}_n{n}/rep{NN}/{method}.{metrics,params,calib,roc,runtime}.csv"
echo "                (the per-replicate RESULTS; a few GB -- this is what you download)"
echo "  logs        : $LOGDIR/"
echo "  report data : $HERE/report/data/     (bash report/aggregate.sh $OUT/cpp/{dgm})"
echo "  pdp data    : $HERE/report/data/pdp/ (bash report/run_pdp.sh   $OUT/cpp/{dgm})"
echo "  report PDF  : $HERE/report/study32_scenario_*.pdf  (bash report/make_report.sh ...)"
echo "  download    : $OUT/download/study32_results_*.tar.gz   (bash submit_all.sh --collect)"
echo "$BAR"
echo "  engine    : $BIN"
echo "  scheduler : $SCHED$([ "$SCHED" = none ] && echo '   (no bsub/sbatch here -- use --local)')"
echo "  chain     : niter=$NITER burnin=$BURN thin=$THIN ntest=$NTEST  (S=$S kept draws)"
echo "  mismatch  : S32_ON_MISMATCH=$ONMM   (a sentinel with different chain settings is NEVER skipped)"
echo "  grid      : 6 dgm x K{2,10} x 3 n x 30 reps x 48 methods = $TOTAL fits"
printf '  n ladder  :'
for g in $S32_DGM_LIST; do printf ' %s{%s}' "$g" "$(s32_n_ladder "$g" | tr ' ' ,)"; done; echo
echo "  selected  : $DGMS  -> $NSEL fits"
if [ "$OUT" = "$HERE/out" ] && [ ! -L "$HERE/out" ]; then
  echo
  echo "  NOTE: study32/out is a real directory on this filesystem. The full grid"
  echo "        writes ~3 TB of .bin fits. If that will not fit here, point it at"
  echo "        shared scratch WITHOUT changing any path you type:"
  echo "          rm -rf $HERE/out && ln -sfn /scratch_space/\$USER/study32 $HERE/out"
fi
echo

## ---- --check ---------------------------------------------------------------
if [ "$MODE" = check ]; then
  rc=0
  echo "== task map =="   ; bash "$HERE/hpc/check_taskmap.sh" || rc=1
  echo; echo "== engine: make verify ==" ; ( cd "$HERE/cpp" && make verify   2>&1 | tail -3 ) || rc=1
  echo; echo "== engine: make formcheck ==" ; ( cd "$HERE/cpp" && make formcheck 2>&1 | tail -3 ) || rc=1
  echo; [ $rc -eq 0 ] && echo "ALL SELF-TESTS PASS" || echo "SELF-TESTS FAILED"
  exit $rc
fi

## ---- --status --------------------------------------------------------------
## Counts .done sentinels per cell and lists the distinct chain settings they
## record.  More than one setting per DGM means the tree mixes chain lengths
## (possible only by hand or with S32_ON_MISMATCH=skip).
if [ "$MODE" = status ]; then
  tot=0
  for g in $S32_DGM_LIST; do
    lad=$(s32_n_ladder "$g"); gtot=0
    for K in 2 10; do for N in $lad; do
      c=$(find "$OUT/cpp/$g/fits/K${K}_n${N}" -name '*.done' 2>/dev/null | wc -l | tr -d ' ')
      printf "  %-13s K=%-3s n=%-5s %5s / 1440 fits finished\n" "$g" "$K" "$N" "$c"
      gtot=$((gtot + c)); tot=$((tot + c))
    done; done
    printf "  %-13s %-14s %5s / %s\n" "$g" TOTAL "$gtot" "$S32_STRIDE_DGM"
  done
  printf "  %-28s %5s / %s finished\n" "GRAND TOTAL" "$tot" "$TOTAL"
  echo
  echo "  chain settings recorded in the sentinels:"
  find "$OUT/cpp" -name '*.done' 2>/dev/null \
    | xargs -n 100 awk '
        FNR==1 && NR>1 { emit() }
        FNR==1 { d=n=b=t=x="" }
        { k=$1; v=$2; if (index($1,"=")>0) { split($0,a,"="); k=a[1]; v=a[2] }
          if (k=="dgm") d=v; else if (k=="niter") n=v; else if (k=="burnin") b=v;
          else if (k=="thin") t=v; else if (k=="ntest") x=v }
        END { emit() }
        function emit() {
          if (d!="" && n!="") printf("%s niter=%s burnin=%s thin=%s ntest=%s\n",d,n,b,t,x);
          else print "UNSTAMPED (no record -- will be re-run, never skipped)" }' 2>/dev/null \
    | sort | uniq -c | sed 's/^/    /'
  echo
  echo "  re-run 'bash submit_all.sh' to submit whatever is still missing."
  exit 0
fi

## ---- --collect: pack the downloadable results into one archive ------------
## Archives the per-fit summary CSVs, the .done sentinels and report/data (if
## present) into out/download/.  The large .bin fit files are not included.
if [ "$MODE" = collect ]; then
  [ -d "$OUT/cpp" ] || { echo "FATAL: $OUT/cpp does not exist -- no fits have finished yet." >&2; exit 1; }
  NCSV=$(find "$OUT/cpp" -path '*/summary/*' -name '*.csv' 2>/dev/null | wc -l | tr -d ' ')
  [ "$NCSV" -gt 0 ] || { echo "FATAL: no summary CSVs under $OUT/cpp -- no fits have finished yet." >&2; exit 1; }
  NDONE=$(find "$OUT/cpp" -name '*.done' 2>/dev/null | wc -l | tr -d ' ')
  DL="$OUT/download"; mkdir -p "$DL"
  STAMP=$(date +%Y%m%d_%H%M%S)
  TAR="$DL/study32_results_${STAMP}.tar"; TB="$TAR.gz"
  echo "  packing $NCSV summary CSVs (+ every .done sentinel) from $NDONE finished fits of $TOTAL"
  ## Build an uncompressed tar, append report/data, then gzip: this works with
  ## both GNU tar and bsdtar (neither can append to a compressed archive).
  ( cd "$OUT/cpp" && find . \( -path '*/summary/*' -name '*.csv' -o -name '*.done' \) -print ) \
    > "$DL/.files_$STAMP"
  tar -cf "$TAR" -C "$OUT/cpp" -T "$DL/.files_$STAMP" \
    || { rm -f "$DL/.files_$STAMP" "$TAR"; echo "FATAL: tar failed" >&2; exit 1; }
  [ -d "$HERE/report/data" ] && tar -rf "$TAR" -C "$HERE" report/data 2>/dev/null
  rm -f "$DL/.files_$STAMP"
  gzip -f "$TAR" || { echo "FATAL: gzip failed" >&2; exit 1; }
  echo
  echo "  wrote $TB  ($(du -h "$TB" | cut -f1))"
  echo
  echo "  download it from your laptop with:"
  echo "    scp \$USER@<cluster>:$TB ."
  echo "  (or rsync -av \$USER@<cluster>:$OUT/cpp/ ./study32_out/)"
  exit 0
fi

## ---- --local ---------------------------------------------------------------
if [ "$MODE" = local ]; then
  echo "running locally (no scheduler):"
  rc=0
  while read -r lo hi; do
    [ -z "$lo" ] && continue
    echo "  bash hpc/run_local.sh $OUT '$NCORES' $lo $hi"
    S32_DGMS= bash "$HERE/hpc/run_local.sh" "$OUT" "$NCORES" "$lo" "$hi" || rc=1
  done <<EOF
$RANGES
EOF
  exit $rc
fi

## ---- refuse node-local output (results would stay on the compute nodes) ---
if [ "$SHARED" = NO ] && [ "${S32_ALLOW_LOCAL_OUT:-0}" != 1 ]; then
  echo "!! '$OUT_REAL' is a '$FSTYPE' filesystem -- usually NODE-LOCAL disk. Each compute" >&2
  echo "!! node would write its own invisible copy and every result would be stranded." >&2
  echo "!! Use shared scratch:  ln -sfn /scratch_space/\$USER/study32 $HERE/out" >&2
  echo "!! (or export S32_OUT=...).  Set S32_ALLOW_LOCAL_OUT=1 to submit anyway." >&2
  ## A dry run still prints the commands.
  if [ "$MODE" = dry ]; then echo "!! (--dry-run: continuing so you can see the commands; a real submit would STOP here.)" >&2; echo >&2
  else exit 1; fi
fi

## ---- submit ----------------------------------------------------------------
if [ "$SCHED" = none ]; then
  if [ "$MODE" = dry ]; then
    echo "  NOTE: neither bsub nor sbatch is in PATH -- this is a dry run, so that is fine."
    echo "        Showing the LSF form; set S32_SCHED=slurm to see the sbatch form."
    SCHED=lsf
  else
    echo "FATAL: neither bsub nor sbatch found in PATH: this machine is not a submit host." >&2
    echo "       On a login node try 'module load lsf'; otherwise run: bash submit_all.sh --local" >&2
    exit 1
  fi
fi
[ "$MODE" = dry ] || mkdir -p "$LOGDIR"
if [ "$THROTTLE" -eq 0 ] 2>/dev/null; then
  echo "  throttle: NONE (all submitted tasks may run at once)"; SUF=""
else
  echo "  throttle: $THROTTLE concurrent tasks per array"; SUF="%$THROTTLE"
fi
echo "  arrays  : chunks of at most $MAXA tasks (the site's array cap); wall $WALL, mem ${MEM}MB"
if [ "$SCHED" = slurm ] && [ "$MAXA" -gt 1001 ]; then
  echo "  NOTE    : many Slurm sites cap MaxArraySize at 1001. If sbatch rejects the"
  echo "            array size, re-run with S32_MAX_ARRAY=1000."
fi
echo

n_arr=0; n_task=0
while read -r rlo rhi; do
  [ -z "$rlo" ] && continue
  lo=$rlo
  while [ "$lo" -le "$rhi" ]; do
    hi=$((lo + MAXA - 1)); [ "$hi" -gt "$rhi" ] && hi=$rhi
    n_arr=$((n_arr + 1)); JOB="study32C_${n_arr}"
    s32_decode "$lo"; glo="$S32_T_DGM"
    s32_decode "$hi"; ghi="$S32_T_DGM"
    span=$([ "$glo" = "$ghi" ] && echo "$glo" || echo "$glo..$ghi")
    echo "  $JOB : tasks $lo-$hi  ($((hi - lo + 1)) fits, $span)"
    if [ "$SCHED" = lsf ]; then
      CMD=(bsub -J "${JOB}[${lo}-${hi}]${SUF}" -n 1 -R "span[hosts=1] rusage[mem=${MEM}]"
           -W "$WALL" -o "$LOGDIR/${JOB}.%J.%I.out" -e "$LOGDIR/${JOB}.%J.%I.err")
      [ -n "${S32_QUEUE:-}" ]   && CMD+=(-q "$S32_QUEUE")
      [ -n "${S32_PROJECT:-}" ] && CMD+=(-P "$S32_PROJECT")
      if [ "$MODE" = dry ]; then
        printf '      '
        for a in "${CMD[@]}"; do
          case "$a" in *[\ \[]*) printf '"%s" ' "$a" ;; *) printf '%s ' "$a" ;; esac
        done
        printf '< %s\n' "$LSF"
      else
        "${CMD[@]}" < "$LSF" || {
          echo "SUBMIT FAILED for $JOB [$lo-$hi] -- aborting so the reported count cannot lie." >&2
          echo "  If LSF rejected the array size, retry with a smaller cap, e.g. S32_MAX_ARRAY=1000." >&2
          exit 1; }
      fi
    else
      CMD=(sbatch --job-name="$JOB" --array="${lo}-${hi}${SUF}" --export=ALL
           --ntasks=1 --cpus-per-task=1 --mem="${MEM}M" --time="${WALL}:00"
           --output="$LOGDIR/${JOB}.%A.%a.out" --error="$LOGDIR/${JOB}.%A.%a.err")
      [ -n "${S32_QUEUE:-}" ]   && CMD+=(-p "$S32_QUEUE")
      [ -n "${S32_PROJECT:-}" ] && CMD+=(-A "$S32_PROJECT")
      CMD+=("$SLURM")
      if [ "$MODE" = dry ]; then
        printf '      '
        for a in "${CMD[@]}"; do
          case "$a" in *[\ \[]*) printf '"%s" ' "$a" ;; *) printf '%s ' "$a" ;; esac
        done; echo
      else
        "${CMD[@]}" || {
          echo "SUBMIT FAILED for $JOB [$lo-$hi] -- aborting so the reported count cannot lie." >&2
          echo "  If Slurm rejected the array size, retry with S32_MAX_ARRAY=1000." >&2
          exit 1; }
      fi
    fi
    n_task=$((n_task + hi - lo + 1)); lo=$((hi + 1))
  done
done <<EOF
$RANGES
EOF

echo
if [ "$MODE" = dry ]; then echo "DRY RUN: nothing was submitted ($n_arr array(s), $n_task fits would be)."
else echo "submitted $n_arr array(s), $n_task fits."; fi
if [ "$SCHED" = lsf ]; then
  echo "  monitor : bjobs -A | grep study32C        (or: bjobs -w | head)"
else
  echo "  monitor : squeue -u \$USER -n study32C_1  (or: sacct -X --name=study32C_1)"
fi
echo "  progress: bash submit_all.sh --status     (counts .done sentinels, shows their chain stamps)"
echo "  resume  : bash submit_all.sh              (matching fits are skipped; mismatching ones are NOT)"
echo "  results : $OUT/cpp/{dgm}/summary/  ->  bash report/aggregate.sh $OUT/cpp/{dgm}  ->  $HERE/report/data/"
