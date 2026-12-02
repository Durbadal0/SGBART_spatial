#!/usr/bin/env bash
## ===========================================================================
## taskmap.sh -- the task map, index 1..51840 <-> (dgm, K, n, rep, method).
## Sourced (not run) by hpc/study32_cpp.lsf, hpc/study32_cpp.slurm,
## hpc/run_local.sh, hpc/run_task.sh, submit_all.sh and local/*.sh.
##
## Grid: 6 DGMs x K{2,10} x 3 sample sizes x 30 reps x 48 methods = 51840.
## Mixed radix, method fastest:
##   i - 1 = (((d*2 + k)*3 + s)*30 + r)*48 + m
##   d dgm 0..5 (stride 8640), k K 0..1 (4320), s n 0..2 (1440),
##   r rep 0..29 (48), m method 0..47 (1).
## Each DGM is therefore one contiguous block of 8640 indices:
##   graded 1-8640, flat 8641-17280, prior 17281-25920,
##   spatialheavy 25921-34560, highdim 34561-43200, sparse 43201-51840.
##
## Sample sizes: n in {500, 1500, 4000}, except highdim (p = 72) which uses
## {250, 500, 1000}.  The engine gives n = 250 and 1000 their own seed block,
## so every (dgm, K, n, rep) cell still has a distinct data seed.
## Methods 1..48 = model x link x weight x spatial (spatial fastest); this must
## agree with method_index() in cpp/study32.cpp.
## ===========================================================================

## ---- radices ---------------------------------------------------------------
S32_NDGM=6
S32_NK=2
S32_NN=3
S32_NREP=30
S32_NMETH=48
S32_STRIDE_REP=$S32_NMETH                       #   48
S32_STRIDE_N=$((S32_NREP * S32_STRIDE_REP))     # 1440
S32_STRIDE_K=$((S32_NN * S32_STRIDE_N))         # 4320
S32_STRIDE_DGM=$((S32_NK * S32_STRIDE_K))       # 8640
S32_TOTAL=$((S32_NDGM * S32_STRIDE_DGM))        # 51840

## ---- the DGM axis ----------------------------------------------------------
S32_DGM_LIST="graded flat prior spatialheavy highdim sparse"

## per-DGM sample-size ladder, three entries each, low to high
s32_n_ladder() {
  case "$1" in
    graded|flat|prior|spatialheavy) echo "500 1500 4000" ;;
    highdim)                        echo "250 500 1000"  ;;
    sparse)                         echo "500 1500 4000" ;;
    *) echo "taskmap: unknown dgm '$1'" >&2; return 1 ;;
  esac
}

## name -> slot 0..5   (empty + status 1 if unknown)
s32_dgm_slot() {
  local i=0 g
  for g in $S32_DGM_LIST; do
    [ "$g" = "$1" ] && { echo "$i"; return 0; }
    i=$((i + 1))
  done
  echo "taskmap: unknown dgm '$1' (want one of: $S32_DGM_LIST)" >&2
  return 1
}

## contiguous 1-based index range of one DGM: `s32_dgm_range sparse` -> "43201 51840"
s32_dgm_range() {
  local d; d=$(s32_dgm_slot "$1") || return 1
  echo "$((d * S32_STRIDE_DGM + 1)) $(((d + 1) * S32_STRIDE_DGM))"
}

## ---- decode ----------------------------------------------------------------
## s32_decode INDEX  ->  sets S32_T_{DGM,K,N,REP,METH,MODEL,LINK,WEIGHT,SPATIAL}
## Returns 2 (and sets nothing) if INDEX is outside 1..51840.
s32_decode() {
  local i="$1" i0 d k s r m mi ladder
  case "$i" in ''|*[!0-9]*) echo "taskmap: index '$i' is not a positive integer" >&2; return 2 ;; esac
  if [ "$i" -lt 1 ] || [ "$i" -gt "$S32_TOTAL" ]; then
    echo "taskmap: index $i is outside 1..$S32_TOTAL" >&2; return 2
  fi
  i0=$((i - 1))
  m=$((i0 % S32_NMETH));   i0=$((i0 / S32_NMETH))
  r=$((i0 % S32_NREP));    i0=$((i0 / S32_NREP))
  s=$((i0 % S32_NN));      i0=$((i0 / S32_NN))
  k=$((i0 % S32_NK));      d=$((i0 / S32_NK))

  ## No command substitution below, so decoding many indices stays fast.
  ## `set --` inside a function rebinds only the function's own positionals.
  set -- $S32_DGM_LIST
  eval "S32_T_DGM=\${$((d + 1))}"
  if [ "$k" -eq 0 ]; then S32_T_K=2; else S32_T_K=10; fi
  case "$S32_T_DGM" in
    graded|flat|prior|spatialheavy) set -- 500 1500 4000 ;;
    highdim)                        set -- 250 500 1000  ;;
    sparse)                         set -- 500 1500 4000 ;;
    *) echo "taskmap: unknown dgm '$S32_T_DGM'" >&2; return 1 ;;
  esac
  eval "S32_T_N=\${$((s + 1))}"
  S32_T_REP=$((r + 1))
  S32_T_METH=$((m + 1))

  ## method 1..48 -> factors (model outer, then link, weight, spatial fastest)
  mi=$m
  case $((mi / 8)) in
    0) S32_T_MODEL=glm ;;   1) S32_T_MODEL=ubart ;;    2) S32_T_MODEL=sgbart ;;
    3) S32_T_MODEL=ibart ;; 4) S32_T_MODEL=sgbarteq ;; 5) S32_T_MODEL=pbart ;;
  esac
  if [ $(((mi % 8) / 4)) -eq 0 ]; then S32_T_LINK=probit;  else S32_T_LINK=logit;    fi
  if [ $(((mi % 4) / 2)) -eq 0 ]; then S32_T_WEIGHT=none;  else S32_T_WEIGHT=balanced; fi
  if [ $((mi % 2))       -eq 0 ]; then S32_T_SPATIAL=on;   else S32_T_SPATIAL=off;   fi
  return 0
}

## ---- encode (the inverse of s32_decode) -----------------------------------
## s32_index DGM K N REP METHOD  ->  sets S32_I and echoes it.
## Returns 2 if the cell is not on the grid (unknown dgm, K not in {2,10}, n not
## on that DGM's ladder, rep outside 1..30, method outside 1..48).
## local/run_all.sh uses it to list the task indices of one scenario.
s32_index() {
  local g="$1" K="$2" N="$3" rep="$4" meth="$5" d k s i=0 x
  d=""
  for x in $S32_DGM_LIST; do [ "$x" = "$g" ] && { d=$i; break; }; i=$((i + 1)); done
  [ -n "$d" ] || { echo "taskmap: unknown dgm '$g'" >&2; return 2; }
  case "$K" in 2) k=0 ;; 10) k=1 ;; *) echo "taskmap: K must be 2 or 10 (got '$K')" >&2; return 2 ;; esac
  case "$g" in
    graded|flat|prior|spatialheavy) set -- 500 1500 4000 ;;
    highdim)                        set -- 250 500 1000  ;;
    sparse)                         set -- 500 1500 4000 ;;
  esac
  s=""; i=0
  for x in "$@"; do [ "$x" = "$N" ] && { s=$i; break; }; i=$((i + 1)); done
  [ -n "$s" ] || { echo "taskmap: n=$N is not on $g's ladder ($*)" >&2; return 2; }
  case "$rep"  in ''|*[!0-9]*) return 2 ;; esac
  case "$meth" in ''|*[!0-9]*) return 2 ;; esac
  [ "$rep"  -ge 1 ] && [ "$rep"  -le "$S32_NREP"  ] || { echo "taskmap: rep $rep outside 1..$S32_NREP" >&2; return 2; }
  [ "$meth" -ge 1 ] && [ "$meth" -le "$S32_NMETH" ] || { echo "taskmap: method $meth outside 1..$S32_NMETH" >&2; return 2; }
  S32_I=$((d * S32_STRIDE_DGM + k * S32_STRIDE_K + s * S32_STRIDE_N + (rep - 1) * S32_STRIDE_REP + meth))
  echo "$S32_I"
}

## The n ladder is written in s32_n_ladder and again inline in s32_decode and
## s32_index (no subshell); keep the copies identical.

## ---- output layout ---------------------------------------------------------
## The DGM is part of the path, so all DGMs share one output root; the engine
## is called with --outdir "$OUT/cpp/$dgm".
##
##   fits    : OUT/cpp/<dgm>/fits/K<K>_n<n>/rep<NN>/<model>_<link>_<weight>_<spatial>.bin
##   sentinel: same path with .done
##   summary : OUT/cpp/<dgm>/summary/K<K>_n<n>/rep<NN>/<method>.{metrics,params,calib,roc,runtime}.csv
s32_outdir_for()  { printf '%s/cpp/%s\n' "$1" "$2"; }            # OUT dgm
s32_stem()        { printf '%s_%s_%s_%s\n' "$1" "$2" "$3" "$4"; } # model link weight spatial
s32_fitdir_for()  { printf '%s/cpp/%s/fits/K%s_n%s/rep%02d\n' "$1" "$2" "$3" "$4" "$5"; }

## ---- chain stamp -----------------------------------------------------------
## The engine writes the .done sentinel as the last step of a successful fit,
## as `key value` lines: niter, burnin, thin, ntest, S, K, n, rep, method,
## method_index, dgm, data_seed, fit_seed, a_reject_exhausted.  The driver
## appends its own provenance and skips a fit only if the recorded
## (dgm, niter, burnin, thin, ntest) equal the current request; an empty or
## unparseable sentinel never matches.
##
## s32_stamp_key DGM NITER BURN THIN NTEST -> the equality key
s32_stamp_key() { printf 'dgm=%s;niter=%s;burnin=%s;thin=%s;ntest=%s\n' "$1" "$2" "$3" "$4" "$5"; }

## s32_stamp_read FILE -> the key recorded in FILE; status 1 if it has no record.
## Accepts the engine's `key value` form (and, defensively, `key=value`).
s32_stamp_read() {
  [ -f "$1" ] || return 1
  local out
  out=$(awk '
    { k=$1; v=$2
      if (index($1,"=")>0) { split($0,a,"="); k=a[1]; v=a[2] }
      if (k=="dgm") d=v; else if (k=="niter") n=v; else if (k=="burnin") b=v;
      else if (k=="thin") t=v; else if (k=="ntest") x=v }
    END { if (d!="" && n!="" && b!="" && t!="" && x!="")
            printf("dgm=%s;niter=%s;burnin=%s;thin=%s;ntest=%s\n", d,n,b,t,x) }' "$1")
  [ -n "$out" ] || return 1
  printf '%s\n' "$out"
}

## s32_stamp_annotate FILE INDEX -- append the driver's provenance (task index,
## time, host) to the engine's record without truncating it.
s32_stamp_annotate() {
  local f="$1" idx="$2"
  if [ ! -s "$f" ]; then
    ## Fallback if the engine left no record: write the key fields here.
    {
      echo "study32 fit sentinel v1 (written by the DRIVER: the engine left none)"
      echo "niter $S32_NITER"; echo "burnin $S32_BURN"; echo "thin $S32_THIN"
      echo "ntest $S32_NTEST"; echo "K $S32_T_K"; echo "n $S32_T_N"
      echo "rep $S32_T_REP"; echo "method_index $S32_T_METH"; echo "dgm $S32_T_DGM"
    } > "$f"
  fi
  {
    echo "driver run_task.sh"
    echo "task_index $idx"
    echo "engine_magic S32B"
    echo "finished_utc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host $(hostname 2>/dev/null || echo unknown)"
  } >> "$f"
}
