#!/bin/bash
## ===========================================================================
## study32_cpp.slurm -- Slurm job array; array element i runs grid task i.
## The Slurm counterpart of study32_cpp.lsf: same task map, same run_task.sh.
##
## Normally submitted by submit_all.sh, which sets the --array ranges and
## throttle.  Standalone use:
##   export S32_HOME=/path/to/simulation
##   export S32_OUT=/scratch/$USER/study32      # shared filesystem, ~3 TB
##   cd $S32_HOME/hpc && mkdir -p logs
##   (cd ../cpp && make)                         # build the engine once
##   sbatch --array=1-51840%300 --export=ALL study32_cpp.slurm
##
## Each element runs hpc/run_task.sh $SLURM_ARRAY_TASK_ID.  Many sites cap
## MaxArraySize well below 51840; submit_all.sh then splits the range into
## chunks (S32_MAX_ARRAY).
## ===========================================================================
#SBATCH --job-name=study32C
#SBATCH --array=1-51840%300
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8000M                           # K=10 fits need ~8 GB headroom
#SBATCH --time=24:00:00                       # worst measured fit 2.3 h
#SBATCH --output=logs/C.%A.%a.out
#SBATCH --error=logs/C.%A.%a.err

module load gcc/12 2>/dev/null || true

## Locate hpc/.  submit_all.sh exports S32_HOME; otherwise fall back to the
## script's own directory (set S32_HOME if Slurm runs a spooled copy).
HERE=${S32_HOME:-}/hpc
[ -d "$HERE" ] || HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/taskmap.sh" ] || { echo "FATAL: set S32_HOME to the study32 folder" >&2; exit 1; }
mkdir -p "$HERE/logs"

export S32_OUT=${S32_OUT:?set S32_OUT to a SHARED scratch dir}
export S32_BIN=${S32_BIN:-$HERE/../cpp/study32}

## Chain settings: full-run defaults, overridable (e.g. for smoke tests).
## They are recorded in every .done sentinel; see hpc/run_task.sh.
export S32_NITER=${S32_NITER:-30000}
export S32_BURN=${S32_BURN:-15000}
export S32_THIN=${S32_THIN:-50}
export S32_NTEST=${S32_NTEST:-4000}
export S32_ON_MISMATCH=${S32_ON_MISMATCH:-rerun}

exec bash "$HERE/run_task.sh" "$SLURM_ARRAY_TASK_ID"
