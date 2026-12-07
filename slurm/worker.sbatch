#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=B:USR1@180
#SBATCH --requeue
set -euo pipefail
repo=$1
python_bin=$2
matrix=$3
cd "$repo"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
"$python_bin" -m eeg_response.cli doctor
exec "$python_bin" -m eeg_response.cli run --matrix "$matrix"
