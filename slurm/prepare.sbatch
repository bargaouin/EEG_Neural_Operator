#!/usr/bin/env bash
set -euo pipefail
repo=$1
python_bin=$2
dataset=$3
cd "$repo"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
"$python_bin" -m pytest -q
if [[ ${EEG_SKIP_DOWNLOAD:-0} != 1 ]]; then
  "$python_bin" -m eeg_response.cli fetch "$dataset" --extract
fi
"$python_bin" -m eeg_response.cli prepare "$dataset"
"$python_bin" -m eeg_response.cli vet "data/processed/$dataset.npz" --require 20
