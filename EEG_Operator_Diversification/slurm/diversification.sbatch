#!/usr/bin/env bash
set -euo pipefail
cd "${1:?repository path required}"
python_bin="${2:?python path required}"
result_path="${3:?output path required}"
device="${4:?device required}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
"$python_bin" -m unittest discover -s tests -v
"$python_bin" -u -m extension.run --out "$result_path" --device "$device"
"$python_bin" -u -m extension.report --results "$result_path"
"$python_bin" package_results.py --results "$result_path"
echo "Completed: $result_path"
