#!/usr/bin/env bash
set -euo pipefail
repo=$1
python_bin=$2
cd "$repo"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -m eeg_response.cli report
