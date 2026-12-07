#!/usr/bin/env bash
# Run this inside the VS Code integrated terminal already connected to Athena.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
if ! command -v sbatch >/dev/null; then
  echo "This terminal has no Slurm. Open the terminal in the Athena VS Code session." >&2
  exit 2
fi
python_command=${EEG_SETUP_PYTHON:-python3}
"$python_command" -c 'import sys; assert sys.version_info >= (3,9), "Load Python >=3.9 before setup"'
env_dir=${EEG_ENV_DIR:-$repo/.venv-athena-cu126}
if [[ ! -x "$env_dir/bin/python" ]]; then
  "$python_command" -m venv "$env_dir"
  "$env_dir/bin/python" -m pip install --upgrade pip
  "$env_dir/bin/python" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
fi
"$env_dir/bin/python" -m pip install -e '.[test]'
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
"$env_dir/bin/python" -m eeg_response.cli doctor --cluster
exec "$env_dir/bin/python" -m eeg_response.cli submit "$@"
