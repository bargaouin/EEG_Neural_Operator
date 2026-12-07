#!/usr/bin/env bash
# Prepare and publish an Athena project snapshot. Run from eeg-response-bench/.
set -euo pipefail

asset_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source_dir="$PWD"
snapshot_dir="$(dirname -- "$source_dir")/eeg-response-bench-public"
repo_name="eeg-response-bench"
resume=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo) repo_name="$2"; shift 2 ;;
        --output) snapshot_dir="$2"; shift 2 ;;
        --resume) resume=true; shift ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
if [[ ! "$repo_name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Use a repository name, without an owner or URL.\n' >&2; exit 2
fi
command -v git >/dev/null || { printf 'Git is required on Athena.\n' >&2; exit 1; }
command -v python3 >/dev/null || { printf 'Python 3 is required.\n' >&2; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
tool_modules="$HOME/.local/share/eeg-github-publisher/python"
export PYTHONPATH="$tool_modules${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$resume" == false ]]; then
    if ! python3 -c 'import fitz' >/dev/null 2>&1; then
        python3 -m pip install --target "$tool_modules" --disable-pip-version-check 'PyMuPDF>=1.24,<2'
    fi
    python3 "$asset_dir/prepare_snapshot.py" --source "$source_dir" --output "$snapshot_dir" --assets "$asset_dir"
fi
snapshot_dir="$(cd -- "$snapshot_dir" && pwd -P)"
state_file="$snapshot_dir/evidence/publication/SNAPSHOT.json"
[[ -f "$state_file" ]] || { printf 'Prepared snapshot marker is missing.\n' >&2; exit 1; }
python3 "$asset_dir/install_tools.py" gh
if ! gh auth status --hostname github.com >/dev/null 2>&1; then
    printf '\nAuthenticate using the device code and URL shown in YOUR Athena terminal.\n'
    GH_BROWSER=echo gh auth login --hostname github.com --git-protocol https --web
fi
gh auth setup-git --hostname github.com
owner="$(gh api user --jq .login)"
account_id="$(gh api user --jq .id)"
slug="$owner/$repo_name"

large_count="$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["lfs_files"]))' "$state_file")"
if (( large_count > 0 )); then
    python3 "$asset_dir/install_tools.py" git-lfs
fi
cd -- "$snapshot_dir"
if [[ ! -d .git ]]; then
    git init
    git symbolic-ref HEAD refs/heads/main
    git config user.name 'Nourchene Bargaoui'
    git config user.email "$account_id+$owner@users.noreply.github.com"
    git config core.autocrlf false
fi
if (( large_count > 0 )); then
    git lfs install --local
    while IFS= read -r -d '' large_file; do
        git lfs track --filename -- "$large_file"
    done < <(python3 -c 'import json,sys; [sys.stdout.buffer.write(x["path"].encode()+b"\0") for x in json.load(open(sys.argv[1]))["lfs_files"]]' "$state_file")
fi
# Refresh the inventory after Git LFS creates or updates .gitattributes.
python3 - "$snapshot_dir" <<'PY'
import csv,hashlib
from pathlib import Path
import sys
root=Path(sys.argv[1])
inventory=root/'evidence/publication/FILE_INVENTORY.csv'
with inventory.open('w',newline='') as out:
    writer=csv.writer(out);writer.writerow(['path','bytes','sha256'])
    for path in sorted(root.rglob('*')):
        relative=path.relative_to(root)
        if not path.is_file() or '.git' in relative.parts or path==inventory:continue
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
        writer.writerow([str(relative),path.stat().st_size,digest.hexdigest()])
PY
# The snapshot has already omitted environments and credentials. Force-add keeps
# data and scheduler logs even when an inherited nested .gitignore ignores them.
git add --force --all
if ! git diff --cached --quiet; then
    git commit -m 'Archive EEG course study, reports, datasets, models and run evidence'
fi
if git remote get-url origin >/dev/null 2>&1; then
    expected="https://github.com/$slug.git"
    actual="$(git remote get-url origin)"
    [[ "$actual" == "$expected" ]] || { printf 'Snapshot origin differs from the requested repository: %s\n' "$actual" >&2; exit 1; }
else
    if gh repo view "$slug" --json nameWithOwner >/dev/null 2>&1; then
        printf 'Repository %s already exists. Choose another name using --repo, or use a snapshot already connected to it.\n' "$slug" >&2
        exit 1
    fi
    gh repo create "$slug" --public --description 'EEG reconstruction course study: reports, data, code, models and complete Athena run evidence' --source . --remote origin
fi
git push --set-upstream origin main
if (( large_count > 0 )); then git lfs push --all origin main; fi
local_head="$(git rev-parse HEAD)"
remote_head="$(git ls-remote origin refs/heads/main | cut -f1)"
[[ "$local_head" == "$remote_head" ]] || { printf 'Remote commit verification failed.\n' >&2; exit 1; }
visibility="$(gh repo view "$slug" --json visibility --jq .visibility)"
[[ "$visibility" == PUBLIC ]] || { printf 'Repository visibility is %s, not PUBLIC.\n' "$visibility" >&2; exit 1; }
url="$(gh repo view "$slug" --json url --jq .url)"
printf '\nPublished and verified: %s\n' "$url"
printf 'Share this link with Jad and your professor.\n'
printf 'Clone command: git clone %s.git\n' "$url"
if (( large_count > 0 )); then printf 'After cloning, run: git lfs pull\n'; fi
