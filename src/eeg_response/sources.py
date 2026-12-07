"""Public-source discovery, checksummed download, and safe extraction."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

from .common import digest, write_json

PHYSIO_BASE = "https://physionet.org/files/neuro-stress-resilience-hci/1.0.0/"
FIGSHARE = {"sam40": 14562090, "stroop": 24032265}
USER_AGENT = "ISG-EEG-Response-Benchmark/0.1"


def read_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def download(url, target, expected=None, algorithm="sha256", size=None):
    """Resume only when HTTP confirms the requested offset; never append a 200 response."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (expected is None or digest(target, algorithm) == expected):
        return {"path": str(target), "sha256": digest(target), "bytes": target.stat().st_size, "cached": True}
    part = target.with_name(target.name + ".part")
    if part.exists() and expected and (size is None or part.stat().st_size == size) and digest(part, algorithm) == expected:
        part.replace(target)
        return {"path": str(target), "url": url, "bytes": target.stat().st_size,
                "sha256": digest(target), "publisher_checksum": expected, "checksum_algorithm": algorithm}
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                append = offset > 0 and response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Server returned the wrong resume offset")
                with part.open("ab" if append else "wb") as f:
                    shutil.copyfileobj(response, f, length=2**20)
            if size is not None and part.stat().st_size != size:
                raise ValueError(f"Size mismatch for {target.name}")
            if expected and digest(part, algorithm) != expected:
                part.unlink()
                raise ValueError(f"{algorithm} mismatch for {target.name}")
            part.replace(target)
            return {"path": str(target), "url": url, "bytes": target.stat().st_size,
                    "sha256": digest(target), "publisher_checksum": expected, "checksum_algorithm": algorithm}
        except (OSError, urllib.error.URLError, ValueError):
            if attempt == 3:
                raise
            time.sleep(min(2**attempt, 4))


def discover(dataset, root):
    root = Path(root) / dataset
    root.mkdir(parents=True, exist_ok=True)
    if dataset == "hci":
        content = read_url(PHYSIO_BASE + "SHA256SUMS.txt")
        (root / "publisher_SHA256SUMS.txt").write_bytes(content)
        entries = []
        for line in content.decode().splitlines():
            checksum, name = line.split(maxsplit=1)
            name = name.lstrip("*")
            safe_relative(name)
            entries.append({"name": name, "url": PHYSIO_BASE + urllib.parse.quote(name, safe="/"), "checksum": checksum, "algorithm": "sha256"})
        record = {"dataset": dataset, "version": "1.0.0", "license": "ODbL-1.0", "source": PHYSIO_BASE,
                  "role": "acute workload-associated response/recovery; not PTSD", "files": entries}
    elif dataset in FIGSHARE:
        url = f"https://api.figshare.com/v2/articles/{FIGSHARE[dataset]}/versions/1"
        raw = read_url(url)
        (root / "publisher_metadata.json").write_bytes(raw)
        metadata = json.loads(raw)
        record = {"dataset": dataset, "version": 1, "license": metadata["license"], "source": url,
                  "role": "acute task/relaxation" if dataset == "sam40" else "cognitive conflict; auxiliary only",
                  "files": [{"name": f["name"], "url": f["download_url"], "size": f["size"],
                             "checksum": f["computed_md5"], "algorithm": "md5"} for f in metadata["files"]]}
    elif dataset == "rwanda":
        # Mendeley public API availability changes. Do not silently substitute third-party mirrors.
        url = "https://data.mendeley.com/public-api/datasets/gsxphk87mc/versions/1/files"
        raw = read_url(url)  # explicit access errors propagate into the orchestration audit
        (root / "publisher_metadata.json").write_bytes(raw)
        metadata = json.loads(raw)
        files = metadata.get("data", metadata) if isinstance(metadata, dict) else metadata
        entries = []
        for f in files:
            download_url = (f.get("content_details") or {}).get("download_url") or f.get("download_url")
            if download_url and f.get("filename"):
                entries.append({"name": f["filename"], "url": download_url, "checksum": None, "algorithm": "sha256"})
        if not entries:
            raise ValueError("Mendeley schema not recognized; supply an official local download and vetted clinical manifest")
        record = {"dataset": dataset, "version": 1, "license": "CC-BY-4.0", "source": url,
                  "role": "exploratory intervention/symptom anchor; not healthy-control diagnosis", "files": entries}
    else:
        raise ValueError(f"Unknown dataset {dataset}")
    write_json(root / "source_manifest.json", record)
    return record


def safe_relative(name):
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts or ":" in path.parts[0]:
        raise ValueError(f"Unsafe archive/source path: {name}")
    return path


def extract(archive, destination):
    """libarchive supports the actual SAM40 RAR. Reject links and path traversal."""
    import libarchive
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with libarchive.file_reader(str(archive)) as entries:
        for entry in entries:
            relative = safe_relative(entry.pathname)
            target = destination.joinpath(*relative.parts)
            if entry.issym or entry.islnk:
                raise ValueError("Archive links are not accepted")
            if entry.isdir:
                target.mkdir(parents=True, exist_ok=True)
            elif entry.isfile:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as f:
                    for block in entry.get_blocks():
                        f.write(block)
                count += 1
            else:
                raise ValueError(f"Unsupported archive entry {entry.pathname}")
    return count


def fetch(dataset, root, participants=None, metadata_only=False, unpack=False):
    record = discover(dataset, root)
    folder = Path(root) / dataset
    selected = record["files"]
    if dataset == "hci":
        wanted = set(participants or [])
        def keep(f):
            name = f["name"]
            match = re.search(r"/(p\d+)/", name)
            if match and wanted and match.group(1) not in wanted:
                return False
            return (name.startswith("EEGfNIRSeye") and name.lower().endswith((".csv", ".txt"))
                    and not name.endswith("eye.csv")) or name in {"README.txt", "LICENSE.txt", "demographicCDrisk.csv", "EEG_32_Channel_mapping.xyz"}
        selected = [f for f in selected if keep(f)]
    if metadata_only:
        return record
    receipts = []
    for f in selected:
        print(f"Downloading {dataset}/{f['name']}", flush=True)
        safe_relative(f["name"])
        target = folder / "raw" / f["name"]
        receipt = download(f["url"], target, f.get("checksum"), f["algorithm"], f.get("size"))
        if unpack and target.suffix.lower() in {".rar", ".zip", ".tar", ".gz"}:
            receipt["extracted_files"] = extract(target, folder / "extracted")
        receipts.append(receipt)
    write_json(folder / "download_receipts.json", receipts)
    return receipts
