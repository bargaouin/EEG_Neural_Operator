from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import urllib.request

import numpy as np
from scipy import io, signal

CHANNELS = ["F3", "F4", "F7", "F8", "P3", "P4", "P7", "P8"]
SOURCE = "https://api.figshare.com/v2/articles/14562090/versions/1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def publisher_download(folder):
    """Official publisher bytes and checksum, no alternate data mirror."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    metadata = json.load(urllib.request.urlopen(SOURCE, timeout=60))
    write_json(folder / "publisher.json", metadata)
    record = next(v for v in metadata["files"] if v["name"] == "Data.rar")
    archive = folder / "Data.rar"
    if not archive.exists() or archive.stat().st_size != record["size"]:
        print("Downloading official SAM40 Data.rar (760 MB)", flush=True)
        temporary = archive.with_suffix(".part")
        with urllib.request.urlopen(record["download_url"], timeout=90) as response, temporary.open("wb") as stream:
            while True:
                chunk = response.read(2 ** 20)
                if not chunk:
                    break
                stream.write(chunk)
        temporary.replace(archive)
    h = hashlib.md5()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b""):
            h.update(chunk)
    if archive.stat().st_size != record["size"] or h.hexdigest() != record["computed_md5"]:
        raise ValueError("Publisher archive size/checksum mismatch")
    write_json(folder / "download_receipt.json", {"source": SOURCE, "url": record["download_url"],
               "bytes": archive.stat().st_size, "md5": h.hexdigest(), "sha256": sha256(archive),
               "license": metadata["license"]})
    return archive


def extract_raw(archive, folder):
    import libarchive
    folder = Path(folder)
    with libarchive.file_reader(str(archive)) as entries:
        for entry in entries:
            relative = Path(entry.pathname)
            if relative.is_absolute() or ".." in relative.parts or entry.issym or entry.islnk:
                raise ValueError("Unsafe publisher archive path")
            if not entry.isfile:
                continue
            if "raw_data" not in [v.lower() for v in relative.parts] and relative.name != "Coordinates.locs":
                continue
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream:
                for block in entry.get_blocks():
                    stream.write(block)
    return folder


def preprocess_native(folder, out):
    """Same native-schema and baseline-relative specification as the prior repo."""
    folder = Path(folder)
    groups, file_audit, hashes = {}, [], {}
    for path in sorted(folder.rglob("*.mat")):
        if "raw_data" not in [v.lower() for v in path.parts]:
            continue
        numbers = re.findall(r"\d+", path.stem)
        task_match = re.search(r"relax|arithmetic|stroop|mirror[_ -]?image", path.stem.lower())
        if len(numbers) != 2 or task_match is None:
            raise ValueError(f"Unrecognized native filename: {path.name}")
        person, trial = map(int, numbers)
        task = re.sub(r"[_ -]", "", task_match.group())
        if not 1 <= person <= 40 or not 1 <= trial <= 3:
            raise ValueError("Participant/trial out of range")
        key = (f"sam40:{person:02d}", trial, task)
        if key in groups:
            raise ValueError("Duplicate native participant/trial/task")
        digest = sha256(path)
        if digest in hashes and hashes[digest] != person:
            raise ValueError("Cross-participant duplicate native file")
        hashes[digest] = person
        native = io.loadmat(path, simplify_cells=True)
        loc = path.parent.parent / "Coordinates.locs"
        if "Data" not in native or np.asarray(native["Data"]).shape != (32, 3200) or not loc.exists():
            raise ValueError("Publisher MATLAB schema changed")
        channel_names = [line.split()[-1].upper() for line in loc.read_text().splitlines() if line.strip()]
        x = np.asarray(native["Data"], dtype=np.float64)[[channel_names.index(v) for v in CHANNELS]]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite native EEG")
        sos = signal.butter(4, [1., 40.], fs=128, btype="bandpass", output="sos")
        groups[key] = signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)
        file_audit.append({"file": path.relative_to(folder).as_posix(), "participant": key[0], "trial": trial,
                           "task": task, "sha256": digest})
    x, ids, labels = [], [], []
    for person, trial in sorted({(p, t) for p, t, _ in groups}):
        baseline = groups.get((person, trial, "relax"))
        if baseline is None:
            continue
        scale = float(np.sqrt(np.mean(baseline.astype(np.float64) ** 2)))
        if scale <= 1e-7:
            raise ValueError("Unusable baseline RMS")
        for label, task in enumerate(["arithmetic", "stroop", "mirrorimage"]):
            target = groups.get((person, trial, task))
            if target is None:
                continue
            for window in range(12):
                sample = np.stack([baseline[:, window*256:(window+1)*256], target[:, window*256:(window+1)*256]]) / scale
                if not np.isfinite(sample).all() or np.any(np.std(sample, axis=-1) < 1e-5) or np.max(np.ptp(sample, axis=-1)) > 30:
                    continue
                x.append(np.clip(sample, -8, 8)); ids.append(person); labels.append(label)
    metadata = {"origin": "real", "dataset": "sam40", "channels": CHANNELS, "sampling_hz": 128,
                "units": "baseline-relative amplitude", "phases": ["relax", "task"], "source": SOURCE,
                "reference_is_artifact_free": False, "clinical_claim": None}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=np.asarray(x, dtype=np.float32), participant=np.asarray(ids),
                        condition=np.asarray(labels), metadata=json.dumps(metadata))
    write_json(out.with_suffix(".native_audit.json"), file_audit)
    return out


def prepare_subset(source, out, participants=24, windows=36, seed=1729):
    """Deduplicate reused relaxation windows before subsampling or splitting."""
    with np.load(source, allow_pickle=False) as data:
        x, ids = data["x"], data["participant"].astype(str)
        metadata = json.loads(str(data["metadata"]))
    if metadata.get("origin") != "real" or metadata.get("dataset") != "sam40":
        raise ValueError("Only explicitly real SAM40 input is admitted")
    if x.ndim != 4 or x.shape[1:] != (2, 8, 256) or not np.isfinite(x).all():
        raise ValueError("Expected finite [trajectory,2,8,256] SAM40 input")
    if participants < 16 or participants > len(np.unique(ids)) or windows % 2:
        raise ValueError("Need 16..40 participants and an even window count")
    selected = sorted(np.unique(ids))[:participants]
    rng = np.random.default_rng(seed)
    samples, people, phases, hashes = [], [], [], []
    seen_across_people = {}
    for person in selected:
        per_phase = []
        for phase in [0, 1]:
            unique = {}
            for window in x[ids == person, phase]:
                digest = hashlib.sha256(np.ascontiguousarray(window).tobytes()).hexdigest()
                if digest in seen_across_people and seen_across_people[digest] != person:
                    raise ValueError("Cross-participant duplicate window")
                seen_across_people[digest] = person
                unique.setdefault(digest, window)
            candidates = sorted(unique)
            if len(candidates) < windows // 2:
                raise ValueError(f"Not enough unique phase-{phase} windows for {person}")
            for index in rng.choice(len(candidates), windows // 2, replace=False):
                key = candidates[index]
                samples.append(unique[key]); people.append(person); phases.append(phase); hashes.append(key)
            per_phase.append(len(candidates))
    permutation = np.random.default_rng(seed).permutation(selected)
    # Eight test people, four validation people; remainder train. Fixed before fitting.
    splits = {"test": sorted(permutation[:8].tolist()), "validation": sorted(permutation[8:12].tolist()),
              "train": sorted(permutation[12:].tolist())}
    if set(splits["train"]) & set(splits["test"]) or set(splits["validation"]) & set(splits["test"]):
        raise AssertionError("Participant overlap")
    meta = {"origin": "real", "dataset": "sam40", "task": "added-corruption removal", "sampling_hz": 128,
            "channels": CHANNELS, "units": "baseline-relative amplitude", "reference_is_artifact_free": False,
            "source_sha256": sha256(source), "source": SOURCE, "source_metadata": metadata,
            "participants": participants, "unique_windows_per_participant": windows, "subset_seed": seed,
            "splits": splits, "reused_relaxation_windows_deduplicated": True, "clinical_claim": None}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, reference=np.asarray(samples, dtype=np.float32), participant=np.asarray(people),
                        phase=np.asarray(phases), window_sha256=np.asarray(hashes), metadata=json.dumps(meta))
    write_json(out.with_suffix(".manifest.json"), {**meta, "shape": list(np.asarray(samples).shape),
               "subset_sha256": sha256(out), "split_windows": {k: sum(p in v for p in people) for k, v in splits.items()}})
    return out


def load_subset(path):
    with np.load(path, allow_pickle=False) as data:
        x = data["reference"].astype(np.float32)
        ids, phase = data["participant"].astype(str), data["phase"]
        meta = json.loads(str(data["metadata"]))
    if meta.get("origin") != "real" or not np.isfinite(x).all():
        raise ValueError("Invalid real-data subset")
    splits = {key: np.flatnonzero(np.isin(ids, value)) for key, value in meta["splits"].items()}
    return x, ids, phase, meta, splits
