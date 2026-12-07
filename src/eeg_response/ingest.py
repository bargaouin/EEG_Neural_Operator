"""Conservative native-source readers. Ambiguous identities/events are quarantined."""
from __future__ import annotations

import itertools
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, signal

from .common import Cohort, digest, write_json

CHANNELS = ["F3", "F4", "F7", "F8", "P3", "P4", "P7", "P8"]
HCI_CHANNELS = "AF3 AF4 F7 F3 FZ F4 F8 FT7 FT8 FC5 FC3 FC4 FC6 C5 C1 CZ C2 C6 CP3 CP1 CP2 CP4 P7 P3 PZ P4 P8 PO7 PO3 PO4 PO8 OZ".split()


def canonical(name):
    return re.sub(r"[^A-Z0-9]", "", str(name).upper()).replace("EEG", "")


def preprocess(x, fs, target_fs=128):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < fs * 3:
        raise ValueError("Expected >=3 seconds of [channel,time] EEG")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite recording; explicit repair is required")
    sos = signal.butter(4, [1., 40.], fs=fs, btype="bandpass", output="sos")
    x = signal.sosfiltfilt(sos, x, axis=-1)
    ratio = Fraction(target_fs / fs).limit_denominator(10000)
    return signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=-1).astype(np.float32)


def event_starts(marker, fs=250, override=None):
    if override is not None:
        points = np.asarray(override, dtype=int)
        if len(points) != 5 or np.any(np.diff(points) <= 0):
            raise ValueError("Override must specify five increasing original-sample phase starts")
        return points, "explicit_reviewed_override"
    marker = np.asarray(marker)
    if not np.isfinite(marker).all():
        raise ValueError("Nonfinite event channel")
    edges = np.flatnonzero((marker != 0) & np.r_[True, marker[1:] != marker[:-1]])
    # A sustained marker is one event. Very close pulses may be bounce, but are not silently merged.
    candidates = []
    for first in range(len(edges)):
        chain = [int(edges[first])]
        for _ in range(4):
            matches = edges[(edges > chain[-1]) & (np.abs((edges - chain[-1]) / fs - 360.) <= 5.)]
            if len(matches) != 1:
                break
            chain.append(int(matches[0]))
        if len(chain) == 5 and chain[-1] + 350 * fs <= len(marker):
            candidates.append(tuple(chain))
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous phase markers: {len(edges)} edges, {len(candidates)} valid five-phase chains; inspect source Notes and provide reviewed override")
    return np.asarray(candidates[0]), "unique_360_second_marker_chain"


def normalize_and_window(phases, fs, seconds=2., max_windows=24):
    """Scale each participant's phases by the same observed baseline RMS.

    Output is baseline-relative EEG, not absolute microvolt EEG. No pooled private statistic is fitted.
    """
    baseline = phases[0]
    scale = np.sqrt(np.mean(baseline.astype(np.float64)**2))
    if not np.isfinite(scale) or scale <= np.finfo(np.float32).eps:
        raise ValueError("Unusable baseline RMS")
    length = round(seconds * fs)
    n = min(p.shape[-1] // length for p in phases)
    positions = np.unique(np.linspace(0, n - 1, min(max_windows, n), dtype=int)) if n else []
    accepted, rejected = [], []
    for pos in positions:
        x = np.stack([p[:, pos * length:(pos+1)*length] for p in phases]) / scale
        reason = None
        if not np.isfinite(x).all():
            reason = "nonfinite"
        elif np.any(np.std(x, axis=-1) < 1e-5):
            reason = "flat_channel"
        elif np.max(np.ptp(x, axis=-1)) > 30:
            reason = "extreme_baseline_relative_amplitude"
        if reason:
            rejected.append({"window": int(pos), "reason": reason})
        else:
            accepted.append(np.clip(x, -8, 8).astype(np.float32))
    return accepted, rejected


def read_eeglab(path):
    """Read embedded MATLAB EEGLAB EEG structs, including actual SAM40 .mat files."""
    data = io.loadmat(path, simplify_cells=True)
    if "EEG" not in data:
        # Publisher SAM40 v1 contains Data[32,3200], not an EEG struct despite the paper's EEGLAB description.
        loc_file = path.parent.parent / "Coordinates.locs"
        if "Data" not in data or not loc_file.is_file() or np.asarray(data["Data"]).shape != (32, 3200):
            raise ValueError(f"Unsupported native MATLAB schema; top-level keys: {list(data)}")
        channels = [canonical(line.split()[-1]) for line in loc_file.read_text().splitlines() if line.strip()]
        if len(channels) != 32 or not set(CHANNELS).issubset(channels):
            raise ValueError("Publisher Coordinates.locs disagrees with the matrix")
        return np.asarray(data["Data"])[[channels.index(c) for c in CHANNELS]], 128.
    eeg = data["EEG"]
    x = np.asarray(eeg["data"])
    fs = float(eeg["srate"])
    locs = np.atleast_1d(eeg["chanlocs"])
    channels = [canonical(loc["labels"]) for loc in locs]
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 2 or x.shape[0] != len(channels):
        raise ValueError(f"Unexpected EEG data shape {x.shape}")
    missing = sorted(set(CHANNELS) - set(channels))
    if missing:
        raise ValueError(f"Required common channels absent: {missing}")
    return x[[channels.index(c) for c in CHANNELS]], fs


def sam_identity(path):
    name = path.stem.lower()
    # Only explicit participant/trial labels or the publisher's task_subject_trial names are accepted.
    task_match = re.search(r"(relax|arithmetic|stroop|mirror[_ -]?image)", name)
    if not task_match:
        raise ValueError("No native task label")
    task = task_match.group(1).replace("_", "").replace("-", "").replace(" ", "")
    numbers = re.findall(r"\d+", name)
    if len(numbers) != 2:
        raise ValueError(f"Cannot unambiguously recover participant and trial from {path.name}")
    participant, trial = map(int, numbers)
    if not (1 <= participant <= 40 and 1 <= trial <= 3):
        raise ValueError(f"Out-of-range SAM40 participant/trial in {path.name}")
    return f"sam40:{participant:02d}", trial, task


def prepare_sam40(root, out, max_windows=12):
    root = Path(root)
    files = [p for p in root.rglob("*.mat") if any(c.lower() == "raw_data" for c in p.parts)]
    if not files:
        raise ValueError("No publisher raw_data/*.mat files; extract the official Data.rar first")
    groups, audit, seen = {}, [], {}
    for path in sorted(files):
        try:
            participant, trial, task = sam_identity(path)
            h = digest(path)
            if h in seen and seen[h] != participant:
                raise ValueError(f"Cross-participant duplicate file hash with {seen[h]}")
            seen[h] = participant
            key = (participant, trial, task)
            if key in groups:
                raise ValueError("Duplicate native participant/trial/task key")
            x, fs = read_eeglab(path)
            groups[key] = preprocess(x, fs)
            audit.append({"file": str(path), "participant": participant, "trial": trial, "task": task,
                          "sha256": h, "native_sampling_hz": fs, "status": "readable"})
        except Exception as error:
            audit.append({"file": str(path), "status": "quarantined", "reason": str(error)})
    x, ids, cond = [], [], []
    tasks = ["arithmetic", "stroop", "mirrorimage"]
    for participant, trial in sorted({(p, t) for p, t, _ in groups}):
        baseline = groups.get((participant, trial, "relax"))
        if baseline is None:
            audit.append({"participant": participant, "trial": trial, "status": "missing_matched_relax"})
            continue
        for label, task in enumerate(tasks):
            challenge = groups.get((participant, trial, task))
            if challenge is None:
                continue
            accepted, rejected = normalize_and_window([baseline, challenge], 128, max_windows=max_windows)
            x.extend(accepted); ids.extend([participant]*len(accepted)); cond.extend([label]*len(accepted))
            audit.append({"participant": participant, "trial": trial, "task": task,
                          "accepted_trajectories": len(accepted), "rejected_windows": rejected})
    meta = {"dataset": "sam40", "origin": "real", "phases": ["relax", "task"], "conditions": tasks,
            "channels": CHANNELS, "sampling_hz": 128, "normalization": "same_baseline_RMS_all_phases",
            "units": "baseline-relative amplitude", "construct": "task-associated response, not PTSD or pure stress",
            "source_version": 1, "quality_rule": "finite, no flat channels, relative peak-to-peak <=30; clip +/-8"}
    write_json(Path(out).with_suffix(".audit.json"), audit)
    if not x:
        raise ValueError("SAM40 audit admitted no trajectories; inspect .audit.json")
    cohort = Cohort(np.stack(x), np.asarray(ids), np.asarray(cond), meta)
    cohort.save(out)
    return cohort


def prepare_hci(root, out, max_windows=24, overrides=None):
    root = Path(root)
    overrides = overrides or {}
    files = [p for p in root.rglob("*.csv") if re.fullmatch(r"p\d+", p.stem) and "EEGfNIRSeye" in str(p)]
    if not files:
        raise ValueError("No native PhysioNet pNN.csv EEG files")
    audit, trajectories, ids, cond = [], [], [], []
    for path in sorted(files):
        participant = f"hci:{path.stem}"
        try:
            selected, marker, timestamps = read_hci_streams(path)
            starts, rule = event_starts(marker, override=overrides.get(path.stem))
            x = preprocess(selected, 250)
            starts = np.rint(starts * 128 / 250).astype(int)
            # Shared RESMAN working baseline; recovery is RESMAN, NOT rest. Use 30--90s within each phase.
            for cycle, stress, recovery in [(0, 1, 2), (1, 3, 4)]:
                windows = [x[:, starts[i]+30*128:starts[i]+90*128] for i in [0, stress, recovery]]
                accepted, rejected = normalize_and_window(windows, 128, max_windows=max_windows)
                trajectories.extend(accepted); ids.extend([participant]*len(accepted)); cond.extend([cycle]*len(accepted))
                audit.append({"participant": participant, "cycle": cycle+1, "status": "admitted",
                              "marker_rule": rule, "original_file_sha256": digest(path), "phase_starts_resampled": starts.tolist(),
                              "accepted_trajectories": len(accepted), "rejected_windows": rejected})
            del selected, marker, timestamps, x
        except Exception as error:
            audit.append({"participant": participant, "file": str(path), "status": "quarantined", "reason": str(error)})
    meta = {"dataset": "hci", "origin": "real", "phases": ["working_baseline", "challenge", "recovery"],
            "conditions": ["cycle1", "cycle2"], "channels": CHANNELS, "sampling_hz": 128,
            "normalization": "same_working_baseline_RMS_all_phases", "units": "baseline-relative amplitude",
            "construct": "workload-associated response/recovery; descriptive, not causal PTSD inference",
            "source_version": "1.0.0", "window_seconds_after_transition": [30, 90],
            "quality_rule": "finite, no flat channels, relative peak-to-peak <=30; clip +/-8"}
    write_json(Path(out).with_suffix(".audit.json"), audit)
    if not trajectories:
        raise ValueError("HCI audit admitted no trajectories; inspect .audit.json and source Notes")
    cohort = Cohort(np.stack(trajectories), np.asarray(ids), np.asarray(cond), meta)
    cohort.save(out)
    return cohort


def read_hci_streams(path):
    """Read either native orientation without creating 500,000 pandas columns.

    Actual publisher CSVs have 74 long rows. Only EEG, events, and timestamps need numeric parsing.
    Every row length and the total stream count are still verified.
    """
    eeg_rows = [33+HCI_CHANNELS.index(c) for c in CHANNELS]
    wanted = set(eeg_rows+[0, 73])
    with Path(path).open() as stream:
        first = stream.readline()
        width = first.count(",")+1
        stream.seek(0)
        if width > 74:
            values = {}
            count = 0
            for index, line in enumerate(stream):
                count += 1
                if line.count(",")+1 != width:
                    raise ValueError(f"Ragged native CSV at stream {index+1}")
                if index in wanted:
                    values[index] = np.fromstring(line, sep=",", dtype=np.float32)
                    if len(values[index]) != width:
                        raise ValueError(f"Nonnumeric native CSV at stream {index+1}")
            if count != 74:
                raise ValueError(f"Expected 74 streams, found {count}")
            x = np.stack([values[i] for i in eeg_rows])
            marker, timestamps = values[73], values[0]
        elif width == 74:
            values = pd.read_csv(stream, header=None, usecols=sorted(wanted), dtype=np.float32)
            x = np.stack([values[i].to_numpy() for i in eeg_rows])
            marker, timestamps = values[73].to_numpy(), values[0].to_numpy()
        else:
            raise ValueError(f"Neither native 74-stream orientation recognized: first row has {width} entries")
    differences = np.diff(timestamps)
    if not np.isfinite(timestamps).all() or np.any(differences <= 0):
        raise ValueError("Nonmonotonic or missing EEG timestamps")
    if abs(float(np.median(differences))-.004) > .0003:
        raise ValueError("Observed timestamp spacing disagrees with published 250 Hz")
    return x, marker, timestamps


def vet(cohort, path, min_participants=20):
    ids, counts = np.unique(cohort.participant, return_counts=True)
    if len(ids) < min_participants:
        status = "pilot_only"
    else:
        status = "eligible_for_participant_disjoint_benchmark"
    # Exact cross-person duplicates signal a source or identity error, not harmless repeated windows.
    hashes = {}
    for x, person in zip(cohort.x, cohort.participant):
        h = __import__("hashlib").sha256(x.tobytes()).hexdigest()
        if h in hashes and hashes[h] != person:
            raise ValueError("Exact cross-participant waveform duplicate")
        hashes[h] = person
    report = {"status": status, "origin": cohort.meta["origin"], "dataset": cohort.meta["dataset"],
              "participants": len(ids), "trajectories": len(cohort.x), "shape": list(cohort.x.shape),
              "trajectories_per_participant": dict(zip(ids.tolist(), counts.tolist())),
              "conditions": {str(c): int(np.sum(cohort.condition == c)) for c in np.unique(cohort.condition)},
              "fraction_of_samples_at_clip_limit": float(np.mean(np.abs(cohort.x) >= 8)),
              "baseline_relative": True, "clinical_diagnosis_supported": False}
    write_json(path, report)
    return report


def fixture(out, n=10, seed=7):
    """Known synthetic test signals; always identified as a fixture, never experimental evidence."""
    rng = np.random.default_rng(seed)
    t = np.arange(256) / 128
    xs, ids, conditions = [], [], []
    for person in range(n):
        trait = rng.uniform(.7, 1.3)
        for j in range(4):
            phase = rng.uniform(0, 2*np.pi)
            base = np.stack([trait*np.sin(2*np.pi*(8+c*.3)*t+phase) for c in range(8)])
            challenge = base*.6 + .15*np.sin(2*np.pi*6*t)
            recovery = base*.9
            xs.append(np.stack([base, challenge, recovery]) + rng.normal(0, .15, (3, 8, 256)))
            ids.append(f"fixture:{person:02d}"); conditions.append(j % 2)
    c = Cohort(np.asarray(xs, dtype=np.float32), np.asarray(ids), np.asarray(conditions),
               {"dataset": "fixture", "origin": "synthetic_fixture", "phases": ["baseline", "challenge", "recovery"],
                "conditions": ["cycle1", "cycle2"], "channels": CHANNELS, "sampling_hz": 128})
    c.save(out)
    return c
