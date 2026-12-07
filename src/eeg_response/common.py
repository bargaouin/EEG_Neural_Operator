from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False, default=str)
        name = f.name
    os.replace(name, path)


def environment():
    import importlib.metadata
    packages = {}
    for name in ["torch", "numpy", "scipy", "scikit-learn", "opacus", "mne"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
            "git_commit": commit, "slurm_job_id": os.getenv("SLURM_JOB_ID")}


@dataclass
class Cohort:
    x: np.ndarray  # trajectory, phase, channel, sample
    participant: np.ndarray
    condition: np.ndarray
    meta: dict

    def validate(self):
        if self.x.ndim != 4 or len(self.x) != len(self.participant) or len(self.x) != len(self.condition):
            raise ValueError("Cohort requires aligned [trajectory,phase,channel,time], participant, condition arrays")
        if not np.isfinite(self.x).all() or len(self.x) == 0:
            raise ValueError("Empty/nonfinite EEG cannot enter an experiment")
        if self.x.shape[1] != len(self.meta["phases"]) or self.x.shape[2] != len(self.meta["channels"]):
            raise ValueError("Array dimensions disagree with metadata")
        if self.meta.get("origin") not in {"real", "synthetic_fixture"}:
            raise ValueError("Data origin must be explicit")
        return self

    def save(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, x=self.x.astype(np.float32), participant=self.participant.astype(str),
                            condition=self.condition.astype(np.int64), metadata=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(z["x"], z["participant"], z["condition"], json.loads(str(z["metadata"]))).validate()


def participant_split(cohort, fold, folds, seed):
    from sklearn.model_selection import KFold, train_test_split
    ids = np.unique(cohort.participant)
    if folds < 2 or len(ids) < max(folds, 5):
        raise ValueError("At least five participants and >=2 valid outer folds are required")
    if not 0 <= fold < folds:
        raise ValueError("Invalid outer fold")
    train_ids, test_ids = list(KFold(folds, shuffle=True, random_state=seed).split(ids))[fold]
    fit, val = train_test_split(ids[train_ids], test_size=max(1, round(len(train_ids) * .2)), random_state=seed)
    mapping = {"train": sorted(fit.tolist()), "validation": sorted(val.tolist()), "test": sorted(ids[test_ids].tolist())}
    groups = [set(mapping[k]) for k in mapping]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise AssertionError("Participant leakage")
    indexes = {k: np.flatnonzero(np.isin(cohort.participant, v)) for k, v in mapping.items()}
    if any(len(v) == 0 for v in indexes.values()):
        raise ValueError("Empty split")
    return mapping, indexes
