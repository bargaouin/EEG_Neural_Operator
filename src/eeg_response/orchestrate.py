from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from .common import environment, write_json


def matrix(study_path, destination, stage="pilot", datasets=None):
    study = yaml.safe_load(Path(study_path).read_text())
    rows = []
    datasets = datasets or study["datasets"]
    training_keys = ["steps", "width", "diffusion_steps", "sample_steps", "participants_per_step",
                     "windows_per_participant_step", "learning_rate", "clip", "synthetic_trajectories",
                     "classifier_steps", "bootstrap", "delta"]
    for dataset in datasets:
        seeds = study["seeds"] if stage == "full" else study["seeds"][:1]
        folds = range(study["folds"]) if stage == "full" else [0]
        methods = study["methods"] if stage == "full" else ["spectral_gaussian", "vae", "joint_psd_ddpm", "response_ddpm", "response_no_psd", "response_independent", "response_unpaired", "independent_ddpm", "joint_ddpm"]
        for seed in seeds:
            for fold in folds:
                for method in methods:
                    budgets = [None]
                    if method in study["private_methods"]:
                        budgets += study["privacy_budgets"] if stage == "full" else [8.]
                    for epsilon in budgets:
                        config = {key: study[key] for key in training_keys}
                        config.update({"seed": seed, "fold": fold, "folds": study["folds"], "method": method, "epsilon": epsilon})
                        if stage == "pilot":
                            config.update(steps=100, classifier_steps=30, bootstrap=100, synthetic_trajectories=64)
                        label = "nonprivate" if epsilon is None else f"eps{epsilon:g}"
                        name = f"{dataset}/{stage}/{method}/{label}/seed{seed}_fold{fold}"
                        rows.append({"data": f"data/processed/{dataset}.npz", "out": f"runs/{name}",
                                     "config": config, "pilot": stage == "pilot"})
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(row)+"\n" for row in rows))
    return {"file": str(destination), "tasks": len(rows), "stage": stage, "datasets": datasets}


def doctor(cluster=False):
    result = {"environment": environment(), "cuda_available": torch.cuda.is_available(),
              "disk_free_gib": shutil.disk_usage(Path.cwd()).free/2**30,
              "sbatch_available": bool(shutil.which("sbatch")), "sinfo_available": bool(shutil.which("sinfo"))}
    if torch.cuda.is_available():
        result["gpu"] = torch.cuda.get_device_name()
        result["capability"] = list(torch.cuda.get_device_capability())
        result["torch_architectures"] = torch.cuda.get_arch_list()
        x = torch.randn(8, 8, device="cuda"); (x@x).sum().item()
    if cluster:
        if not shutil.which("sbatch") or not shutil.which("sinfo"):
            raise RuntimeError("This terminal is not connected to a Slurm installation")
        proc = subprocess.run(["sinfo", "-h", "-o", "%P|%a|%G"], check=True, capture_output=True, text=True)
        result["partitions"] = proc.stdout.strip().splitlines()
    return result


def sbatch(repo, script, arguments, partition, name, dependency=None, array=None, gpu=False, account=None):
    command = ["sbatch", "--parsable", "--job-name", name, "--partition", partition,
               "--cpus-per-task", "4", "--mem", "32G", "--time", "08:00:00" if gpu else "04:00:00",
               "--output", str(repo/"logs"/"%x_%A_%a.log")]
    if gpu:
        command += ["--gres", "gpu:1"]
    if account:
        command += ["--account", account]
    if dependency:
        command += ["--dependency", "afterok:"+dependency]
    if array:
        command += ["--array", array]
    command += [str(repo/"slurm"/script)] + list(map(str, arguments))
    result = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    job = result.split(";")[0]
    if not job.isdigit():
        raise ValueError(f"Unexpected sbatch receipt: {result}")
    return job, command


def submit(study, partition=None, cpu_partition="cpu", stage="full", concurrency=1, account=None, datasets=None):
    repo = Path.cwd().resolve()
    if not (repo/"slurm"/"worker.sbatch").is_file():
        raise ValueError("Run from the repository root")
    state = doctor(cluster=True)
    available = {line.split("|")[0].rstrip("*") for line in state["partitions"]}
    if partition is None:
        partition = next((p for p in ["gpu-a100", "gpu-v100"] if p in available), None)
    if partition not in available or cpu_partition not in available:
        raise ValueError(f"Requested partitions unavailable. Observed: {sorted(available)}")
    if concurrency < 1 or concurrency > 4:
        raise ValueError("Concurrency must be between 1 and 4 per dataset array")
    datasets = datasets or yaml.safe_load(Path(study).read_text())["datasets"]
    (repo/"logs").mkdir(exist_ok=True)
    manifest = repo/"runs"/"submission.json"
    if manifest.exists():
        raise ValueError("Existing runs/submission.json prevents duplicate submission. Monitor that run or archive its receipt explicitly")
    jobs = []
    # Persist after EVERY accepted submission. A later error must not lose already accepted job IDs.
    def record(kind, dataset, receipt):
        job, command = receipt
        jobs.append({"kind": kind, "dataset": dataset, "job_id": job, "command": command})
        write_json(manifest, {"stage": stage, "jobs": jobs, "state": "submitting", "environment": state})
        print(f"Submitted {kind} {dataset}: {job}", flush=True)
        return job
    final_jobs = []
    for dataset in datasets:
        prep = record("download_vet", dataset, sbatch(repo, "prepare.sbatch", [repo, sys.executable, dataset], cpu_partition,
                      f"eeg-{dataset}-audit", account=account))
        pilot_file = repo/"runs"/f"{dataset}_pilot.jsonl"
        planned = matrix(study, pilot_file, "pilot", [dataset])
        pilot_job = record("pilot_array", dataset, sbatch(repo, "worker.sbatch", [repo, sys.executable, pilot_file], partition,
                          f"eeg-{dataset}-pilot", dependency=prep, array=f"0-{planned['tasks']-1}%{concurrency}", gpu=True, account=account))
        final = pilot_job
        if stage == "full":
            full_file = repo/"runs"/f"{dataset}_full.jsonl"
            planned = matrix(study, full_file, "full", [dataset])
            final = record("full_array", dataset, sbatch(repo, "worker.sbatch", [repo, sys.executable, full_file], partition,
                         f"eeg-{dataset}-full", dependency=pilot_job, array=f"0-{planned['tasks']-1}%{concurrency}", gpu=True, account=account))
        final_jobs.append(final)
    record("report", "all", sbatch(repo, "report.sbatch", [repo, sys.executable], cpu_partition, "eeg-report",
                                   dependency=":".join(final_jobs), account=account))
    write_json(manifest, {"stage": stage, "state": "submitted", "jobs": jobs, "environment": state})
    return {"receipt": str(manifest), "jobs": jobs,
            "maximum_simultaneous_gpu_tasks": concurrency*len(datasets),
            "monitor": "squeue -u "+os.getenv("USER", "bargaouin")}


def summarize(root, out):
    root, out = Path(root), Path(out)
    results = [json.loads(p.read_text()) for p in sorted(root.rglob("result.json"))]
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        rows.append({"dataset": r["dataset"], "origin": r["origin"], "evidence_level": r["evidence_level"],
            "method": r["config"]["method"], "seed": r["config"]["seed"], "fold": r["config"]["fold"],
            "epsilon": r["privacy"].get("epsilon"), "alpha_response_w1": r["fidelity"]["alpha_response_w1"],
            "heldout_response_w1": r["fidelity"]["heldout_correlation_mobility_response_w1"],
            "real_only_ba": r["utility"]["real_only_psd_logreg"]["participant_mean_balanced_accuracy"],
            "synthetic_only_ba": r["utility"]["synthetic_only_psd_logreg"]["participant_mean_balanced_accuracy"],
            "augmented_ba": r["utility"]["real_plus_synthetic_psd_logreg"]["participant_mean_balanced_accuracy"],
            "ordinary_augmented_ba": r["utility"]["real_plus_ordinary_augmentation"]["participant_mean_balanced_accuracy"],
            "membership_auc": r["membership_attack"]["auc"], "elapsed_seconds": r["elapsed_seconds"]})
    if not rows:
        raise ValueError("No completed result files; no results table will be fabricated")
    with (out/"results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    # Paired participant uncertainty for augmentation vs real-only, averaging repeated appearances FIRST.
    paired = {}
    for r in results:
        key = (r["dataset"], r["config"]["method"], r["config"].get("epsilon"), r["evidence_level"])
        target = paired.setdefault(key, {})
        a = r["utility"]["real_only_psd_logreg"]["per_participant_balanced_accuracy"]
        b = r["utility"]["real_plus_synthetic_psd_logreg"]["per_participant_balanced_accuracy"]
        for person in set(a)&set(b):
            target.setdefault(person, []).append(b[person]-a[person])
    comparisons = []
    rng = np.random.default_rng(1907)
    for key, people in paired.items():
        values = np.asarray([np.mean(v) for v in people.values()])
        distribution = [np.mean(rng.choice(values, len(values), replace=True)) for _ in range(2000)]
        comparisons.append({"dataset": key[0], "method": key[1], "configured_epsilon": key[2], "evidence_level": key[3],
                            "participants": len(values), "augmentation_minus_real_only_ba": float(values.mean()),
                            "paired_participant_95ci": np.quantile(distribution, [.025, .975]).tolist(),
                            "interpretation": "Conditional on fitted models and fixed test predictions; repeated folds/seeds are not independent participants"})
    write_json(out/"paired_comparisons.json", comparisons)
    lines = ["# EEG response benchmark results", "", f"Completed runs: {len(rows)}. No missing/failed run is imputed.", "",
             "Lower response W1 is better. Higher phase-classification balanced accuracy is better. These are task responses, not PTSD diagnosis.", "",
             "| Dataset | Evidence | Method | Seed/fold | Actual epsilon | Alpha response W1 | Real BA | +Synthetic BA | +Ordinary BA | MIA AUC |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        eps = "nonprivate" if r["epsilon"] is None else f"{r['epsilon']:.3f}"
        lines.append(f"| {r['dataset']} | {r['evidence_level']} | {r['method']} | {r['seed']}/{r['fold']} | {eps} | {r['alpha_response_w1']:.4f} | {r['real_only_ba']:.3f} | {r['augmented_ba']:.3f} | {r['ordinary_augmented_ba']:.3f} | {r['membership_auc']:.3f} |")
    lines += ["", "Per-model epsilon values do not describe the privacy cost of releasing the entire experiment sweep. Use the compose command for an explicitly selected release set.",
              "", "The registered primary W1 values are reported by run; means over overlapping CV folds are descriptive. The paired utility interval resamples participants after averaging repeated predictions, not windows or seeds."]
    (out/"summary.md").write_text("\n".join(lines)+"\n")
    return {"runs": len(rows), "summary": str(out/"summary.md"), "csv": str(out/"results.csv")}
