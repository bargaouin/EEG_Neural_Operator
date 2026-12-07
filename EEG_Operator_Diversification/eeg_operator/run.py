from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .baselines import BASELINES, fit_wiener, predict_baseline, robust
from .corruption import corrupt, evaluation_grid
from .data import load_subset, sha256, write_json
from .metrics import example_metrics, participant_nmse
from .models import METHODS, loss_terms, make_model, parameter_count, predict


def environment(device):
    return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
            "torch": torch.__version__, "device": device, "slurm_job_id": os.getenv("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "source_hashes": {name: sha256(Path(__file__).parent / name) for name in
                              ["data.py", "corruption.py", "models.py", "baselines.py", "metrics.py", "run.py"]}}


def model_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def fit_model(method, seed, reference, val, scale, config, folder, device):
    torch.manual_seed(seed)
    model = make_model(method, scale, config).to(device)
    rng = np.random.default_rng(seed + 701)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    history = []
    best_score = participant_nmse(predict(model, val["noisy"], device), val["reference"], val["participant"])
    best, best_step = model_state(model), 0
    history.append({"step": 0, "validation_nmse": best_score, "training_loss": None})
    started = time.time()
    for step in range(1, config["steps"] + 1):
        model.train()
        indexes = rng.integers(len(reference), size=config["batch_size"])
        target = reference[indexes]
        noisy = corrupt(target, rng)
        x = torch.as_tensor(target, device=device)
        y = torch.as_tensor(noisy, device=device)
        prediction = model(y)
        nmse, spectral = loss_terms(prediction, x)
        weight = config["spectral_loss_weight"] if method not in ("fno_no_spectral_loss", "cnn") else 0
        loss = nmse + weight * spectral
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss in {method}/{seed}/{step}")
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % config["validation_every"] == 0 or step == config["steps"]:
            score = participant_nmse(predict(model, val["noisy"], device), val["reference"], val["participant"])
            item = {"step": step, "validation_nmse": score, "training_loss": float(loss.detach())}
            history.append(item)
            print(json.dumps({"method": method, "seed": seed, **item}), flush=True)
            if score < best_score:
                best_score, best_step, best = score, step, model_state(model)
    model.load_state_dict(best)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(best, folder / "model.pt")
    receipt = {"method": method, "seed": seed, "best_step": best_step, "best_validation_nmse": best_score,
               "parameter_count_real": parameter_count(model), "training_seconds": time.time() - started,
               "history": history, "config": config, "device": device}
    write_json(folder / "training.json", receipt)
    return model, receipt


def evaluate(method, seed, prediction, grid, elapsed, parameters):
    metrics = example_metrics(prediction, grid["reference"], grid["noisy"])
    rows = []
    for person in np.unique(grid["participant"]):
        for kind in np.unique(grid["kind"]):
            for snr in np.unique(grid["snr_db"]):
                keep = (grid["participant"] == person) & (grid["kind"] == kind) & (grid["snr_db"] == snr)
                rows.append({"method": method, "seed": seed, "participant": str(person), "kind": str(kind), "snr_db": float(snr),
                             **{key: float(np.mean(value[keep])) for key, value in metrics.items()},
                             "examples": int(keep.sum()), "inference_seconds_per_example": elapsed / len(prediction),
                             "parameters": parameters})
    return rows


def run(data, output, config, device="auto", methods=None, development=False):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, int(os.getenv("SLURM_CPUS_PER_TASK", "4"))))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    reference, ids, phase, metadata, split = load_subset(data)
    train = reference[split["train"]]
    scale = np.sqrt(np.mean(train.astype(np.float64) ** 2, axis=(0, 2))).astype(np.float32).clip(.05)
    validation = evaluation_grid(reference[split["validation"]], ids[split["validation"]], phase[split["validation"]], config["evaluation_seed"] + 1)
    evaluation_split = "validation" if development else "test"
    grid = evaluation_grid(reference[split[evaluation_split]], ids[split[evaluation_split]], phase[split[evaluation_split]],
                           config["evaluation_seed"] + (1 if development else 0))
    methods = list(METHODS if methods is None else methods)
    receipt = {"config": config, "data_sha256": sha256(data), "metadata": metadata, "environment": environment(device),
               "evaluation_split": evaluation_split, "development": development, "methods": methods,
               "inference_batch": 128, "normalization": "per-channel RMS fitted on training references only"}
    # Reusing this output folder requires identical data, code, settings and execution mode.
    stable = {key: receipt[key] for key in ["config", "data_sha256", "evaluation_split", "development", "methods"]}
    stable["numerical_environment"] = {key: receipt["environment"][key] for key in ["numpy", "torch", "device", "source_hashes"]}
    signature = hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()
    receipt["signature"] = signature
    receipt_path = out / "run_manifest.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()).get("signature") != signature:
        raise ValueError("Output folder belongs to another protocol/source/device; choose a new folder")
    write_json(receipt_path, receipt)
    started = time.time()
    fitted_models, training_receipts = {}, []
    # Fit all selected models using training and validation only, before any final test evaluation.
    for method in methods:
        for seed in config["seeds"]:
            folder = out / "models" / method / str(seed)
            if (folder / "training.json").exists() and (folder / "model.pt").exists():
                info = json.loads((folder / "training.json").read_text())
                if info["config"] != config:
                    raise ValueError("Saved training settings differ")
                print(f"Reusing completed fit {method}/{seed}", flush=True)
            else:
                _, info = fit_model(method, seed, train, validation, scale, config, folder, device)
            training_receipts.append(info)
            fitted_models[(method, seed)] = folder
    # Fit classical supervised shrinkage from the same reference training pool and known corruption family.
    fit_grid = evaluation_grid(train, ids[split["train"]], phase[split["train"]], config["evaluation_seed"] + 2)
    fitted = {"wiener": fit_wiener(fit_grid["noisy"], fit_grid["reference"]),
              "hampel_wiener": fit_wiener(robust(fit_grid["noisy"]), fit_grid["reference"])}
    np.savez_compressed(out / "baseline_parameters.npz", **fitted)
    rows, examples = [], {}
    # Predeclared example: first held-out reference, Gaussian corruption, 5 dB input SNR.
    example_mask = (grid["reference_index"] == 0) & (grid["kind"] == "gaussian") & (grid["snr_db"] == 5)
    if example_mask.sum() != 1:
        raise AssertionError("Example selection must be fixed and unique")
    examples["reference"] = grid["reference"][example_mask][0]
    examples["noisy"] = grid["noisy"][example_mask][0]
    for method in BASELINES:
        t0 = time.time(); prediction = predict_baseline(method, grid["noisy"], fitted); dt = time.time() - t0
        rows.extend(evaluate(method, -1, prediction, grid, dt, int(fitted[method].size) if method in fitted else 0))
        examples[method] = prediction[example_mask][0]
    for (method, seed), folder in fitted_models.items():
        model = make_model(method, scale, config).to(device)
        model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))
        # Synchronize because GPU calls are asynchronous.
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time(); prediction = predict(model, grid["noisy"], device)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        rows.extend(evaluate(method, seed, prediction, grid, dt, parameter_count(model)))
        if seed == config["seeds"][0]:
            examples[method] = prediction[example_mask][0]
    with (out / "participant_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(out / "fixed_example.npz", **examples)
    write_json(out / "training_receipts.json", training_receipts)
    write_json(out / "completion.json", {"status": "completed", "development": development, "evaluation_split": evaluation_split,
               "trained_models": len(fitted_models), "baseline_methods": len(BASELINES), "participants_evaluated": len(np.unique(grid["participant"])),
               "evaluation_views": len(grid["noisy"]), "elapsed_seconds": time.time() - started,
               "signature": signature, "note": "Controlled removal of added corruption; reference EEG may retain native artifacts"})
    print(json.dumps(json.loads((out / "completion.json").read_text()), indent=2), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description="Run the small SAM40 denoising study")
    parser.add_argument("--data", type=Path, default=Path("data/sam40_denoising_subset.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/today"))
    parser.add_argument("--config", type=Path, default=Path("configs/today.json"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--development", action="store_true", help="Evaluate validation only; never evaluate test")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--methods", choices=METHODS, nargs="+")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.steps is not None:
        config["steps"] = args.steps
    if args.seeds is not None:
        config["seeds"] = args.seeds
    run(args.data, args.out, config, args.device, args.methods, args.development)


if __name__ == "__main__":
    main()
