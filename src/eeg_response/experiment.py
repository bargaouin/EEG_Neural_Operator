from __future__ import annotations

import json
import hashlib
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from opacus.accountants import RDPAccountant

from .common import Cohort, digest, environment, participant_split, write_json
from .evaluate import fidelity, membership_audit, nearest_neighbor_audit, utility
from .models import make_model
from .privacy import SpectralGaussian, noise_for_budget, private_generator, private_step


def checkpoint(path, payload):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def generate(model, conditions, device, count=64, sample_steps=30):
    model.eval()
    values = []
    for i in range(0, len(conditions), count):
        condition = torch.as_tensor(conditions[i:i+count], dtype=torch.long, device=device)
        with torch.no_grad():
            values.append(model.sample(condition, sample_steps=sample_steps).cpu().numpy())
    return np.concatenate(values)


def train_neural(cohort, training, config, folder, device):
    seed = int(config.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(config["method"], cohort.x.shape[1:], len(cohort.meta["conditions"]),
                       steps=config.get("diffusion_steps", 100), width=config.get("width", 32)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.get("learning_rate", .0005))
    persons = np.unique(cohort.participant[training])
    by_person = [training[cohort.participant[training] == p] for p in persons]
    training_fingerprint = hashlib.sha256(cohort.x[training].tobytes()+cohort.participant[training].tobytes()+cohort.condition[training].tobytes()).hexdigest()
    steps = int(config.get("steps", 1500))
    batch = min(int(config.get("participants_per_step", 4)), len(persons))
    q = batch/len(persons)
    epsilon = config.get("epsilon")
    delta = float(config.get("delta", 1e-5))
    private = epsilon is not None
    accountant = RDPAccountant()
    sigma = noise_for_budget(float(epsilon), delta, q, steps) if private else 0.
    noise_rng = private_generator() if private else None
    start, history = 0, []
    saved = folder / "checkpoint.pt"
    if saved.exists():
        old = torch.load(saved, map_location=device, weights_only=False)
        if old["config"] != config or old.get("training_fingerprint") != training_fingerprint:
            raise ValueError("Checkpoint configuration or training data differs; use a distinct output directory")
        model.load_state_dict(old["model"]); optimizer.load_state_dict(old["optimizer"])
        start, history = old["step"], old["history"]
        if private:
            accountant.load_state_dict(old["accountant"])
        else:
            rng.bit_generator.state = old["data_rng"]
            torch.set_rng_state(old["torch_rng"].cpu())
            if device == "cuda" and old.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(old["cuda_rng"])
    interrupted = [False]
    previous_handlers = {}
    for sig in [signal.SIGTERM, signal.SIGUSR1]:
        previous_handlers[sig] = signal.signal(sig, lambda *_: interrupted.__setitem__(0, True))
    try:
        model.train()
        for step in range(start, steps):
            if private:
                selected = torch.nonzero(torch.rand(len(persons), generator=noise_rng) < q, as_tuple=False).flatten().tolist()
            else:
                selected = rng.choice(len(persons), batch, replace=False).tolist()
            losses = []
            for person_index in selected:
                choices = by_person[person_index]
                cap = min(int(config.get("windows_per_participant_step", 4)), len(choices))
                # Data-dependent contributions are contained within a single participant's clipped gradient.
                indices = rng.choice(choices, cap, replace=False)
                x = torch.as_tensor(cohort.x[indices], device=device)
                if config["method"] == "response_unpaired":
                    # Within-person shuffle only. Cross-person pairing would violate this DP decomposition.
                    x = x.clone()
                    for phase in range(1, x.shape[1]):
                        x[:, phase] = x[torch.randperm(len(x), device=device), phase]
                condition = torch.as_tensor(cohort.condition[indices], dtype=torch.long, device=device)
                losses.append(model.loss(x, condition).mean())
            if private:
                private_step(model, optimizer, losses, float(config.get("clip", 1.)), sigma, batch, noise_rng)
                accountant.step(noise_multiplier=sigma, sample_rate=q)
            else:
                optimizer.zero_grad(set_to_none=True)
                torch.stack(losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
                optimizer.step()
            if (step+1) % 50 == 0 or step == steps-1:
                value = float(np.mean([float(x.detach()) for x in losses])) if losses else None
                history.append({"step": step+1, "training_loss": value})
                print(json.dumps(history[-1]), flush=True)
            if (step+1) % 100 == 0 or step == steps-1 or interrupted[0]:
                checkpoint(saved, {"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "training_fingerprint": training_fingerprint,
                                   "step": step+1, "history": history, "accountant": accountant.state_dict() if private else None,
                                   "data_rng": None if private else rng.bit_generator.state,
                                   "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" and not private else None,
                                   "torch_rng": None if private else torch.get_rng_state()})
            if interrupted[0]:
                raise SystemExit(75)
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    model.eval()
    privacy = {"epsilon": accountant.get_epsilon(delta) if private else None, "delta": delta if private else None,
               "noise_multiplier": sigma if private else None, "sampling_rate": q if private else None,
               "steps": steps, "clipping_norm": config.get("clip", 1.) if private else None,
               "protected_unit": "one participant and all their included windows/sessions",
               "adjacency": "add/remove-one participant contribution, conditional on fixed public roster and preprocessing specification",
               "sampler": "independent Bernoulli participant inclusion each step" if private else "nonprivate fixed-size participant sampling",
               "accountant": "Opacus RDP" if private else None,
               "history": [list(x) for x in accountant.history] if private else [],
               "release_scope": "generator parameters and public-condition postprocessing only; excludes manifests, raw data, training logs, validation and evaluation reports",
               "randomness": "unpublished entropy-seeded CPU PRNG for private Poisson sampling and Gaussian noise; not cryptographic local DP",
               "selection": "fixed predeclared steps, no private validation selection of generator checkpoint",
               "warning": "Budgets are per model. Releasing multiple folds, seeds, or methods requires composition; the source data here are already public."}
    checkpoint(folder / "model_parameters.pt", {"method": config["method"], "shape": list(cohort.x.shape[1:]),
               "conditions": len(cohort.meta["conditions"]), "model": model.state_dict(), "config": config})
    return model, privacy


def run(data_path, config, out, allow_cpu=False, pilot=False):
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "2")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not allow_cpu:
        raise RuntimeError("No CUDA allocation. Submit with sbatch; --allow-cpu is for an explicit local pilot only")
    cohort = Cohort.load(data_path)
    if not pilot and (cohort.meta["origin"] != "real" or len(np.unique(cohort.participant)) < 20):
        raise ValueError("Full benchmark runs require real data and >=20 admitted participants; use --pilot for infrastructure checks")
    seed = int(config.get("seed", 0))
    mapping, indexes = participant_split(cohort, int(config.get("fold", 0)), int(config.get("folds", 5)), seed)
    source_hash = digest(data_path)
    existing = folder / "result.json"
    if existing.exists():
        previous = json.loads(existing.read_text())
        if previous["config"] == config and previous["data_sha256"] == source_hash:
            print("Matching completed run already exists", flush=True)
            return previous
        raise ValueError("Output directory already contains another experiment")
    write_json(folder / "config.json", config)
    write_json(folder / "split_manifest.json", mapping)
    write_json(folder / "status.json", {"state": "running", "origin": cohort.meta["origin"], "device": device})
    rng = np.random.default_rng(seed)
    started = time.time()
    training = indexes["train"]
    nsynth = int(config.get("synthetic_trajectories", 256))
    conditions = np.arange(nsynth) % len(cohort.meta["conditions"])
    if config["method"] == "spectral_gaussian":
        model = SpectralGaussian().fit(cohort.x[training], cohort.participant[training], cohort.condition[training],
                     len(cohort.meta["conditions"]), config.get("epsilon"), float(config.get("delta", 1e-5)))
        synthetic = model.sample(conditions, rng)
        privacy = model.privacy
        privacy.update({"history": [[privacy["noise_multiplier"], 1., 1]] if privacy.get("epsilon") is not None else [],
                        "protected_unit": "participant", "release_scope": "clipped joint spectral mean and postprocessing only"})
        np.savez_compressed(folder / "spectral_parameters.npz", mean=model.mean, shape=model.shape)
        scores = {k: model.membership_score(cohort.x[v], cohort.condition[v]) for k, v in indexes.items() if k in {"train", "test"}}
    else:
        model, privacy = train_neural(cohort, training, config, folder, device)
        # This randomness is postprocessing. Fixed sampling seeds are safe AFTER the DP model is fixed.
        torch.manual_seed(seed+1907)
        synthetic = generate(model, conditions, device, sample_steps=int(config.get("sample_steps", 30)))
        scores = {}
        for k in ["train", "test"]:
            v = indexes[k]
            chunks = []
            for i in range(0, len(v), 32):
                ix = v[i:i+32]
                with torch.no_grad():
                    chunks.append(model.membership_score(torch.as_tensor(cohort.x[ix], device=device),
                                   torch.as_tensor(cohort.condition[ix], dtype=torch.long, device=device)).cpu().numpy())
            scores[k] = np.concatenate(chunks)
    if not np.isfinite(synthetic).all():
        raise FloatingPointError("Generator produced nonfinite waveforms")
    np.savez_compressed(folder / "synthetic_draws.npz", x=synthetic, condition=conditions,
                        origin="generated_from_fitted_model", dataset=cohort.meta["dataset"])
    test = indexes["test"]
    bootstrap = int(config.get("bootstrap", 200))
    response = fidelity(cohort.x[test], synthetic, cohort.participant[test], bootstrap, seed)
    usefulness = utility(cohort, indexes, synthetic, int(config.get("classifier_steps", 100)), seed, device, bootstrap)
    attacks = membership_audit(scores["train"], cohort.participant[training], scores["test"], cohort.participant[test])
    result = {"status": "completed", "evidence_level": "infrastructure_pilot" if pilot else "prespecified_benchmark_run",
              "origin": cohort.meta["origin"], "dataset": cohort.meta["dataset"], "data_sha256": source_hash,
              "config": config, "environment": environment(), "device": device, "elapsed_seconds": time.time()-started,
              "participants": {k: len(v) for k, v in mapping.items()}, "fidelity": response, "utility": usefulness,
              "membership_attack": attacks, "nearest_neighbor": nearest_neighbor_audit(cohort.x[training], cohort.x[test], synthetic),
              "privacy": privacy, "clinical_claim": None,
              "generator_parameters": int(model.mean.size) if config["method"] == "spectral_gaussian" else sum(p.numel() for p in model.parameters()),
              "limitations": ["Task-associated EEG responses are not clinical stress/PTSD diagnoses.",
                              "Fixed synthetic draws and fitted models condition the reported bootstrap intervals.",
                              "Native montage replication is separate from cross-hardware transfer.",
                              "No top-tier novelty or benefit is established merely by running this implementation."]}
    write_json(folder / "result.json", result)
    write_json(folder / "status.json", {"state": "completed", "elapsed_seconds": result["elapsed_seconds"]})
    return result


def compose(run_folders, delta=1e-5):
    """Conservative sequential composition over each person's participating model releases.

    Does not treat repeated CV folds/seeds as disjoint. Does not claim private evaluation outputs.
    """
    ledgers = {}
    for folder in map(Path, run_folders):
        result = json.loads((folder / "result.json").read_text())
        if result["privacy"].get("epsilon") is None:
            raise ValueError("A nonprivate fitted model in this release set prevents a participant-DP claim")
        ids = json.loads((folder / "split_manifest.json").read_text())["train"]
        for person in ids:
            ledgers.setdefault(person, RDPAccountant())
            for sigma, q, count in result["privacy"]["history"]:
                for _ in range(int(count)):
                    ledgers[person].step(noise_multiplier=sigma, sample_rate=q)
    if not ledgers:
        raise ValueError("No private releases supplied")
    eps = {p: a.get_epsilon(delta) for p, a in ledgers.items()}
    return {"delta": delta, "max_participant_epsilon": max(eps.values()), "per_participant_epsilon": eps,
            "scope": "specified generator parameter releases only, conditional on fixed preprocessing/rosters; evaluation outputs excluded"}
