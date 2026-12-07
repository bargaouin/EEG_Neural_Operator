"""Known added corruption; the observed reference EEG is not certified clean."""
from __future__ import annotations
import numpy as np

KINDS = ["gaussian", "impulsive", "drift"]
SNR_DB = [0., 5., 10.]


def corrupt(reference, rng, kinds=None, snr_db=None):
    n, c, t = reference.shape
    kinds = rng.integers(0, len(KINDS), n) if kinds is None else np.broadcast_to(kinds, (n,))
    snr_db = rng.uniform(0, 10, n) if snr_db is None else np.broadcast_to(snr_db, (n,))
    noise = rng.standard_normal(reference.shape).astype(np.float32)
    grid = np.arange(t)[None, None, :] / 128
    for i in range(n):
        if kinds[i] == 1:
            impulses = np.zeros((c, t), dtype=np.float32)
            for channel in range(c):
                locations = rng.choice(t, int(rng.integers(3, 10)), replace=False)
                impulses[channel, locations] = rng.laplace(0, 4, len(locations))
            noise[i] = .15 * noise[i] + impulses
        elif kinds[i] == 2:
            frequency = rng.uniform(.3, 2., (c, 1))
            phase = rng.uniform(0, 2 * np.pi, (c, 1))
            drift = np.sin(2 * np.pi * frequency * grid[0] + phase)
            center = rng.uniform(.3, 1.7)
            blink = np.exp(-.5 * ((grid[0] - center) / rng.uniform(.06, .18)) ** 2)
            topography = np.asarray([1, 1, .8, .8, .2, .2, .2, .2])[:, None]
            noise[i] = .15 * noise[i] + drift + 2 * topography * blink
    # Corruption scale is an evaluation construction; predictors never receive reference-derived SNR.
    signal_power = np.mean(reference.astype(np.float64) ** 2, axis=(1, 2), keepdims=True)
    noise_power = np.mean(noise.astype(np.float64) ** 2, axis=(1, 2), keepdims=True)
    gain = np.sqrt(signal_power / np.maximum(noise_power, 1e-12) * 10 ** (-np.asarray(snr_db)[:, None, None] / 10))
    return (reference + noise * gain).astype(np.float32)


def evaluation_grid(reference, participant, phase, seed=20261130):
    rng = np.random.default_rng(seed)
    noisy, target, ids, phases, kinds, levels, example = [], [], [], [], [], [], []
    for kind in range(len(KINDS)):
        for snr in SNR_DB:
            noisy.append(corrupt(reference, rng, kind, snr)); target.append(reference)
            ids.extend(participant); phases.extend(phase)
            kinds.extend([KINDS[kind]] * len(reference)); levels.extend([snr] * len(reference)); example.extend(range(len(reference)))
    return {"noisy": np.concatenate(noisy), "reference": np.concatenate(target), "participant": np.asarray(ids),
            "phase": np.asarray(phases), "kind": np.asarray(kinds), "snr_db": np.asarray(levels),
            "reference_index": np.asarray(example)}
