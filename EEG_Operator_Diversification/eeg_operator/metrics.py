from __future__ import annotations
import numpy as np


def example_metrics(prediction, reference, noisy):
    signal_power = np.mean(reference.astype(np.float64) ** 2, axis=(1, 2))
    error = np.mean((prediction.astype(np.float64) - reference) ** 2, axis=(1, 2))
    input_error = np.mean((noisy.astype(np.float64) - reference) ** 2, axis=(1, 2))
    nmse = error / np.maximum(signal_power, 1e-12)
    a = prediction.reshape(len(reference), -1).astype(np.float64)
    b = reference.reshape(len(reference), -1).astype(np.float64)
    a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True)
    correlation = np.sum(a * b, -1) / np.sqrt((np.sum(a * a, -1) * np.sum(b * b, -1)).clip(1e-12))
    window = np.hanning(reference.shape[-1] + 1)[:-1]
    frequency = np.fft.rfftfreq(reference.shape[-1], 1 / 128)
    pp = abs(np.fft.rfft(prediction * window, axis=-1)) ** 2
    rp = abs(np.fft.rfft(reference * window, axis=-1)) ** 2
    band_errors = []
    for lo, hi in [(4, 8), (8, 13), (13, 30)]:
        keep = (frequency >= lo) & (frequency < hi)
        band_errors.append(np.abs(np.log(pp[..., keep].mean(-1) + 1e-5) - np.log(rp[..., keep].mean(-1) + 1e-5)).mean(-1))
    return {"nmse": nmse, "snr_improvement_db": 10 * np.log10(input_error.clip(1e-12) / error.clip(1e-12)),
            "correlation": correlation, "log_band_error": np.stack(band_errors).mean(0)}


def participant_nmse(prediction, reference, participant):
    values = np.mean((prediction - reference) ** 2, axis=(1, 2)) / np.maximum(np.mean(reference ** 2, axis=(1, 2)), 1e-6)
    return float(np.mean([np.mean(values[participant == p]) for p in np.unique(participant)]))
