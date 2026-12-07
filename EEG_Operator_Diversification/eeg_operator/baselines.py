from __future__ import annotations
import numpy as np
import torch
from .models import hampel

BASELINES = ["identity", "zero", "moving_average", "bandpass", "wiener", "hampel_wiener"]


def robust(x):
    with torch.no_grad():
        return hampel(torch.as_tensor(x)).numpy()


def fit_wiener(noisy, reference):
    y, x = np.fft.rfft(noisy, axis=-1), np.fft.rfft(reference, axis=-1)
    return np.clip(np.real(np.sum(y.conj() * x, axis=0)) / (np.sum(abs(y) ** 2, axis=0) + 1e-8), 0, 1).astype(np.float32)


def predict_baseline(method, noisy, fitted):
    if method == "identity":
        return noisy.copy()
    if method == "zero":
        return np.zeros_like(noisy)
    if method == "moving_average":
        padded = np.pad(noisy, ((0, 0), (0, 0), (2, 2)), mode="reflect")
        return np.stack([np.convolve(v, np.ones(5) / 5, mode="valid") for v in padded.reshape(-1, padded.shape[-1])]).reshape(noisy.shape).astype(np.float32)
    y = robust(noisy) if method == "hampel_wiener" else noisy
    ft = np.fft.rfft(y, axis=-1)
    if method == "bandpass":
        freq = np.fft.rfftfreq(noisy.shape[-1], 1 / 128)
        gain = ((freq >= 1) & (freq <= 40)).astype(float)[None]
    elif method in ("wiener", "hampel_wiener"):
        gain = fitted[method]
    else:
        raise ValueError(method)
    return np.fft.irfft(ft * gain, n=noisy.shape[-1], axis=-1).astype(np.float32)
