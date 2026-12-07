"""Explicit per-participant DP-SGD with exact Bernoulli sampling and Opacus RDP accounting."""
from __future__ import annotations

import secrets

import numpy as np
import torch
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier


def private_generator():
    # Never seed private sampling/noise from a published experimental seed, and never export this state.
    g = torch.Generator(device="cpu")
    g.manual_seed(secrets.randbits(63))
    return g


def noise_for_budget(epsilon, delta, q, steps):
    if epsilon <= 0 or not 0 < delta < 1 or not 0 < q <= 1 or steps < 1:
        raise ValueError("Invalid privacy mechanism parameters")
    return get_noise_multiplier(target_epsilon=epsilon, target_delta=delta, sample_rate=q,
                                steps=steps, accountant="rdp", epsilon_tolerance=.01)


def clipped_sum(model, participant_losses, clip):
    params = [p for p in model.parameters() if p.requires_grad]
    total = [torch.zeros_like(p) for p in params]
    norms = []
    for loss in participant_losses:
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads, params)]
        norm = torch.stack([g.square().sum() for g in grads]).sum().sqrt()
        factor = (clip/(norm+1e-12)).clamp(max=1.)
        for result, grad in zip(total, grads):
            result.add_(grad*factor)
        norms.append(float(norm.detach()))
    return params, total, norms


def private_step(model, optimizer, participant_losses, clip, sigma, expected_batch, rng):
    if clip <= 0 or expected_batch <= 0 or sigma <= 0:
        raise ValueError("Invalid DP clipping/noise/denominator")
    params, sums, norms = clipped_sum(model, participant_losses, clip)
    optimizer.zero_grad(set_to_none=True)
    for p, grad in zip(params, sums):
        noise = torch.randn(p.shape, generator=rng, dtype=p.dtype, device="cpu").to(p.device)
        p.grad = (grad+noise*(sigma*clip))/expected_batch
    optimizer.step()  # Empty Poisson batches still add noise and consume a step.
    return norms


class SpectralGaussian:
    """Simple phase-conditional spectral synthesis; no identity/phase coupling model.

    Private variant releases one bounded participant-mean log spectrum using a Gaussian mechanism.
    All conditions are concatenated before clipping, so their releases compose as ONE joint vector.
    """
    def fit(self, x, participants, conditions, nconditions, epsilon=None, delta=1e-5):
        x = np.asarray(x)
        self.shape = tuple(x.shape[1:])
        self.conditions = nconditions
        spectrum = np.log(np.abs(np.fft.rfft(x, axis=-1))**2 / x.shape[-1] + 1e-5)
        shape = (nconditions,)+spectrum.shape[1:]
        # Fixed public support and clipping bound: no fitted global normalizer.
        contributions = []
        for person in np.unique(participants):
            contribution = np.zeros(shape, dtype=np.float64)
            for c in range(nconditions):
                mask = (participants == person) & (conditions == c)
                if mask.any():
                    contribution[c] = spectrum[mask].mean(0).clip(-12, 12)
            contributions.append(contribution)
        values = np.stack(contributions)
        self.privacy = {"epsilon": None, "delta": None, "mechanism": "nonprivate participant-balanced mean"}
        if epsilon is not None:
            bound = 12*np.sqrt(np.prod(shape))
            vectors = values.reshape(len(values), -1)
            vectors *= np.minimum(1, bound/(np.linalg.norm(vectors, axis=1, keepdims=True)+1e-12))
            sigma = noise_for_budget(epsilon, delta, 1., 1)
            rng = np.random.default_rng(secrets.randbits(128))
            self.mean = ((vectors.sum(0)+rng.normal(0, sigma*bound, vectors.shape[1]))/len(values)).reshape(shape).clip(-12, 12)
            accountant = RDPAccountant(); accountant.step(noise_multiplier=sigma, sample_rate=1.)
            self.privacy = {"epsilon": accountant.get_epsilon(delta), "delta": delta, "noise_multiplier": sigma,
                            "steps": 1, "sampling_rate": 1., "clipping_norm": float(bound), "mechanism": "joint participant Gaussian log-spectrum mean"}
        else:
            self.mean = values.mean(0)
        return self

    def sample(self, conditions, rng):
        phases = rng.uniform(0, 2*np.pi, (len(conditions),)+self.mean.shape[1:])
        amplitude = np.sqrt(np.exp(self.mean[np.asarray(conditions)])*self.shape[-1])
        coefficients = amplitude*np.exp(1j*phases)
        coefficients[..., 0] = 0
        coefficients[..., -1] = coefficients[..., -1].real
        return np.fft.irfft(coefficients, n=self.shape[-1], axis=-1).clip(-8, 8).astype(np.float32)

    def membership_score(self, x, conditions):
        spectrum = np.log(np.abs(np.fft.rfft(x, axis=-1))**2/x.shape[-1]+1e-5)
        return -np.square(spectrum-self.mean[conditions]).reshape(len(x), -1).mean(-1)
