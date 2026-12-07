from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def log_bands(x, fs=128, bands=((4., 8.), (8., 13.), (13., 30.))):
    """Differentiable, fixed feature map. No learned private teacher or pooled normalization."""
    window = torch.hann_window(x.shape[-1], device=x.device, dtype=x.dtype)
    power = torch.fft.rfft(x * window, dim=-1).abs().square() / window.square().sum()
    frequencies = torch.fft.rfftfreq(x.shape[-1], 1/fs).to(x.device)
    return torch.stack([torch.log(power[..., (frequencies >= a) & (frequencies < b)].mean(-1) + 1e-5) for a, b in bands], -1)


def physiology_losses(pred, target):
    ph, real = log_bands(pred), log_bands(target)
    marginal = (ph - real).square().flatten(1).mean(1)
    response = ((ph[:, 1:] - ph[:, :1]) - (real[:, 1:] - real[:, :1])).square().flatten(1).mean(1)
    return marginal, response


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(), nn.Conv1d(width, width, 5, padding=2),
                                 nn.GroupNorm(4, width), nn.SiLU(), nn.Conv1d(width, width, 5, padding=2))

    def forward(self, x):
        return (x + self.net(x)) / math.sqrt(2)


class Denoiser(nn.Module):
    def __init__(self, phases, channels, conditions, width=32, independent=False):
        super().__init__()
        self.phases, self.channels, self.independent = phases, channels, independent
        self.conditions = conditions
        input_channels = channels if independent else phases * channels
        self.condition = nn.Embedding(conditions * phases if independent else conditions, width)
        self.time = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Conv1d(input_channels, width, 7, padding=3)
        self.blocks = nn.Sequential(Block(width), Block(width), Block(width))
        self.output = nn.Conv1d(width, input_channels, 7, padding=3)

    def forward(self, x, timestep, condition):
        b, p, c, t = x.shape
        if self.independent:
            x = x.reshape(b*p, c, t)
            timestep = timestep.repeat_interleave(p)
            condition = condition.repeat_interleave(p)*p + torch.arange(p, device=x.device).repeat(b)
        else:
            x = x.reshape(b, p*c, t)
        frequencies = torch.exp(torch.linspace(0, -math.log(10000), 8, device=x.device))
        a = timestep.float()[:, None] * frequencies[None] * 1000
        encoding = torch.cat([a.sin(), a.cos()], -1)
        h = self.input(x) + (self.time(encoding) + self.condition(condition))[:, :, None]
        return self.output(self.blocks(h)).reshape(b, p, c, t)


class Diffusion(nn.Module):
    def __init__(self, shape, conditions, steps=100, width=32, independent=False, psd_weight=0., response_weight=0.):
        super().__init__()
        self.shape, self.conditions, self.steps = tuple(shape), conditions, steps
        self.psd_weight, self.response_weight = psd_weight, response_weight
        self.net = Denoiser(shape[0], shape[1], conditions, width, independent)
        grid = torch.linspace(0, 1, steps+1)
        alpha = torch.cos((grid + .008) / 1.008 * torch.pi/2).square()
        beta = (1-alpha[1:]/alpha[:-1]).clamp(.0001, .999)
        self.register_buffer("beta", beta)
        self.register_buffer("abar", (1-beta).cumprod(0))

    def loss(self, x, condition):
        t = torch.randint(self.steps, (len(x),), device=x.device)
        eps = torch.randn_like(x)
        a = self.abar[t][:, None, None, None]
        noisy = a.sqrt()*x + (1-a).sqrt()*eps
        pred = self.net(noisy, t/self.steps, condition)
        error = (eps - pred).square().flatten(1).mean(1)
        if self.psd_weight or self.response_weight:
            clean = ((noisy - (1-a).sqrt()*pred) / a.sqrt()).clamp(-8, 8)
            marginal, response = physiology_losses(clean, x)
            # Very noisy clean predictions have unstable spectra; fixed SNR weighting is part of the method.
            error = error + a.flatten()*(self.psd_weight*marginal + self.response_weight*response)
        return error

    @torch.no_grad()
    def sample(self, condition, sample_steps=30):
        x = torch.randn((len(condition),)+self.shape, device=condition.device)
        indexes = np.unique(np.linspace(self.steps-1, 0, min(sample_steps, self.steps), dtype=int))[::-1].copy()
        # Deterministic DDIM updates after a random starting point.
        for j, t in enumerate(indexes):
            a = self.abar[t]
            pred = self.net(x, torch.full((len(x),), float(t)/self.steps, device=x.device), condition)
            clean = ((x-(1-a).sqrt()*pred)/a.sqrt()).clamp(-8, 8)
            aprev = self.abar[indexes[j+1]] if j+1 < len(indexes) else torch.tensor(1., device=x.device)
            x = aprev.sqrt()*clean + (1-aprev).sqrt()*pred
        return x.clamp(-8, 8)

    @torch.no_grad()
    def membership_score(self, x, condition):
        losses = []
        for frac in [.1, .3, .6, .9]:
            t = min(int(frac*self.steps), self.steps-1)
            noise = torch.randn_like(x)
            a = self.abar[t]
            pred = self.net(a.sqrt()*x+(1-a).sqrt()*noise, torch.full((len(x),), t/self.steps, device=x.device), condition)
            losses.append((noise-pred).square().flatten(1).mean(1))
        return -torch.stack(losses).mean(0)


class VAE(nn.Module):
    def __init__(self, shape, conditions, width=32, latent=32):
        super().__init__()
        self.shape, self.conditions = tuple(shape), conditions
        pc = shape[0]*shape[1]
        self.encoder = nn.Sequential(nn.Conv1d(pc, width, 7, stride=2, padding=3), nn.SiLU(),
                                     nn.Conv1d(width, width, 5, stride=2, padding=2), nn.SiLU(), nn.AdaptiveAvgPool1d(8), nn.Flatten())
        self.statistics = nn.Linear(width*8, latent*2)
        self.embedding = nn.Embedding(conditions, latent)
        self.fc = nn.Linear(latent, width*shape[-1]//4)
        self.decoder = nn.Sequential(nn.ConvTranspose1d(width, width, 4, 2, 1), nn.SiLU(),
                                     nn.ConvTranspose1d(width, pc, 4, 2, 1))
        self.width, self.latent = width, latent

    def encode(self, x):
        return self.statistics(self.encoder(x.flatten(1, 2))).chunk(2, -1)

    def decode(self, z, condition):
        return self.decoder(self.fc(z+self.embedding(condition)).reshape(len(z), self.width, self.shape[-1]//4)).reshape((len(z),)+self.shape)

    def loss(self, x, condition):
        mu, lv = self.encode(x)
        lv = lv.clamp(-12, 8)
        reconstruction = self.decode(mu+torch.randn_like(mu)*(lv*.5).exp(), condition)
        kl = -.5*(1+lv-mu.square()-lv.exp()).mean(-1)
        return (x-reconstruction).square().flatten(1).mean(1)+.001*kl

    @torch.no_grad()
    def sample(self, condition, **kwargs):
        return self.decode(torch.randn(len(condition), self.latent, device=condition.device), condition).clamp(-8, 8)

    @torch.no_grad()
    def membership_score(self, x, condition):
        mu, _ = self.encode(x)
        return -(self.decode(mu, condition)-x).square().flatten(1).mean(1)


METHODS = {
    "independent_ddpm": {"independent": True},
    "joint_ddpm": {},
    "joint_psd_ddpm": {"psd_weight": .05},
    "response_ddpm": {"psd_weight": .05, "response_weight": .25},
    "response_no_psd": {"response_weight": .25},
    "response_independent": {"independent": True, "psd_weight": .05, "response_weight": .25},
    "response_unpaired": {"psd_weight": .05, "response_weight": .25},
}


def make_model(name, shape, conditions, **kwargs):
    if name == "vae":
        return VAE(shape, conditions, width=kwargs.get("width", 32))
    return Diffusion(shape, conditions, **kwargs, **METHODS[name])
