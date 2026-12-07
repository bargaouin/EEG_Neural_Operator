from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def hampel(x):
    local = F.pad(x, (3, 3), mode="reflect").unfold(-1, 7, 1).median(-1).values
    center = x.median(-1, keepdim=True).values
    sigma = 1.4826 * (x - center).abs().median(-1, keepdim=True).values + 1e-4
    return torch.where((x - local).abs() > 3 * sigma, local, x)


class SpectralConv(nn.Module):
    """Learned channel-mixing integral kernel parameterized in Fourier space."""
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(width, width, modes, dtype=torch.cfloat) / math.sqrt(width * modes))

    def forward(self, x):
        ft = torch.fft.rfft(x, dim=-1, norm="ortho")
        k = min(self.modes, ft.shape[-1])
        out = torch.zeros_like(ft)
        out[..., :k] = torch.einsum("bik,iok->bok", ft[..., :k], self.weight[..., :k])
        return torch.fft.irfft(out, n=x.shape[-1], dim=-1, norm="ortho")


class OperatorDenoiser(nn.Module):
    def __init__(self, scale, width=16, modes=64, layers=3, spectral=True, robust=True, residual=True):
        super().__init__()
        self.robust, self.residual = robust, residual
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32)[None, :, None])
        channels = len(scale)
        self.lift = nn.Conv1d(channels, width, 1)
        self.local = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.spectral = nn.ModuleList([SpectralConv(width, modes) for _ in range(layers)]) if spectral else None
        self.head = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, channels, 1))
        if residual:
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, y):
        z = y / self.scale
        if self.robust:
            z = hampel(z)
        h = self.lift(z)
        for i, local in enumerate(self.local):
            update = local(h)
            if self.spectral is not None:
                update = update + self.spectral[i](h)
            h = (h + F.gelu(update)) / math.sqrt(2)
        prediction = self.head(h)
        if self.residual:
            prediction = prediction + z
        return prediction * self.scale


class ConvDenoiser(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32)[None, :, None])
        channels = len(scale)
        self.net = nn.Sequential(nn.Conv1d(channels, 48, 7, padding=3), nn.GELU(),
            nn.Conv1d(48, 48, 7, padding=3), nn.GELU(), nn.Conv1d(48, 48, 7, padding=3), nn.GELU(),
            nn.Conv1d(48, channels, 7, padding=3))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, y):
        z = y / self.scale
        return (z + self.net(z)) * self.scale


METHODS = ["fno", "fno_no_spectral", "fno_no_robust", "fno_no_residual", "fno_no_spectral_loss", "cnn"]


def make_model(method, scale, config):
    if method == "cnn":
        return ConvDenoiser(scale)
    if method not in METHODS:
        raise ValueError(method)
    return OperatorDenoiser(scale, width=config["width"], modes=config["modes"], layers=config["layers"],
                           spectral=method != "fno_no_spectral", robust=method != "fno_no_robust", residual=method != "fno_no_residual")


def loss_terms(prediction, reference):
    power = reference.square().mean((1, 2)).clamp_min(1e-6)
    nmse = ((prediction - reference).square().mean((1, 2)) / power).mean()
    window = torch.hann_window(reference.shape[-1], device=reference.device)
    a = torch.fft.rfft(prediction * window, norm="ortho").abs()
    b = torch.fft.rfft(reference * window, norm="ortho").abs()
    spectral = (torch.log1p(a) - torch.log1p(b)).abs().mean()
    return nmse, spectral


def parameter_count(model):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())


@torch.no_grad()
def predict(model, x, device, batch=128):
    model.eval()
    return np.concatenate([model(torch.as_tensor(x[start:start+batch], device=device)).cpu().numpy()
                           for start in range(0, len(x), batch)])
