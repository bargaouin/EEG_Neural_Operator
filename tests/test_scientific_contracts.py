from pathlib import Path

import numpy as np
import pytest
import torch
from opacus.accountants import RDPAccountant
from scipy.io import savemat

from eeg_response.common import Cohort, participant_split
from eeg_response.ingest import CHANNELS, event_starts, fixture, normalize_and_window, read_eeglab, sam_identity
from eeg_response.models import make_model, physiology_losses
from eeg_response.privacy import clipped_sum, noise_for_budget, private_generator, private_step
from eeg_response.sources import safe_relative


def test_participant_splits_keep_all_sessions_together(tmp_path):
    c = fixture(tmp_path/"x.npz", n=15)
    mapping, ix = participant_split(c, 1, 5, 11)
    assert set(mapping["train"]).isdisjoint(mapping["test"])
    assert set(mapping["validation"]).isdisjoint(mapping["test"])
    for person in np.unique(c.participant):
        assert sum(person in mapping[k] for k in mapping) == 1
    assert sum(map(len, ix.values())) == len(c.x)
    assert Cohort.load(tmp_path/"x.npz").meta["origin"] == "synthetic_fixture"


def test_quality_scaling_preserves_phase_amplitude_ratio():
    t = np.arange(512)/128
    baseline = np.tile(np.sin(2*np.pi*10*t), (8, 1))
    windows, rejected = normalize_and_window([baseline, baseline*2], 128, max_windows=2)
    assert not rejected
    np.testing.assert_allclose(np.asarray(windows)[:, 1], np.asarray(windows)[:, 0]*2)
    with pytest.raises(ValueError, match="baseline"):
        normalize_and_window([baseline*0, baseline], 128)


def test_joint_response_detects_broken_pairing_with_identical_marginals():
    t = torch.arange(256)/128
    base = torch.sin(2*torch.pi*10*t)[None, None].repeat(2, 8, 1)
    base[1] *= 2
    real = torch.stack([base, base*2], 1)
    broken = real.clone(); broken[:, 0] = broken[[1, 0], 0]
    assert torch.equal(real[:, 0].sort(dim=0).values, broken[:, 0].sort(dim=0).values)
    _, matching = physiology_losses(real, real)
    _, bad = physiology_losses(broken, real)
    assert matching.max() == 0 and bad.min() > .1


def test_markers_require_one_defensible_chain():
    fs = 2
    marker = np.zeros(31*60*fs)
    starts = (np.asarray([60, 420, 780, 1140, 1500])*fs).astype(int)
    marker[starts] = 1
    found, rule = event_starts(marker, fs)
    np.testing.assert_array_equal(found, starts)
    marker[starts[2]] = 0
    with pytest.raises(ValueError, match="Ambiguous"):
        event_starts(marker, fs)
    reviewed, _ = event_starts(marker, fs, starts.tolist())
    np.testing.assert_array_equal(reviewed, starts)


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../../b", "C:/windows", "..\\escape"])
def test_archive_traversal_rejected(name):
    with pytest.raises(ValueError):
        safe_relative(name)


def test_native_sam40_matrix_uses_actual_coordinate_map(tmp_path):
    raw = tmp_path/"Data"/"raw_data"; raw.mkdir(parents=True)
    labels = CHANNELS+[f"OTHER{i}" for i in range(24)]
    (raw.parent/"Coordinates.locs").write_text("\n".join(f"{i+1} 0 0 {name}" for i, name in enumerate(labels)))
    path = raw/"Arithmetic_sub_7_trial2.mat"
    x = np.random.default_rng(3).normal(size=(32, 3200))
    savemat(path, {"Data": x})
    actual, fs = read_eeglab(path)
    np.testing.assert_array_equal(actual, x[:8]); assert fs == 128
    assert sam_identity(path) == ("sam40:07", 2, "arithmetic")
    with pytest.raises(ValueError):
        sam_identity(Path("Arithmetic_7.mat"))


def test_clipping_bounds_one_person_not_individual_windows():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.zero_()
    # Large and repeated examples are averaged inside one person's loss, then clipped once.
    loss = (model(torch.tensor([[100.], [100.]]))-1).square().mean()
    _, gradients, norms = clipped_sum(model, [loss], .5)
    assert norms[0] > .5
    assert torch.linalg.vector_norm(torch.cat([g.flatten() for g in gradients])) <= .500001


def test_empty_poisson_batch_still_adds_noise():
    model = torch.nn.Linear(1, 1, bias=False)
    before = model.weight.detach().clone()
    private_step(model, torch.optim.SGD(model.parameters(), lr=.1), [], 1., 2., 4., private_generator())
    assert not torch.equal(before, model.weight)


def test_budget_calibration_and_composition():
    sigma = noise_for_budget(8., 1e-5, .2, 10)
    accountant = RDPAccountant()
    for _ in range(10): accountant.step(noise_multiplier=sigma, sample_rate=.2)
    first = accountant.get_epsilon(1e-5)
    assert first <= 8.01
    for _ in range(10): accountant.step(noise_multiplier=sigma, sample_rate=.2)
    assert accountant.get_epsilon(1e-5) > first


@pytest.mark.parametrize("name", ["vae", "independent_ddpm", "joint_ddpm", "joint_psd_ddpm", "response_ddpm", "response_no_psd", "response_independent", "response_unpaired"])
def test_generators_have_finite_gradients_and_valid_samples(name):
    torch.set_num_threads(1)
    model = make_model(name, (3, 8, 256), 2, steps=8, width=8)
    x = torch.randn(2, 3, 8, 256)*.3
    c = torch.tensor([0, 1])
    loss = model.loss(x, c).mean(); loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    generated = model.sample(c, sample_steps=4)
    assert generated.shape == x.shape and torch.isfinite(generated).all()
