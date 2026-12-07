from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .models import log_bands


def features(x):
    with torch.no_grad():
        return log_bands(torch.as_tensor(x)).numpy()


def participant_weights(ids):
    unique, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return 1./(len(unique)*counts[inverse])


def phase_dataset(x, ids):
    n, p, c, t = x.shape
    return x.reshape(n*p, c, t), np.tile(np.arange(p), n), np.repeat(ids, p)


def score_predictions(y, probability, ids, bootstrap=200, seed=0):
    predictions = probability.argmax(-1)
    weights = participant_weights(ids)
    def point(selection):
        return float(np.mean([balanced_accuracy_score(y[ids == who], predictions[ids == who]) for who in selection]))
    unique = np.unique(ids)
    rng = np.random.default_rng(seed)
    estimates = [point(rng.choice(unique, len(unique), replace=True)) for _ in range(bootstrap)]
    confidence = probability.max(-1)
    correct = predictions == y
    ece = 0.
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (confidence >= lo) & ((confidence < hi) if hi < 1 else (confidence <= hi))
        if mask.any():
            ece += weights[mask].sum()*abs(np.average(correct[mask], weights=weights[mask])-np.average(confidence[mask], weights=weights[mask]))
    return {"participant_mean_balanced_accuracy": point(unique),
            "per_participant_balanced_accuracy": {str(who): float(balanced_accuracy_score(y[ids == who], predictions[ids == who])) for who in unique},
            "balanced_accuracy_95ci": np.quantile(estimates, [.025, .975]).tolist() if estimates else None,
            "weighted_macro_f1": float(f1_score(y, predictions, average="macro", sample_weight=weights)),
            "nll": float(np.average(-np.log(probability[np.arange(len(y)), y].clip(1e-8)), weights=weights)),
            "brier": float(np.average(((probability-np.eye(probability.shape[1])[y])**2).sum(-1), weights=weights)),
            "ece": float(ece), "participants": len(unique), "inferential_unit": "participant"}


def covariance_features(x):
    values = []
    i, j = np.triu_indices(x.shape[1])
    for example in x:
        cov = np.cov(example)
        cov = cov*.9 + np.eye(len(cov))*(np.trace(cov)/len(cov)*.1+1e-6)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        logarithm = (eigenvectors*np.log(eigenvalues.clip(1e-12)))@eigenvectors.T
        values.append(logarithm[i, j])
    return np.asarray(values)


def logistic_fit(train_x, train_y, train_ids, val_x, val_y, val_ids, transform="psd", c=None):
    featurize = (lambda x: features(x).reshape(len(x), -1)) if transform == "psd" else covariance_features
    tx, vx = featurize(train_x), featurize(val_x)
    best, best_score, best_c = None, -np.inf, None
    for regularization in ([c] if c is not None else [.01, .1, 1., 10.]):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=regularization, max_iter=300))
        weights = participant_weights(train_ids)*len(train_ids)
        model.fit(tx, train_y, logisticregression__sample_weight=weights)
        pred = model.predict(vx)
        value = np.mean([balanced_accuracy_score(val_y[val_ids == p], pred[val_ids == p]) for p in np.unique(val_ids)])
        if value > best_score:
            best, best_score, best_c = model, value, regularization
    return best, featurize, best_c


class SmallEEGNet(nn.Module):
    """EEGNet-style temporal/depthwise/separable CNN, without batch normalization.

    This is a compact reference implementation, not a claim of exact official EEGNet reproduction.
    """
    def __init__(self, channels, classes):
        super().__init__()
        self.network = nn.Sequential(nn.Conv2d(1, 8, (1, 33), padding=(0, 16), bias=False),
            nn.Conv2d(8, 16, (channels, 1), groups=8, bias=False), nn.ELU(), nn.AvgPool2d((1, 4)),
            nn.Conv2d(16, 16, (1, 17), padding=(0, 8), groups=16), nn.Conv2d(16, 16, 1), nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 8)), nn.Flatten(), nn.Linear(128, classes))

    def forward(self, x):
        return self.network(x[:, None])


def neural_reference(train, validation, test, steps, seed, device, bootstrap):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tx, ty, ti = train; vx, vy, vi = validation; ex, ey, ei = test
    model = SmallEEGNet(tx.shape[1], len(np.unique(ty))).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    weights = participant_weights(ti)
    best, state = -np.inf, None
    for step in range(steps):
        indexes = rng.choice(len(tx), min(32, len(tx)), p=weights, replace=True)
        loss = nn.functional.cross_entropy(model(torch.as_tensor(tx[indexes], device=device)), torch.as_tensor(ty[indexes], device=device))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if step == steps-1 or (step+1) % max(1, steps//5) == 0:
            with torch.no_grad():
                pred = batched_probability(model, vx, device).argmax(-1)
            score = np.mean([balanced_accuracy_score(vy[vi == p], pred[vi == p]) for p in np.unique(vi)])
            if score > best:
                best, state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return score_predictions(ey, batched_probability(model, ex, device), ei, bootstrap, seed)


@torch.no_grad()
def batched_probability(model, x, device):
    return np.concatenate([model(torch.as_tensor(x[i:i+64], device=device)).softmax(-1).cpu().numpy() for i in range(0, len(x), 64)])


def utility(cohort, indexes, synthetic, classifier_steps=100, seed=0, device="cpu", bootstrap=200):
    phase = {k: phase_dataset(cohort.x[v], cohort.participant[v]) for k, v in indexes.items()}
    tx, ty, ti = phase["train"]; vx, vy, vi = phase["validation"]; ex, ey, ei = phase["test"]
    result = {}
    psd, transform, c = logistic_fit(tx, ty, ti, vx, vy, vi)
    result["real_only_psd_logreg"] = score_predictions(ey, psd.predict_proba(transform(ex)), ei, bootstrap, seed)
    geometry, geofn, _ = logistic_fit(tx, ty, ti, vx, vy, vi, transform="covariance")
    result["real_only_log_euclidean_covariance"] = score_predictions(ey, geometry.predict_proba(geofn(ex)), ei, bootstrap, seed)
    if classifier_steps:
        result["real_only_eegnet_style"] = neural_reference(phase["train"], phase["validation"], phase["test"], classifier_steps, seed, device, bootstrap)
    sx, sy, si = phase_dataset(synthetic, np.asarray([f"synthetic:{i}" for i in range(len(synthetic))]))
    synthetic_model, synth_fn, _ = logistic_fit(sx, sy, si, vx, vy, vi, c=c)
    result["synthetic_only_psd_logreg"] = score_predictions(ey, synthetic_model.predict_proba(synth_fn(ex)), ei, bootstrap, seed)
    # Give the real and synthetic pools equal total training weight, regardless of their window counts.
    mix_x, mix_y = np.concatenate([tx, sx]), np.concatenate([ty, sy])
    mix = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=300))
    weights = np.r_[participant_weights(ti)*.5, participant_weights(si)*.5]*len(mix_x)
    mix.fit(transform(mix_x), mix_y, logisticregression__sample_weight=weights)
    result["real_plus_synthetic_psd_logreg"] = score_predictions(ey, mix.predict_proba(transform(ex)), ei, bootstrap, seed)
    # Cheap ordinary augmentation comparator: amplitude scaling + independent Gaussian sensor noise.
    rng = np.random.default_rng(seed)
    ordinary = tx*rng.uniform(.8, 1.2, (len(tx), 1, 1)) + rng.normal(0, .03, tx.shape)
    baseline = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=300))
    baseline.fit(transform(np.concatenate([tx, ordinary])), np.r_[ty, ty],
                 logisticregression__sample_weight=np.tile(participant_weights(ti)*len(ti), 2))
    result["real_plus_ordinary_augmentation"] = score_predictions(ey, baseline.predict_proba(transform(ex)), ei, bootstrap, seed)
    result["validation_selected_C"] = c
    return result


def heldout_features(x):
    cov = np.einsum("npct,npdt->npcd", x, x)/x.shape[-1]
    norm = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1).clip(1e-10))
    correlation = cov/(norm[..., :, None]*norm[..., None, :])
    i, j = np.triu_indices(x.shape[2], 1)
    corr = correlation[..., i, j]
    mobility = np.sqrt(np.var(np.diff(x, axis=-1), axis=-1)/(np.var(x, axis=-1)+1e-8))
    return np.concatenate([corr, mobility], -1)


def fidelity(real, synthetic, real_ids, bootstrap=200, seed=0):
    r, s = features(real), features(synthetic)
    rd, sd = r[:, 1:]-r[:, :1], s[:, 1:]-s[:, :1]
    # Primary endpoint: participant-balanced local alpha-response distributions, not unpaired waveform MSE.
    alpha_r, alpha_s = rd[..., 1].reshape(len(r), -1), sd[..., 1].reshape(len(s), -1)
    hr, hs = heldout_features(real), heldout_features(synthetic)
    hr, hs = (hr[:, 1:]-hr[:, :1]).reshape(len(r), -1), (hs[:, 1:]-hs[:, :1]).reshape(len(s), -1)
    def w1(a, b, ids):
        weights = participant_weights(ids)
        return float(np.mean([wasserstein_distance(a[:, j], b[:, j], u_weights=weights) for j in range(a.shape[1])]))
    estimate = w1(alpha_r, alpha_s, real_ids)
    rng = np.random.default_rng(seed)
    unique = np.unique(real_ids)
    values = []
    for _ in range(bootstrap):
        chosen = rng.choice(unique, len(unique), replace=True)
        ix = np.concatenate([np.flatnonzero(real_ids == p) for p in chosen])
        # Distinct repeated bootstrap clusters retain multiplicity in weighting.
        boot_ids = np.concatenate([np.repeat(str(j), np.sum(real_ids == p)) for j, p in enumerate(chosen)])
        values.append(w1(alpha_r[ix], alpha_s, boot_ids))
    return {"alpha_response_w1": estimate,
            "alpha_response_w1_95ci": np.quantile(values, [.025, .975]).tolist() if values else None,
            "all_band_response_w1": w1(rd.reshape(len(r), -1), sd.reshape(len(s), -1), real_ids),
            "heldout_correlation_mobility_response_w1": w1(hr, hs, real_ids),
            "marginal_log_band_w1": w1(r.reshape(len(r), -1), s.reshape(len(s), -1), real_ids),
            "target": "participant-balanced distribution of local paired-phase responses",
            "uncertainty": "participant cluster bootstrap, conditional on fitted generator and fixed synthetic draws"}


def membership_audit(train_scores, train_ids, test_scores, test_ids):
    # One score per real participant prevents thousands of dependent windows from inflating attack evidence.
    members = [np.mean(train_scores[train_ids == p]) for p in np.unique(train_ids)]
    nonmembers = [np.mean(test_scores[test_ids == p]) for p in np.unique(test_ids)]
    y = np.r_[np.ones(len(members)), np.zeros(len(nonmembers))]
    score = np.r_[members, nonmembers]
    fpr, tpr, _ = roc_curve(y, score)
    return {"attack": "white_box_generator_loss_membership", "auc": float(roc_auc_score(y, score)),
            "tpr_at_observed_fpr_le_0_1": float(tpr[fpr <= .1].max()),
            "members": len(members), "nonmembers": len(nonmembers),
            "minimum_nonzero_fpr": 1/len(nonmembers),
            "limitation": "Small participant counts cannot resolve security-relevant low-FPR rates; this is one attack, not proof of privacy"}


def nearest_neighbor_audit(train, test, synthetic):
    # Fixed physiological summaries, never a claim of raw-waveform reconstruction immunity.
    a, b, c = [features(x).reshape(len(x), -1) for x in [train, test, synthetic]]
    ds_train = cdist(c, a).min(-1)
    ds_test = cdist(c, b).min(-1)
    return {"median_synthetic_distance_to_train": float(np.median(ds_train)),
            "median_synthetic_distance_to_test": float(np.median(ds_test)),
            "fraction_closer_to_train": float(np.mean(ds_train < ds_test)),
            "distance": "Euclidean fixed log-band features; descriptive only"}
