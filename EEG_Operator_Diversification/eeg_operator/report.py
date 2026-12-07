from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from .data import write_json

LABELS = {"identity": "Noisy input", "zero": "Zero predictor", "moving_average": "Moving average",
          "bandpass": "Bandpass 1-40 Hz", "wiener": "Wiener", "hampel_wiener": "Hampel + Wiener",
          "cnn": "Residual CNN", "fno": "Residual FNO",
          "fno_no_spectral": "FNO: no Fourier branch", "fno_no_robust": "FNO: no robust frontend",
          "fno_no_residual": "FNO: no output residual", "fno_no_spectral_loss": "FNO: no spectral loss"}
ORDER = ["identity", "zero", "moving_average", "bandpass", "wiener", "hampel_wiener", "cnn",
         "fno", "fno_no_spectral", "fno_no_robust", "fno_no_residual", "fno_no_spectral_loss"]
MEASURES = ["nmse", "snr_improvement_db", "correlation", "log_band_error"]


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)


def summarize(folder):
    with (folder / "participant_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in MEASURES + ["snr_db", "inference_seconds_per_example", "parameters"]:
            row[key] = float(row[key])
    methods = [method for method in ORDER if any(row["method"] == method for row in rows)]
    persons = sorted({r["participant"] for r in rows})
    draws = np.random.default_rng(20261130).integers(len(persons), size=(10000, len(persons)))
    participant = {}
    aggregate, comparisons, by_condition = [], [], []
    for method in methods:
        per = {}
        selected = [r for r in rows if r["method"] == method]
        for person in persons:
            rr = [r for r in selected if r["participant"] == person]
            per[person] = {m: float(np.mean([r[m] for r in rr])) for m in MEASURES}
        participant[method] = per
        item = {"method": method, "label": LABELS[method], "participants": len(persons),
                "training_seeds": len({r["seed"] for r in selected}) if method.startswith("fno") or method == "cnn" else 0,
                "parameters_real": int(selected[0]["parameters"]),
                "inference_ms_per_example": 1000 * float(np.mean([r["inference_seconds_per_example"] for r in selected]))}
        for metric in MEASURES:
            values = np.asarray([per[p][metric] for p in persons])
            lower, upper = np.quantile(values[draws].mean(-1), [.025, .975])
            item.update({metric: float(values.mean()), metric + "_ci_low": float(lower), metric + "_ci_high": float(upper)})
        aggregate.append(item)
        for kind in ["gaussian", "impulsive", "drift"]:
            for snr in [0., 5., 10.]:
                values = np.asarray([np.mean([r["nmse"] for r in selected if r["participant"] == p and r["kind"] == kind and r["snr_db"] == snr]) for p in persons])
                low, high = np.quantile(values[draws].mean(-1), [.025, .975])
                by_condition.append({"method": method, "kind": kind, "snr_db": snr, "nmse": float(values.mean()),
                                     "ci_low": float(low), "ci_high": float(high)})
    if "fno" in participant:
        for method in methods:
            if method == "fno":
                continue
            a = np.asarray([participant["fno"][p]["nmse"] for p in persons])
            b = np.asarray([participant[method][p]["nmse"] for p in persons])
            delta = a - b
            low, high = np.quantile(delta[draws].mean(-1), [.025, .975])
            comparisons.append({"comparator": method, "fno_minus_comparator_nmse": float(delta.mean()),
                                "conditional_95ci_low": float(low), "conditional_95ci_high": float(high),
                                "relative_nmse_reduction_percent": 100 * float(1 - a.mean() / b.mean()),
                                "participants_favoring_fno": int(np.sum(delta < 0)), "participants": len(persons),
                                "interpretation": "Paired participant bootstrap, 10,000 draws; fixed models/views; exploratory, unadjusted"})
    summary = {"aggregate": aggregate, "comparisons": comparisons, "by_condition": by_condition,
               "participant_seed_averages": participant, "bootstrap_draws": 10000, "bootstrap_seed": 20261130}
    write_json(folder / "summary.json", summary)
    write_csv(folder / "summary.csv", aggregate)
    write_csv(folder / "paired_comparisons.csv", comparisons)
    write_csv(folder / "by_condition.csv", by_condition)
    return summary


def figures(folder, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    out = folder / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.facecolor": "white", "axes.titleweight": "bold"})
    color = {"fno": "#b91c45", "cnn": "#9a6700", "hampel_wiener": "#0f766e", "wiener": "#2f6f9f",
             "identity": "#64748b", "bandpass": "#8159a2"}
    def save(fig, name):
        fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
        fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
    ag = {r["method"]: r for r in summary["aggregate"]}
    kept = [m for m in ["identity", "moving_average", "bandpass", "wiener", "hampel_wiener", "cnn", "fno"] if m in ag]
    fig, ax = plt.subplots(figsize=(6.7, 3.7))
    for y, method in enumerate(kept):
        r = ag[method]
        ax.barh(y, r["nmse"], color=color.get(method, "#8da2b1"), height=.62)
        ax.errorbar(r["nmse"], y, xerr=[[max(0, r["nmse"] - r["nmse_ci_low"])], [max(0, r["nmse_ci_high"] - r["nmse"])]],
                    color="#253747", capsize=3, linewidth=1)
        ax.text(r["nmse_ci_high"] + .006, y, f'{r["nmse"]:.3f}', va="center", fontsize=9)
    ax.set_yticks(range(len(kept)), [LABELS[m] for m in kept]); ax.invert_yaxis()
    ax.set_xlabel("Participant-mean normalized MSE (lower is better)")
    ax.set_title("Controlled corruption removal on held-out participants", loc="left", pad=14)
    ax.set_xlim(0, max(ag[m]["nmse_ci_high"] for m in kept) * 1.16)
    ax.xaxis.grid(alpha=.16); ax.set_axisbelow(True)
    fig.text(.02, .015, "Intervals: participant bootstrap, fixed models and corruption views. Zero predictor NMSE = 1.", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1)); save(fig, "figure_1_main_results")

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.85), sharey=True)
    for ax, kind in zip(axes, ["gaussian", "impulsive", "drift"]):
        for method in ["identity", "wiener", "hampel_wiener", "cnn", "fno"]:
            rr = sorted([r for r in summary["by_condition"] if r["method"] == method and r["kind"] == kind], key=lambda r: r["snr_db"])
            if not rr:
                continue
            xx = [r["snr_db"] for r in rr]
            ax.plot(xx, [r["nmse"] for r in rr], "o-", label=LABELS[method], color=color[method], ms=3)
            ax.fill_between(xx, [r["ci_low"] for r in rr], [r["ci_high"] for r in rr], color=color[method], alpha=.08)
        ax.set_title(kind.capitalize()); ax.set_xlabel("Input SNR (dB)"); ax.set_xticks([0, 5, 10]); ax.grid(alpha=.15)
    axes[0].set_ylabel("Normalized MSE")
    axes[-1].legend(fontsize=7, loc="upper right", frameon=False)
    fig.suptitle("Performance across corruption types and severities", x=.07, ha="left", weight="bold")
    fig.tight_layout(); save(fig, "figure_2_noise_robustness")

    kept = [m for m in ["fno", "fno_no_spectral", "fno_no_robust", "fno_no_residual", "fno_no_spectral_loss"] if m in ag]
    fig, ax = plt.subplots(figsize=(6.7, 3.1))
    for y, method in enumerate(kept):
        r = ag[method]
        ax.barh(y, r["nmse"], height=.6, color="#b91c45" if method == "fno" else "#537d95")
        ax.errorbar(r["nmse"], y, xerr=[[max(0, r["nmse"]-r["nmse_ci_low"])], [max(0, r["nmse_ci_high"]-r["nmse"])]], fmt="none", capsize=3, color="#253747")
        ax.text(r["nmse_ci_high"]+.003, y, f'{r["nmse"]:.3f}', va="center", fontsize=8)
    ax.set_yticks(range(len(kept)), [LABELS[m] for m in kept]); ax.invert_yaxis()
    ax.set_xlim(0, max(ag[m]["nmse_ci_high"] for m in kept)*1.22)
    ax.set_xlabel("Participant-mean normalized MSE (lower is better)")
    ax.set_title("Component ablations at the same training budget", loc="left", pad=12)
    ax.xaxis.grid(alpha=.15); ax.set_axisbelow(True); fig.tight_layout(); save(fig, "figure_3_component_ablations")

    with np.load(folder / "fixed_example.npz", allow_pickle=False) as z:
        example = {k: z[k] for k in z.files}
    time = np.arange(256) / 128
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.3))
    for method, label, col, alpha in [("noisy", "Noisy input", "#9ba9b4", .7), ("hampel_wiener", "Hampel + Wiener", "#0f766e", .8),
                                       ("reference", "Observed reference", "#172b3a", 1), ("fno", "Residual FNO", "#b91c45", 1)]:
        if method not in example:
            continue
        axes[0].plot(time, example[method][0], color=col, alpha=alpha, label=label, lw=1)
        psd = abs(np.fft.rfft(example[method] * np.hanning(257)[:-1], axis=-1)) ** 2 / 96
        axes[1].plot(np.fft.rfftfreq(256, 1 / 128), 10*np.log10(psd.mean(0)+1e-8), color=col, alpha=alpha, label=label, lw=1)
    axes[0].set_ylabel("F3 amplitude\n(baseline-relative)"); axes[0].set_xlabel("Time (s)")
    axes[0].legend(fontsize=7, ncol=2, frameon=False, loc="upper right")
    axes[1].set_xlabel("Frequency (Hz)"); axes[1].set_ylabel("Mean-channel\nwindowed power (dB)"); axes[1].set_xlim(0, 60)
    axes[0].set_title("Preselected first held-out window: Gaussian corruption, 5 dB", loc="left", fontsize=9)
    for ax in axes:
        ax.grid(alpha=.15)
    fig.tight_layout(); save(fig, "figure_4_waveform_and_spectrum")

    training = json.loads((folder / "training_receipts.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for method in ["fno", "cnn", "fno_no_spectral", "fno_no_robust"]:
        rr = [r for r in training if r["method"] == method]
        if not rr:
            continue
        steps = [v["step"] for v in rr[0]["history"]]
        matrix = np.asarray([[v["validation_nmse"] for v in r["history"]] for r in rr])
        ax.plot(steps, matrix.mean(0), color=color.get(method), label=LABELS[method])
        ax.fill_between(steps, matrix.min(0), matrix.max(0), color=color.get(method), alpha=.08)
    ax.set_xlabel("Training update"); ax.set_ylabel("Validation normalized MSE")
    ax.set_title("Validation learning curves; shaded range across seeds", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False); ax.grid(alpha=.15); fig.tight_layout(); save(fig, "figure_5_learning_curves")

    fig, ax = plt.subplots(figsize=(8, 3.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
    def box(x, y, w, h, title, body, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=fill, edgecolor="#9aaebc", linewidth=.8))
        ax.text(x+w/2, y+h*.7, title, ha="center", va="center", weight="bold", fontsize=9)
        ax.text(x+w/2, y+h*.3, body, ha="center", va="center", fontsize=8)
    box(.2, 2.5, 2.1, 1.1, "Real SAM40 windows", "24 people\nDuplicates removed", "#edf3f7")
    box(2.8, 2.5, 2.0, 1.1, "Added corruption", "Gaussian / impulses\nLow-frequency drift", "#edf3f7")
    box(5.3, 2.5, 2.0, 1.1, "Residual FNO", "Robust frontend\nLearned Fourier layers", "#fbeaf0")
    box(7.8, 2.5, 2.0, 1.1, "Reconstruction", "Compare with\nobserved reference", "#edf3f7")
    for x1, x2 in [(2.3, 2.8), (4.8, 5.3), (7.3, 7.8)]:
        ax.add_patch(FancyArrowPatch((x1, 3.05), (x2, 3.05), arrowstyle="-|>", mutation_scale=12, color="#526a7d"))
    box(.7, .6, 2.5, 1.0, "Train: 12 participants", "Fit model and input scale", "#f4f7f9")
    box(3.8, .6, 2.5, 1.0, "Validate: 4 participants", "Select checkpoint only", "#f4f7f9")
    box(6.9, .6, 2.5, 1.0, "Test: 8 participants", "Fixed views shared by all methods", "#f4f7f9")
    ax.text(5, 2.05, "Observed reference + synthetic corruption: a controlled benchmark, not certified artifact-free EEG", ha="center", fontsize=8, color="#526a7d")
    fig.tight_layout(); save(fig, "figure_6_study_overview")
    return out


def documents(folder, summary):
    manifest = json.loads((folder / "run_manifest.json").read_text())
    completed = json.loads((folder / "completion.json").read_text())
    ag = {r["method"]: r for r in summary["aggregate"]}
    pair = {r["comparator"]: r for r in summary["comparisons"]}
    if "fno" not in ag:
        return
    fno, baseline = ag["fno"], ag["hampel_wiener"]
    difference = pair["hampel_wiener"]
    conditions = "validation-only development" if manifest["development"] else "held-out test"
    hw = manifest["environment"]
    rows = ["| Method | NMSE (lower) | Conditional 95% interval | SNR gain (dB) | Correlation | Log-band error |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in summary["aggregate"]:
        rows.append(f'| {r["label"]} | {r["nmse"]:.4f} | {r["nmse_ci_low"]:.4f} to {r["nmse_ci_high"]:.4f} | {r["snr_improvement_db"]:.2f} | {r["correlation"]:.3f} | {r["log_band_error"]:.3f} |')
    comparison_text = (f'The paired FNO-minus-Hampel/Wiener NMSE difference is {difference["fno_minus_comparator_nmse"]:.4f} '
                       f'(conditional 95% interval {difference["conditional_95ci_low"]:.4f} to {difference["conditional_95ci_high"]:.4f}); '
                       f'{difference["participants_favoring_fno"]}/{difference["participants"]} participants favor the FNO.')
    component_lines = []
    for name in ["fno_no_spectral", "fno_no_robust", "fno_no_residual", "fno_no_spectral_loss"]:
        if name in pair:
            p = pair[name]
            component_lines.append(f'- {LABELS[name]}: NMSE {ag[name]["nmse"]:.4f}; full-minus-ablation difference {p["fno_minus_comparator_nmse"]:+.4f}, conditional interval [{p["conditional_95ci_low"]:+.4f}, {p["conditional_95ci_high"]:+.4f}].')
    component_interpretation = ""
    component_pairs = [pair[k] for k in ["fno_no_spectral", "fno_no_robust", "fno_no_residual", "fno_no_spectral_loss"] if k in pair]
    if component_pairs:
        largest = max(component_pairs, key=lambda p: abs(p["fno_minus_comparator_nmse"]))
        component_interpretation = f'The largest mean component separation is the comparison with {LABELS[largest["comparator"]]}. '
    if "fno_no_residual" in pair:
        residual = pair["fno_no_residual"]
        if residual["conditional_95ci_low"] <= 0 <= residual["conditional_95ci_high"]:
            component_interpretation += "The output-residual comparison includes zero in its conditional interval, so a necessary contribution from that skip connection is not established. "
    if "fno_no_spectral_loss" in pair:
        spectral_delta = abs(pair["fno_no_spectral_loss"]["fno_minus_comparator_nmse"])
        component_interpretation += f'The spectral-loss comparison differs by only {spectral_delta:.5f} NMSE in absolute mean error; its practical magnitude should be considered alongside its interval.'
    if "cnn" in pair:
        p = pair["cnn"]
        cnn_text = f'The CNN reaches NMSE {ag["cnn"]["nmse"]:.4f}. FNO minus CNN is {p["fno_minus_comparator_nmse"]:+.4f}, with interval [{p["conditional_95ci_low"]:+.4f}, {p["conditional_95ci_high"]:+.4f}].'
    else:
        cnn_text = ""
    text = f'''# Small-data Fourier neural operators for controlled EEG corruption removal

Preliminary research homework - 30 November 2026

## Abstract

We evaluate a compact residual Fourier neural operator (FNO) for removing known added corruption from real SAM40 EEG. We use 864 unique two-second, eight-channel windows from 24 participants, split into 12 training, four validation, and eight test participants. Corruptions comprise Gaussian noise, impulses, and low-frequency drift/blink-like contamination at 0, 5, and 10 dB input SNR. The study compares six classical/naive predictors, a compact CNN, and four component ablations. On the {conditions} evaluation, the FNO obtains participant-mean normalized mean squared error (NMSE) {fno["nmse"]:.4f}, compared with {ag["identity"]["nmse"]:.4f} for noisy input and {baseline["nmse"]:.4f} for Hampel plus Wiener shrinkage. The relative reduction against the latter is {difference["relative_nmse_reduction_percent"]:.1f}%. The FNO's mean per-window SNR improvement is {fno["snr_improvement_db"]:.2f} dB. These results concern removal of constructed corruption relative to observed recordings, not certified clean EEG, stress diagnosis, PTSD, or privacy.

## Motivation and research question

This preliminary study isolates a supervised signal-reconstruction problem with known input-target pairs. The question is whether a small Fourier-domain operator can reduce reconstruction error with limited participant data, and which architectural components contribute. This is an empirical adaptation of an established method, not a claim of a novel operator or a general solution to neural signal modeling.

## Data and experimental protocol

The official SAM40 version-1 archive was downloaded from Figshare and checked against the publisher's size and MD5. Native MATLAB matrices contain 32 channels at 128 Hz. We retain F3, F4, F7, F8, P3, P4, P7, P8; filter 1-40 Hz and use the same baseline RMS for the paired relaxation/task recordings. Amplitudes are baseline-relative, not microvolts. After exact duplicate removal, 18 relaxation and 18 task windows per selected participant are retained using seed 1729. Each window contains 256 samples. The subset and source fingerprints, exact participant lists and selection details are in the data manifest.

The 24 selected participants are split before fitting. We use 432 training, 144 validation and 288 test reference windows. Each evaluation reference is observed under nine fixed corruption conditions; thus the test grid contains 2,592 views, but the inferential sample size remains eight participants. All methods receive the same corrupted views. The corruption generator uses reference power only to construct the requested SNR; the predictor receives neither the reference nor its SNR. Training uses fresh stochastic corruption, and model checkpoint selection uses validation only.

## Method and comparisons

The FNO maps a corrupted eight-channel function to a reconstructed function using learned Fourier channel-mixing kernels and pointwise paths. A fixed robust frontend replaces unusually large deviations from a seven-sample local median using an observation-based MAD threshold. Three width-16 Fourier blocks retain 64 modes; a learned correction is added to the frontend output. Input scale is fitted to training references. Training minimizes normalized waveform MSE plus 0.1 times the mean absolute log-amplitude spectral discrepancy. The architecture has {fno["parameters_real"]:,} real scalar parameters, counting real and imaginary kernel components separately.

Naive and classical comparisons comprise noisy input, zero output, a five-sample moving average, a fixed 1-40 Hz Fourier bandpass, supervised diagonal Wiener shrinkage, and robust frontend plus Wiener shrinkage. Wiener gains are fitted from training references and training-only corruptions. The CNN is a small residual convolutional comparator. Ablations remove the learned Fourier branch, robust frontend, output residual, or spectral loss. Parameter counts differ when a module is removed; they are reported and are not a perfectly capacity-matched causal study.

All final neural configurations use 800 updates, batch size 48, AdamW learning rate 0.001, weight decay 0.0001, and seeds 11, 29, 47. The same training batches/corruption random streams are reused across matched methods. A preceding one-seed 250-update development run evaluated validation only. The final protocol was locked before test evaluation and final fits started from scratch.

## Results

{chr(10).join(rows)}

{comparison_text} {cnn_text}

Metrics are first averaged over conditions and repeated seeds within each participant. Intervals use 10,000 participant bootstrap draws, conditional on the fitted models and fixed corruption views. They are exploratory, unadjusted intervals; they omit training-population and corruption-distribution uncertainty. Different seeds and windows do not count as independent participants. SNR improvement is averaged per window, so it is not the logarithm of the aggregate NMSE ratio.

## Component ablations

{chr(10).join(component_lines)}

{component_interpretation}

All ablations are included regardless of direction. A component is not established as necessary when its interval includes zero or its removal improves the primary endpoint. Spectral fidelity, waveform error, and reconstruction correlation should be read together rather than selecting the most favorable metric.

## Figures

1. `figure_1_main_results`: methods and conditional participant intervals for primary NMSE.
2. `figure_2_noise_robustness`: results by corruption type and input SNR.
3. `figure_3_component_ablations`: all components at the fixed training budget.
4. `figure_4_waveform_and_spectrum`: the preselected first evaluation window, Gaussian corruption, 5 dB; F3 waveform and mean-channel spectrum. The example is not selected for a favorable outcome.
5. `figure_5_learning_curves`: validation learning curves; bands show the range across seeds, not confidence intervals.
6. `figure_6_study_overview`: data, operator and participant separation.

Every figure is exported as a vector PDF and a 300-dpi PNG. Numerical tables and paired differences are also provided as CSV/JSON.

## Limitations and next steps

SAM40 is a healthy task/relaxation cohort. The preprocessed observed targets may retain artifacts; this benchmark establishes removal of added contamination only. The corruption family is constructed and known during training. Generalization to genuine physiological artifacts, unseen devices, other cohorts, and real-world noise remains untested. The eight-person test set is small, and the public cohort has been examined previously under a different task. This study provides a preliminary reconstruction result, not independent clinical confirmation.

The fixed band limit and synthetic corruption simplify the task. A more substantial study should add genuine paired artifact data or an independently labeled corruption dataset, additional participant splits, stronger denoisers, and validation on unseen noise families. The current model does not implement MixFlow or flow matching, has no DP accountant, and makes no formal privacy claim. A change of architecture alone would not establish novelty.

## Execution and reproducibility

All computations in this report are recorded as {hw["device"].upper()} execution with Python {hw["python"]}, PyTorch {hw["torch"]}, NumPy {hw["numpy"]}. Slurm job ID: {hw["slurm_job_id"] or "none (local execution)"}. Total recorded study wall time is {completed["elapsed_seconds"] / 60:.2f} minutes, including fits and evaluation. There are {completed["trained_models"]} final neural fits and {completed["baseline_methods"]} classical/naive predictors. The Athena scripts reproduce the experiment using the included subset and the existing environment. The actual recorded job ID and scheduler logs distinguish cluster execution from the included local run.

The package includes the frozen protocol, data manifest, model/source fingerprints, all training histories, scalar metrics, figures, model weights, and a submission-ready preliminary report. The repository can recreate the subset from the existing processed Athena SAM40 file or download the original publisher archive. The data-derived subset is distributed under the source CC BY 4.0 attribution; code is MIT licensed.

## References

1. Li et al. Fourier Neural Operator for Parametric Partial Differential Equations. ICLR 2021. https://arxiv.org/abs/2010.08895
2. BCI Lab GU, Ghosh et al. SAM40 dataset, version 1. Figshare. https://doi.org/10.6084/m9.figshare.14562090.v1
3. Nayal, Wewer and Lenssen. MixFlow: Mixed Source Distributions Improve Rectified Flows. ICLR 2026 DeLTa workshop. https://arxiv.org/abs/2604.09181 (related direction, not implemented).
'''
    (folder / "PRELIMINARY_REPORT.md").write_text(text)
    latex_document(folder, summary, manifest, completed, comparison_text, cnn_text)


def latex_document(folder, summary, manifest, completed, comparison_text, cnn_text):
    ag = {r["method"]: r for r in summary["aggregate"]}
    f, b = ag["fno"], ag["hampel_wiener"]
    p = next(r for r in summary["comparisons"] if r["comparator"] == "hampel_wiener")
    tablerows = "\n".join(LABELS[r["method"]].replace("FNO: no ", "FNO w/o ") + f' & {r["nmse"]:.4f} & {r["snr_improvement_db"]:.2f} & {r["correlation"]:.3f}'+r' \\' for r in summary["aggregate"])
    device = manifest["environment"]["device"].upper()
    template = r'''\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.7in]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,hyperref,microtype}
\setlength{\columnsep}{0.24in}
\title{Small-Data Fourier Neural Operators for Controlled EEG Corruption Removal:\\A Preliminary SAM40 Study}
\author{Nourchene Bargaoui\\Virginia Commonwealth University / ISG Tunis}
\date{Preliminary research homework --- 30 November 2026}
\begin{document}
\maketitle
\begin{abstract}
We evaluate a compact residual Fourier neural operator (FNO) for removing known added corruption from real SAM40 EEG. A subset of 864 unique two-second, eight-channel windows from 24 participants is split into 12 training, four validation and eight test participants. Gaussian noise, impulses, and low-frequency drift are evaluated at 0, 5 and 10 dB input SNR. We compare six classical/naive predictors, a residual CNN, and four component ablations across three training seeds. The FNO obtains participant-mean normalized MSE of @FNO@ versus @BASE@ for Hampel plus Wiener shrinkage, a @RED@\% relative reduction, and mean per-window SNR improvement of @SNR@ dB. The study concerns removal of constructed corruption relative to observed EEG, not certified artifact-free recovery or clinical diagnosis.
\end{abstract}
\section{Motivation}
Generative EEG synthesis introduces distributional and evaluation difficulties. A small reconstruction benchmark offers directly measurable input-target pairs and can test an operator architecture before pursuing harder generative objectives. We ask whether a compact FNO can improve reconstruction on unseen participants with limited training data. This is an application study of an established architecture~\cite{fno}; architectural reuse is not a novelty claim.
\section{Data and protocol}
We use official SAM40 version 1~\cite{sam40}, verified using the publisher checksum. Native recordings are filtered at 1--40 Hz and normalized by participant/trial baseline RMS. Eight channels (F3, F4, F7, F8, P3, P4, P7, P8) are retained at 128 Hz. The subset contains 36 unique windows per participant, balanced between relaxation and task phases, after exact duplicate removal. Participant IDs and window hashes are in the manifest.

Seed 1729 fixes 12 training, four validation and eight test participants before fitting. This gives 432, 144 and 288 reference windows. No reference or participant crosses splits. Gaussian, impulsive and drift/blink-like corruption is added at 0, 5 and 10 dB test SNR. All methods receive identical fixed evaluation views. The 2,592 corrupted test views remain dependent observations from eight participants. Reference power sets corruption scale only; neither reference EEG nor true SNR is available to the predictor.

The observed target may contain native artifacts. The task is recovery of that target after added corruption, not recovery of a certified clean physiological signal.
\section{Method}
Let $y$ be corrupted EEG and $s$ the per-channel RMS estimated from training references. A fixed robust frontend $H$ replaces extreme deviations from a seven-sample local median using a median-absolute-deviation threshold. With $z=H(y/s)$ and $h_0=Pz$, each block computes
\begin{equation}
h_{\ell+1}=\frac{h_\ell+\sigma(W_\ell h_\ell+\mathcal F^{-1}(R_\ell\mathcal F h_\ell))}{\sqrt{2}}.
\end{equation}
The reconstruction is $\hat x=s\odot(z+Qh_L)$. We use width 16, three blocks and 64 Fourier modes. The kernel mixes latent channels in Fourier space. The network contains @PARAM@ real scalar parameters, counting complex components separately.

Training minimizes per-example normalized waveform MSE plus 0.1 times an absolute log-amplitude spectral discrepancy with a Hann window. The normalization uses each reference's energy in the supervised loss, not as an inference input. AdamW runs for 800 updates, batch 48, learning rate $10^{-3}$ and weight decay $10^{-4}$. Initialization/corruption seeds are 11, 29 and 47. Checkpoints are selected by fixed validation NMSE, including initialization.

\begin{figure*}[t]
\centering\includegraphics[width=.95\textwidth]{figures/figure_6_study_overview.pdf}
\caption{The reconstruction study and fixed participant separation. Added corruption is known; observed EEG is not certified artifact-free.}
\end{figure*}

\section{Baselines and ablations}
We compare noisy identity, zero prediction, five-sample moving average, fixed Fourier bandpass, training-fitted diagonal Wiener shrinkage, and Hampel plus Wiener shrinkage. A residual CNN provides a learned comparator. Four ablations remove the learned Fourier branch, robust frontend, output residual or spectral loss. Training budgets are identical for neural models. Removed branches change parameter counts, limiting causal interpretation.

A one-seed 250-update development run used validation only. The final protocol was frozen before test evaluation. Final fits start from scratch, and no test-based checkpoint or hyperparameter selection is included.
\section{Results}
\begin{table}[t]
\centering\small
\caption{Participant-mean test performance. NMSE is lower-better; SNR gain and correlation are higher-better. Seeds and windows are averaged within participant.}
\begin{tabular}{lrrr}\toprule
Method & NMSE & SNR gain & Corr.\\\midrule
@TABLE@
\bottomrule\end{tabular}
\end{table}

@COMPARISON@ @CNN@
The FNO conditional NMSE interval is [@LOW@, @HIGH@]. Intervals use 10,000 paired participant-bootstrap draws and condition on fitted models and fixed corruption views. They are exploratory and unadjusted; they do not capture uncertainty from retraining on new participant populations. SNR gain is averaged per window, so it differs from a logarithm of aggregate NMSE ratios.

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/figure_1_main_results.pdf}
\caption{Primary normalized MSE with conditional participant-bootstrap intervals. Zero prediction has NMSE 1 and is omitted for readability.}
\end{figure}

\begin{figure*}[t]
\centering\includegraphics[width=.94\textwidth]{figures/figure_2_noise_robustness.pdf}
\caption{All three corruption types and input SNR levels. Shading shows conditional participant intervals; eight test participants are the inferential units.}
\end{figure*}

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/figure_3_component_ablations.pdf}
\caption{Component ablations at a fixed budget. All outcomes are retained. Removing a component need not worsen every metric.}
\end{figure}

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/figure_4_waveform_and_spectrum.pdf}
\caption{Preselected first test window with Gaussian corruption at 5 dB: F3 waveform and mean-channel power spectrum. It was not chosen for favorable performance.}
\end{figure}

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/figure_5_learning_curves.pdf}
\caption{Validation-only learning curves. Shaded ranges describe variation across seeds, not statistical confidence intervals.}
\end{figure}

The detailed CSV/JSON outputs include paired comparisons for every ablation. A component is not established as necessary if its removal improves the primary endpoint or its conditional interval includes zero. Parameter count, spectral fidelity and waveform error must be considered alongside aggregate reconstruction gains.
\section{Limitations}
The cohort is small and the corruption model is constructed. The reference can retain native artifacts; the band-limited preprocessing and known noise families simplify reconstruction. Generalization to genuine artifacts, different devices, unseen corruption families, or another cohort remains untested. Eight test participants provide only preliminary evidence. SAM40 was examined previously for another task; this is not independent-cohort confirmation.

This study does not implement MixFlow~\cite{mixflow}, flow matching, or differential privacy. It makes no PTSD, clinical, deployment or formal privacy claim. Next work should add an independent artifact dataset, stronger denoisers, more participant splits and unseen-corruption tests.
\section{Reproducibility}
The repository includes the verified-source manifest, fixed subset, frozen protocol, all @FITS@ neural fits, classical baselines, histories, metrics, source fingerprints, and vector figures. @EXECUTION@ The study wall time was @MINUTES@ minutes. An Athena Slurm runner reproduces the study from the included subset without another dataset download. Its actual job receipt and logs establish cluster execution.

\begin{thebibliography}{3}
\bibitem{fno} Z. Li et al. Fourier Neural Operator for Parametric Partial Differential Equations. ICLR, 2021. \url{https://arxiv.org/abs/2010.08895}.
\bibitem{sam40} BCI Lab GU, R. Ghosh et al. SAM40 dataset, version 1. Figshare. \url{https://doi.org/10.6084/m9.figshare.14562090.v1}.
\bibitem{mixflow} N. Nayal, C. Wewer and J. E. Lenssen. MixFlow: Mixed Source Distributions Improve Rectified Flows. ICLR DeLTa workshop, 2026. \url{https://arxiv.org/abs/2604.09181}.
\end{thebibliography}
\end{document}
'''
    replacements = {"@FNO@": f'{f["nmse"]:.4f}', "@BASE@": f'{b["nmse"]:.4f}', "@RED@": f'{p["relative_nmse_reduction_percent"]:.1f}',
                    "@SNR@": f'{f["snr_improvement_db"]:.2f}', "@PARAM@": f'{f["parameters_real"]:,}', "@TABLE@": tablerows,
                    "@COMPARISON@": comparison_text.replace("%", r"\%"), "@CNN@": cnn_text.replace("%", r"\%"),
                    "@LOW@": f'{f["nmse_ci_low"]:.4f}', "@HIGH@": f'{f["nmse_ci_high"]:.4f}', "@DEVICE@": device,
                    "@FITS@": str(completed["trained_models"]),
                    "@EXECUTION@": (f'This report records Slurm job {manifest["environment"]["slurm_job_id"]} with {device} execution.'
                                     if manifest["environment"].get("slurm_job_id") else f'This report records local {device} execution, not an Athena run.'),
                    "@MINUTES@": f'{completed["elapsed_seconds"]/60:.2f}'}
    for key, value in replacements.items():
        template = template.replace(key, value)
    paper = folder / "PRELIMINARY_PAPER.tex"
    paper.write_text(template)
    try:
        for _ in range(2):
            p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", paper.name], cwd=folder, capture_output=True, text=True, timeout=60)
            if p.returncode:
                raise RuntimeError(p.stdout[-3000:])
    except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired) as exc:
        (folder / "latex_build_status.txt").write_text(str(exc))
        from .pdf_report import render_pdf
        if not render_pdf(folder):
            print("PDF engine unavailable; Markdown, LaTeX and all vector figures are available", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Generate quantitative tables, all paper figures and a measured preliminary report")
    parser.add_argument("--results", type=Path, default=Path("results/today"))
    args = parser.parse_args()
    summary = summarize(args.results)
    figures(args.results, summary)
    manifest = json.loads((args.results / "run_manifest.json").read_text())
    if not manifest["development"]:
        documents(args.results, summary)
    print(f"Report and six PNG/PDF figures: {args.results.resolve()}")


if __name__ == "__main__":
    main()
