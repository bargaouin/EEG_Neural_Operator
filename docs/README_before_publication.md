# EEG Response Bench

An executable study of **baseline-normalized paired-phase EEG synthesis**, participant privacy, and held-out utility. The proposed model jointly generates baseline/task/recovery windows and penalizes distortion of within-person log-band-power changes. This repository tests that hypothesis; it does not assume the method wins or that its architecture establishes novelty.

The code downloads official sources, checks publisher hashes, reads actual native formats, audits participant/phase identity, prepares participant-disjoint folds, trains generators and reference classifiers, runs component ablations, measures privacy attacks, and builds comparison tables. Athena submission uses your existing VS Code integrated terminal; no separate SSH workflow is needed.

## Start on Athena

Place the extracted repository at `/lustre/home/bargaouin/eeg-response-bench`. In **the VS Code terminal connected to Athena**:

```bash
cd /lustre/home/bargaouin/eeg-response-bench
bash slurm/launch_athena.sh --stage full
```

The launcher discovers `gpu-a100` or `gpu-v100` and uses the `cpu` partition for downloading/auditing. It creates a separate environment, installs the pinned PyTorch 2.6 CUDA 12.6 build, submits source-audit jobs, runs short GPU pilot arrays, then releases full arrays only when the preceding jobs succeed. It records every accepted job ID in `runs/submission.json`. It cannot submit jobs from a different computer without an Athena connection.

Defaults: four CPUs, 32 GB RAM, one GPU per training task, eight-hour allocations, one active GPU task per dataset array (at most two across both datasets). **Full study: 510 experiment tasks, plus 26 short pilot tasks.** This is a substantial sweep and completion depends on the queue. A smaller first launch is:

```bash
bash slurm/launch_athena.sh --stage pilot --datasets sam40
```

To select an allowed partition or account explicitly:

```bash
bash slurm/launch_athena.sh --stage full --partition gpu-v100 --account YOUR_SLURM_ACCOUNT
```

Do not infer the Slurm account from the username. The default omits an account and uses the cluster default. If Python is supplied through modules, load a Python >=3.9 module first. Set `EEG_SETUP_PYTHON` to its executable if needed. Existing research environments are left alone. GPU kernels run in float32, including on V100; CUDA compatibility is checked inside the allocated worker.

## What is implemented

| Component | Actual behavior |
| --- | --- |
| SAM40 v1 | Downloads official `Data.rar` (760,373,159 bytes), verifies publisher MD5, safely extracts, reads the actual `Data[32,3200]` matrices and `Coordinates.locs`; 128 Hz; pairs native participant/trial relaxation with each task. |
| PhysioNet HCI v1.0.0 | Downloads EEG CSVs, notes, metadata, and publisher SHA256 checksums; validates 74 native streams and one defensible marker chain; ambiguous cases require reviewed overrides. |
| Stroop EEG–fNIRS | Version-pinned official Figshare discovery/download/extraction; kept as an auxiliary cognitive-conflict source, not silently converted into stress/recovery training data. |
| Rwanda | Attempts official Mendeley discovery; propagates access/schema failures. Clinical training is deliberately not admitted without a vetted native-file/endpoint manifest. No healthy-control label is invented. |
| Data vetting | Records file hashes, source versions, channel maps, missingness, parsing failures, rejected windows, usable participants, duplicates, and exact participant-disjoint folds. |
| Generators | Spectral Gaussian, joint VAE, independent DDPM, joint DDPM, joint PSD-regularized DDPM, and the paired-response method. |
| Ablations | Remove response loss; remove marginal PSD loss; remove cross-phase denoiser interaction; break window pairing within participants. |
| Utility references | PSD/logistic regression, log-Euclidean covariance/logistic regression, EEGNet-style CNN, ordinary augmentation, synthetic-only training, and real-plus-synthetic training. |
| Privacy | Explicit participant clipping, Poisson sampling, calibrated Gaussian noise, Opacus RDP accounting, private spectral-mean comparator, generator-loss membership attack, nearest-neighbor probe, and multi-model composition utility. |
| Results | Participant bootstrap, calibration, physiological and independent held-out-feature fidelity, paired participant utility differences, CSV and Markdown summaries. |

The independent DDPM and EEGNet-style models are transparent reference implementations; they are not advertised as exact reproductions of EEGDiffuser, EEGDTF, DP-SSSD, or the original EEGNet software. Before a top-tier submission, run verified external reference implementations and settle the scientific endpoint described in [the research protocol](docs/RESEARCH_PROTOCOL.md).

## Scientific scope

The core inputs are two-second windows from eight audited common electrodes at 128 Hz. Each matched phase is scaled by the same participant baseline RMS. Generated waveforms are therefore **baseline-relative EEG**, not EEG in calibrated microvolts. SAM40 supports relaxation/task pairs; HCI adds recorded recovery. HCI recovery continues the RESMAN task, and stress also changes workload. These data do not identify a causal stress effect or a PTSD diagnosis.

The primary endpoint is participant-balanced Wasserstein distance between observed and synthetic **local alpha-power responses relative to baseline**. Covariance/correlation and Hjorth-mobility changes are independent validation features not included in the training objective. Downstream phase classification is a utility check, not proof of clinical usefulness. Separate dataset benchmarks do not establish cross-hardware external replication.

A held-out participant supplies their own recorded baseline for normalization. These results are not calibration-free decoding of an arbitrary unseen person's EEG.

Each participant, with every session/window, stays inside one outer partition. Generator checkpoints use fixed training steps; they are not selected on final test performance. Training uses participant-balanced contributions. See [privacy scope](docs/PRIVACY.md) before interpreting a budget: raw manifests, training logs, evaluation outputs, and the entire experiment sweep are not covered by one model's epsilon.

## Run individual stages

```bash
python -m eeg_response.cli fetch sam40 --extract
python -m eeg_response.cli prepare sam40
python -m eeg_response.cli vet data/processed/sam40.npz

python -m eeg_response.cli fetch hci
python -m eeg_response.cli prepare hci
python -m eeg_response.cli vet data/processed/hci.npz

python -m eeg_response.cli matrix --stage pilot --out runs/pilot.jsonl
python -m eeg_response.cli run --matrix runs/pilot.jsonl --index 0
python -m eeg_response.cli report
```

GPU training must be submitted via Slurm, not run on the login node. `--allow-cpu --pilot` is an explicit exception for local infrastructure checks. Raw data stays out of the repository and distributable archive. Dataset licenses remain the publishers' licenses; the code license does not relicense their data.

For reviewed HCI annotations, provide a YAML mapping from `pNN` to five original 250-Hz sample offsets: working baseline, stress 1, recovery 1, stress 2, recovery 2. Use `prepare hci --overrides reviewed_events.yaml`. Read the participant's notes before changing a boundary. The reader does not assign conditions from elapsed time alone when markers are ambiguous.

## Monitor, resume, and inspect failures

```bash
squeue -u bargaouin
cat runs/submission.json
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
python -m eeg_response.cli report --root runs --out runs/report
```

`afterok` dependencies intentionally block downstream work if download, vetting, tests, or pilots fail. Inspect the corresponding `logs/` file and `data/processed/*.audit.json`; do not relabel quarantined data just to make the pipeline continue. Re-submitting the same incomplete matrix task resumes its checkpoint. A checkpoint from a different configuration or training-data fingerprint is rejected. Completed matching runs are skipped. The launcher refuses duplicate whole-pipeline submissions when a receipt already exists.

On a scheduler preemption/time warning, the training process saves a checkpoint and exits with code 75. Slurm is marked requeue-capable; site policy determines automatic requeue. If needed, requeue only your interrupted job with `scontrol requeue JOB_ID`, or resubmit its existing task. This repository does not cancel or alter other projects' jobs.

If compute nodes have no internet, download sources from an allowed network host into the same `data/` layout, then set `EEG_SKIP_DOWNLOAD=1` before launch. Hash receipts are retained. Training still runs only on compute allocations.

## Local tests

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m eeg_response.cli fixture --out data/fixture.npz
```

Fixtures are marked `synthetic_fixture` throughout. They cannot be admitted to a full real-data benchmark. The `evidence/` folder records what was actually tested in this build, including real-data pilot results and known access limits. It is not a substitute for finished Athena experiments.

## Contents

`src/eeg_response/`: download, native ingestion, split, model, privacy, evaluation, experiment, Slurm orchestration, and CLI code. `configs/study.yaml`: fixed study matrix. `slurm/`: integrated-terminal launcher and jobs. `tests/`: scientific/data/privacy contracts. `docs/`: protocol, privacy scope, baseline definitions, and limitations. `evidence/`: source manifests and actual local validation results.
