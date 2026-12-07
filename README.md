# Fourier Neural Operators for EEG Reconstruction

**Nourchene Bargaoui and Jad El Masri**  
Virginia Commonwealth University

> **Start here**
>
> **[Course report (PDF)](reports/EEG_Course_Report.pdf)**  
> **[Supplementary material (PDF)](reports/EEG_Supplement.pdf)**  
> [IEEE manuscript (PDF)](reports/EEG_IEEE_Manuscript.pdf) · [Overleaf / LaTeX source](manuscript/)

This repository records the EEG reconstruction course project, its source code,
prepared data, training records, model checkpoints, evaluations, and figures.
The public report omits student V numbers. The original course submission with
those identifiers is a separate document.

## What the study asks

Can a compact residual Fourier neural operator (FNO) reconstruct deliberately
corrupted EEG beyond one dataset? Does an advantage remain when the CNN
comparison uses a similar parameter budget and training recipe? Does lower
average reconstruction error guarantee preservation everywhere in a signal?

The work evaluates an existing architecture. It does not introduce a new
Fourier operator or establish clinical artifact removal.

## Main results

Mean normalized mean squared error (NMSE); **lower is better**. Each evaluation
uses seeds 11, 29, and 47. Compare methods within each dataset because the
corruption protocols differ.

| Method | SAM40 | PhysioNet transfer | EEGdenoiseNet EEG/EOG |
|---|---:|---:|---:|
| Original CNN | 0.1181 | 0.1880 | 0.2237 |
| Residual FNO | 0.1111 | 0.1646 | **0.1874** |
| Matched robust CNN | **0.0923** | **0.1498** | 0.2174 |
| Hampel + Wiener | 0.1693 | 0.1791 | 0.3383 |

FNO improves over the original CNN in all three evaluations. The matched robust
CNN performs better on SAM40 and PhysioNet; FNO performs better on the EEG/EOG
mixtures. The conclusion depends on the comparator and corruption setting.
The supplement retains all 13 methods, ablations, and clean-input distortion
checks.

## Three distinct evaluation settings

| Setting | Model use | Independent test units | Interpretation |
|---|---|---|---|
| SAM40 | Train on source data | 8 held-out people | Source reconstruction with known synthetic corruption |
| PhysioNet EEG Motor Movement/Imagery | Freeze the SAM40 architecture and weights | 24 target people | External transfer with explicit baseline-amplitude calibration |
| EEGdenoiseNet | Train a fresh single-channel adaptation of the same FNO core | 128 reference EEG epochs; donor identities unavailable | Constructed mixtures of recorded EEG and EOG |

The PhysioNet experiment preserves the eight-channel architecture and source
weights. EEGdenoiseNet changes the input/output channel count and trains new
weights. These answer different questions. Epochs, windows, channels, and
training seeds do not count as additional independent people.

## Repository map

The public snapshot preserves the files present in the Athena working folder
when it is prepared. The generated inventory is the definitive list.

| Location | Contents |
|---|---|
| [`reports/`](reports/) | Course report, supplement, and IEEE manuscript PDFs |
| [`manuscript/`](manuscript/) | LaTeX source, bibliography, paper figures, saved evaluation tables, and plotting/audit scripts |
| [`EEG_Operator/`](EEG_Operator/) | Original SAM40 experiment and its outputs, as retained on Athena |
| [`EEG_Operator_Diversification/`](EEG_Operator_Diversification/) | Dataset extension, matched CNN, model code, preparation, training, evaluation, and Slurm launcher |
| [`EEG_Operator_Diversification/data/`](EEG_Operator_Diversification/data/) | Prepared datasets, provenance manifests, and source licenses |
| [`EEG_Operator_Diversification/source_sam40/`](EEG_Operator_Diversification/source_sam40/) | Frozen source checkpoints and original source-run records |
| [`EEG_Operator_Diversification/results/`](EEG_Operator_Diversification/results/) | Evaluation tables, fitted models, training histories, saved signal predictions, and result figures |
| [`EEG_Operator_Diversification/logs/`](EEG_Operator_Diversification/logs/) | Extension scheduler stdout/stderr retained on Athena |
| [`data/`](data/), [`logs/`](logs/), [`runs/`](runs/), [`evidence/`](evidence/) | Data and run records from the parent project |
| [`configs/`](configs/), [`slurm/`](slurm/), [`src/`](src/), [`tests/`](tests/), [`diagnostics/`](diagnostics/), [`docs/`](docs/) | Parent-project implementation, configuration, checks, and documentation |
| [`evidence/publication/FILE_INVENTORY.csv`](evidence/publication/FILE_INVENTORY.csv) | Snapshot file paths, byte counts, and SHA-256 hashes |
| [`evidence/publication/SNAPSHOT.json`](evidence/publication/SNAPSHOT.json) | Snapshot time, copied file counts, totals, sanitization counts, and omitted runtime directories |

Some parent-project files concern earlier exploratory work. The reported course
results are the completed operator experiments identified below. Development
smoke-test results are infrastructure checks, not the full-study evidence.

## Completed runs and evidence

| Run | Athena job | Evidence |
|---|---:|---|
| Original SAM40 study | `3593887` | Original experiment records and frozen copies in `EEG_Operator_Diversification/source_sam40/` |
| Dataset diversification | `3598574` | `EEG_Operator_Diversification/results/diversification_gpu_20261130T201314Z/` and its scheduler log |

In each evaluation directory, start with `summary.csv`,
`participant_metrics.csv`, `clean_input_metrics.csv`, and
`evaluation_manifest.json`. `fixed_example.npz` contains the reference,
corrupted input, and saved predictions used for signal figures.
The filename `participant_metrics.csv` is inherited by the EEGdenoiseNet
evaluation; its rows represent reference epochs, not identified participants.
Per-fit `training.json` files record validation history and checkpoint choice.
Scheduler `.log` files contain the original job stdout, where available in the
captured Athena folder. Missing files are not reconstructed or invented.

## Read the results without training

```bash
python -m pip install -r manuscript/requirements.txt
cd manuscript
python scripts/audit_results.py
python scripts/check_project.py .
python scripts/regenerate_figures.py
python scripts/plot_eeg_signals.py --results data --out figures/regenerated_signals --formats pdf
```

These commands use saved metrics and predictions. They do not submit jobs or
refit models. The plots show EEG waveforms, reconstruction errors, and spectra.
The signal example and its fixed crop are illustrations, not cohort averages.

## Repeat the experiment on Athena

From the existing Athena environment used for the completed study:

```bash
cd EEG_Operator_Diversification
bash run_diversification_athena.sh gpu
```

The launcher submits a new Slurm job and prints its ID, log, and result path.
Read `EEG_Operator_Diversification/README.md`, `EXTENSION_PROTOCOL.md`,
`configs/today.json`, and `slurm/diversification.sbatch` before changing the
environment or resource request. The original launcher references the study's
Athena Python environment; other machines need their own dependency setup.

## Compile the documents

Upload the contents of `manuscript/` to Overleaf. Select `main.tex` for the course
report, `ieee.tex` for the IEEE manuscript, or `supplement.tex` for the supplement.
Use pdfLaTeX and BibTeX. With a local TeX installation:

```bash
cd manuscript
make
```

## Data provenance and licenses

Preserve the dataset attribution and license files in the experiment folders.
The project code's license does not replace the data publishers' licenses.

- **SAM40:** Ghosh et al., Figshare version 1,
  https://doi.org/10.6084/m9.figshare.14562090.v1, CC BY 4.0.
- **PhysioNet EEG Motor Movement/Imagery:** Schalk,
  https://physionet.org/content/eegmmidb/1.0.0/, Open Data Commons Attribution
  License v1.0.
- **EEGdenoiseNet:** Zhang et al.,
  https://github.com/ncclabsustech/EEGdenoiseNet; preserve its supplied MIT notice.

`DATASETS.md`, `DATA_LICENSE.md`, and the source manifests describe the selected
recordings, filtering, resampling, normalization, deduplication, and splits.
The prepared data are subsets used in these experiments, not the complete
upstream collections. The snapshot also retains raw source data that are
actually present in the Athena project folder.

## Limits

SAM40 uses one split with eight test participants. Reference recordings are not
certified artifact-free clinical ground truth. Corruptions and EEG/EOG mixtures
are constructed. EOG donor identities are unknown. Matching parameter count and
updates does not match temporal context, compute, or convergence. The study does
not evaluate clinical diagnoses, downstream clinical performance, or a clinician
or user study. Retaining the original signal and allowing expert rejection are
proposed review practices, not validated outcomes.

## Large files and snapshot contents

Files of at least 40 MiB are tracked with Git LFS. To retrieve their contents:

```bash
git lfs install
git clone REPOSITORY_URL eeg-study
cd eeg-study
git lfs pull
```

Replace `REPOSITORY_URL` with this repository's URL. The publisher prints the
exact clone command after a successful push. Runtime environments, caches, Git
metadata, and credential files are omitted. Data, checkpoints, result files,
and scheduler logs are included even when an old `.gitignore` ignored them.
