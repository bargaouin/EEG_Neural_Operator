# Research protocol and skeptical review

## Question that can fail

At matched participant privacy, does jointly generating measured EEG phases with an explicit paired-response objective preserve local within-person physiological changes better than simpler spectral synthesis, a VAE, independent generation, and ordinary joint diffusion? Do any benefits persist in real held-out participants and on physiological features that were not optimized?

This is a methods hypothesis. The combination of diffusion, EEG, physiological losses, identity protection, and federation already has close precedents. None of those components alone warrants a novelty claim. This implementation is a research instrument for testing a narrower mechanism.

## Data admission and interpretation

SAM40 v1 is an acute task dataset, with 40 volunteers, 32 channels, three trials of relaxation, arithmetic, Stroop, and mirror-image tasks. The actual archive stores a `Data` matrix rather than the EEG struct implied by a casual reading of the descriptor. The reader uses the shipped channel order and 128-Hz sampling, not a guessed generic montage. Raw and publisher-filtered versions are distinct; this benchmark starts from `raw_data` and documents its own filter.

SAM40 trial-number matching is recorded-protocol pairing, not randomization or a microsecond-aligned experiment. One relaxation recording is reused across that trial's three task comparisons; all are one participant's data. Task discrimination can reflect visual, motor, difficulty, and workload changes. `scales.xls` contains self-reported task ratings; the present primary benchmark does not promote phase classification into a validated stress-severity endpoint.

HCI has a one-minute resting baseline, then five six-minute task phases: working baseline, stress 1, recovery 1, stress 2, recovery 2. The working baseline and recovery use RESMAN; stress adds COMMS and other task changes. The core comparison uses the shared working context, with 30–90-second windows within each phase. The first-pass task timeline is not inferred for files with ambiguous events. Twenty admitted participants is an operational full-run gate, not a power calculation or a clinical sufficiency claim.

Stroop EEG–fNIRS remains a conflict dataset with a different assay. Rwanda remains an exploratory clinical anchor with intervention groups rather than healthy diagnostic controls. Download availability does not validate a pooled target. An independent clinical study and acquisition/endpoint audit are necessary for a trauma-specific claim.

## Processing and model definitions

Fixed common electrodes: F3, F4, F7, F8, P3, P4, P7, P8. Apply a fourth-order 1–40-Hz zero-phase Butterworth filter, resample to 128 Hz, and form two-second nonoverlapping windows. All phases share one participant baseline-RMS scale. There is no normalization fitted on pooled private participants. The quality rule rejects nonfinite/flat/extreme relative-amplitude windows and clips accepted values to +/-8. These rules may create selection; the audit preserves rejection counts. This is not an artifact-free guarantee or a substitute for blinded EEG review.

The denoiser is a compact 1D convolutional network over joint phase/channel inputs with condition/time embeddings and group normalization. Independent generation uses separate phase paths without cross-phase inputs. Sampling is DDIM from a cosine noise schedule. This is waveform diffusion, **not the original proposal's full frozen-foundation/latent-autoencoder architecture**. Avoiding a separately private-trained autoencoder makes the first protected mechanism explicit and testable.

The proposed loss adds marginal theta/alpha/beta log-band error (weight 0.05) and baseline-relative phase-change error (weight 0.25) to denoising. The auxiliary loss uses a fixed alpha-bar weighting to limit unstable clean reconstructions at extreme noise. The alpha endpoint is a prespecified component of the trained feature map, so the independent held-out-feature endpoint is essential.

Baselines include spectral Gaussian, joint VAE, independent DDPM, joint DDPM, and joint PSD-DDPM. The direct response-loss ablation is joint PSD-DDPM. Removing PSD gives response-only DDPM. Independent-response generation removes denoiser cross-phase interaction while retaining the same objective. Within-participant window shuffling is a pairing negative control; it cannot manufacture independent temporal correspondence when the source protocol does not measure it. These comparisons isolate mechanisms but do not equal exact reproduction of every external published system.

## Locked evaluation

The full matrix has five participant-disjoint outer folds and seeds 11, 29, 47, with a participant-only validation split inside each training fold. Neural generators train for 1,500 fixed steps. Baselines and all ablations use the same input admissions, split manifest, and relevant training budget. Report actual parameter count/compute differences rather than implying identical architecture capacity. Validation selects only the reference classifier's regularization/checkpoint, not a generator chosen by test performance.

Primary: weighted one-dimensional Wasserstein distance across channel/phase local alpha-power changes, giving each real participant equal total mass. This compares distributions, not a meaningless waveform MSE between unrelated real and synthetic people. It does not establish that a generator reproduces a particular patient's future trajectory or long-term within-person variability.

Secondary: other band changes; independent correlation and Hjorth-mobility changes; marginal physiological fidelity; synthetic-only and augmentation phase-classification utility; ordinary augmentation; calibration; generator-loss membership and nearest-neighbor probes. Reference predictors are spectral logistic regression, log-Euclidean covariance logistic regression, and an EEGNet-style CNN. Covariance features use fixed shrinkage and matrix logarithms, not a fitted private cohort reference.

Bootstrap entire participants. Repeated windows, folds, and training seeds do not create independent patients. The report's paired augmentation comparison averages repeated appearances for each held-out participant before bootstrap. Per-fold primary W1 intervals are conditional on fitted models and fixed generated draws; a simple mean over overlapping folds is descriptive. Do not report it as an independent-fold significance test. A superiority claim needs an explicitly designed paired analysis and a held-out replication, not a p-value on windows.

Privacy budgets 3 and 8 with delta=1e-5 are mechanism comparisons, not a claim that either setting is appropriate for clinical deployment. Match actual composed per-model budgets and publish utility degradation. Do not select a favorable epsilon after looking at final outcomes. The 510 full tasks cover nine nonprivate generators/ablations and four private comparators, at two budgets, across five folds, three seeds, and two datasets. The preceding 26 short pilot tasks test infrastructure only.

## Stop or revise the claim

Reject the proposed method as a substantial contribution if a simple private spectral baseline is equally useful; ordinary joint diffusion suffices; improvements only occur in directly optimized features; participant-wise evaluation removes the effect; ordinary augmentation provides the same utility; useful performance needs an unjustified privacy budget; or source data do not support the claimed pairing/construct.

Additional top-tier requirements remain: verified external physiological/private-generation baselines (e.g., EEGDTF/EEGDiffuser/DP-SSSD as appropriate), an independently justified useful endpoint, sufficient samples for its uncertainty, matched-protocol external data for clinical claims, and a careful novelty search. This source code is not acceptance evidence.

## Original broad proposal

This first executable study does not claim live institutional federation, clinical PTSD diagnosis, source localization, full montage invariance, a new EEG foundation model, or a validated treatment counterfactual. Controlled federated learning and foundation-model adapters can be separate extensions once the response-preservation effect is established. Adding them now would not repair a failed scientific endpoint.

## Primary sources

- SAM40 descriptor: https://doi.org/10.1016/j.dib.2021.107772 ; pinned data: https://api.figshare.com/v2/articles/14562090/versions/1
- PhysioNet HCI v1.0.0: https://physionet.org/content/neuro-stress-resilience-hci/1.0.0/ ; publisher checksums are downloaded with the data.
- Stroop descriptor: https://doi.org/10.1038/s41597-023-02524-1 ; pinned Figshare article: 24032265 version 1.
- Rwanda deposit: https://data.mendeley.com/datasets/gsxphk87mc/1 ; descriptor: https://doi.org/10.1016/j.dib.2022.108066
- Opacus RDP accountant: https://opacus.ai/api/accounting/rdp.html
- DDPM: https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html
- PyTorch pinned installation reference: https://pytorch.org/get-started/previous-versions/
