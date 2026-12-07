# Privacy definition and limits

The protected training unit is all included recordings/windows from one participant. Neighboring contributions add or remove one participant, conditional on a fixed public sampling universe, cohort admission specification, task vocabulary, channel selection, and split/processing protocol. The research audit and public-data split files are not claimed as private releases. Applying this mechanism to confidential clinical recruitment needs a protocol that also protects any data-dependent admission or published metadata.

For each private neural step, independently include each training participant with probability q. Average that participant's sampled window losses, compute its gradient over the entire trainable model, clip the joint gradient at C, sum clipped contributions, add Gaussian noise with standard deviation sigma*C, and divide by the fixed expected batch size q*N. Empty Poisson batches still add noise and consume a step. There is no batch normalization, privately fitted autoencoder, learned private teacher, pooled private scaling, or cross-participant loss in this mechanism.

Opacus calibrates sigma and tracks the RDP history for the exact q and step count. The private spectral comparator jointly concatenates all condition spectra before participant clipping and one Gaussian release. Its high-dimensional bound is intentionally conservative; utility collapse is reportable evidence. Nonprivate spectra and models are clearly identified.

Private sampling/noise uses an entropy-seeded generator whose seed/state is not published or checkpointed. The implementation uses standard CPU PRNG Gaussian draws, not a hardened cryptographic or local-DP implementation. Public seeds control initialization and experimental splits, not the private Gaussian noise. Resumption starts fresh independent private randomness and restores the cumulative accountant. Nonprivate runs can restore ordinary experimental RNG state.

The guarantee applies to model parameters and synthetic sampling that uses only the fixed model and public prompts. A per-model epsilon does not privatize raw data, source admissions, real conditioning values, split manifests, private training losses, test outcomes, validation selection, membership labels, or the complete experiment sweep. Audit logs and evaluation summaries are working research outputs; do not bundle them into a confidential-data release and call it DP.

Generating more samples from one fixed DP model is postprocessing. Training many models on overlapping participants is additional access. Each release must be declared and composed; folds and seeds are not disjoint populations. For a specified set of private model releases:

```bash
python -m eeg_response.cli compose runs/RUN_ONE runs/RUN_TWO --out runs/release_composition.json
```

The command conservatively composes each included participant's model histories. It refuses a release set containing a nonprivate model. It does not turn nonprivate evaluation reports into private outputs. Training-model membership files are retained for research accounting, not intended as private-model release metadata.

The membership test averages generator loss by real participant. It reports AUC and an observed low-FPR operating point with the cohort's FPR resolution. With only a few held-out people, it cannot establish security at 0.1% or 1% FPR. The nearest-neighbor probe uses fixed physiological features and does not prove resistance to waveform reconstruction or adaptive/shadow attacks. DP bounds participation influence; it does not erase population-level health information or guarantee that an intended clinical attribute cannot be inferred.

This study's datasets are already public. Running a privacy mechanism on them tests the mechanism and trade-off; it does not retroactively make their published recordings confidential. No real hospital federation or cryptographic server protection is demonstrated by this code.
