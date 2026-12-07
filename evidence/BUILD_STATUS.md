# Observed build and execution status

Prepared 29 November 2026. The following separates completed local work from submitted cluster work.

## Completed in this build

- Implemented native source download, checksum validation, safe RAR/ZIP extraction, audit, participant grouping, preprocessing, model training, privacy accounting, ablations, utility/reference models, attacks, reports, checkpointing, and Athena orchestration.
- Downloaded the complete official SAM40 v1 archive (publisher MD5 verified), extracted it, and inspected the actual MATLAB matrices and electrode coordinates.
- Audited 40 SAM40 participants, admitting 2,160 paired two-second trajectories for the local six-window-per-phase pilot. Each participant has 54 trajectories. The full cluster preparation uses up to 12 windows per native 25-second phase, yielding a different larger prepared dataset with its own hash.
- Verified the SAM40 ratings sheet: 40 participants, nine ratings each, no missing ratings, range 1–10. These are not silently substituted for clinical labels.
- Finished 13 real-SAM40 CPU infrastructure runs: nine nonprivate generator/baseline/ablation settings and four participant-private comparisons targeting epsilon 8. These used one outer fold, seed 11, 50 neural training steps, width 16, and short classifier/bootstrap settings. They are deliberately labeled infrastructure pilots.
- Ran the original 24 scientific contract tests and then the expanded 28-test suite, all passing. Checks include source parsing, split isolation, paired-loss sensitivity, download resume, archive traversal, per-participant clipping, empty Poisson steps, RDP composition behavior, finite gradients/draws, checkpoint resumption/data mismatch rejection, native CSV orientations, and mocked Slurm dependencies/receipts.
- Checked Python compilation and shell syntax for all four Athena scripts.
- Downloaded and publisher-SHA256-verified native PhysioNet p01. Its unique marker chain was parsed and both cycles were processed. The native-file smoke check admitted five of eight candidate trajectories and recorded three extreme-amplitude rejections. This is one participant, not a vetted 35-person HCI experiment.
- Replaced an initial wide-table parser that exhausted memory on the 500,000-column HCI CSV with a streaming parser. The native-file check and the two-orientation regression test pass with the replacement.
- Retrieved version-pinned Stroop metadata. The complete 2-GB auxiliary archive was not needed for the two primary training cohorts and was not claimed as locally analyzed.
- Recorded the observed Mendeley API access failure for Rwanda. The source was not replaced with a third-party mirror or an invented diagnostic cohort.

## Local pilot findings

See `local_cpu_pilot/summary.md`, `results.csv`, `paired_comparisons.json`, the plot, and all 13 complete run-detail JSON files. The real-only PSD classifier has approximately 59.5% participant-mean balanced accuracy. The proposed nonprivate response model's synthetic augmentation is approximately 51.9% in this short pilot; the private proposed comparison is approximately 50.5%. The independent generator has a smaller alpha-response distance than the joint proposed generator in this pilot. A simple nonprivate spectral generator's augmentation is approximately 59.3%.

These short, single-split outcomes do not support a superiority claim. They also do not establish that a fully trained model fails. They establish that the pipeline runs on real data and that the comparison code does not automatically favor the proposed mechanism. No outcome was replaced with an expected or invented result.

## Not completed or claimed

- No Athena connection or Slurm service is available in this chat workspace. **No real Athena job has been submitted and there are no actual Athena job IDs for this build.** The user accesses Athena through their existing VS Code session; the provided launcher runs in that integrated terminal.
- The full GPU study (510 full tasks after 26 pilot tasks) is not completed. Its actual runtime, final outcomes, admitted HCI cohort, and cluster CUDA/partition permissions require the real Athena launch.
- The full HCI cohort, Rwanda clinical analysis, Stroop auxiliary analysis, clinical replication, official external SOTA reproductions, foundation-model adaptation, and genuine federated deployment have not been demonstrated here.
- This repository tests a focused paired-response mechanism. It is not proof of novelty or a top-tier-ready clinical paper.

The default cluster launch permits at most two simultaneous GPU tasks across the two primary dataset arrays, with dependencies on successful data vetting/tests/pilots. Current model epsilon values are per run; a release set spanning repeated folds/seeds needs composition. Evaluation logs are not private releases.
