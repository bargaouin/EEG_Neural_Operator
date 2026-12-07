# EEG response benchmark results

Completed runs: 13. No missing/failed run is imputed.

Lower response W1 is better. Higher phase-classification balanced accuracy is better. These are task responses, not PTSD diagnosis.

| Dataset | Evidence | Method | Seed/fold | Actual epsilon | Alpha response W1 | Real BA | +Synthetic BA | +Ordinary BA | MIA AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sam40 | infrastructure_pilot | independent_ddpm | 11/0 | nonprivate | 0.2627 | 0.595 | 0.537 | 0.587 | 0.346 |
| sam40 | infrastructure_pilot | joint_ddpm | 11/0 | nonprivate | 0.2945 | 0.595 | 0.510 | 0.587 | 0.409 |
| sam40 | infrastructure_pilot | joint_psd_ddpm | 11/0 | 7.992 | 0.3022 | 0.595 | 0.513 | 0.587 | 0.553 |
| sam40 | infrastructure_pilot | joint_psd_ddpm | 11/0 | nonprivate | 0.2949 | 0.595 | 0.508 | 0.587 | 0.409 |
| sam40 | infrastructure_pilot | response_ddpm | 11/0 | 7.992 | 0.2979 | 0.595 | 0.505 | 0.587 | 0.534 |
| sam40 | infrastructure_pilot | response_ddpm | 11/0 | nonprivate | 0.2904 | 0.595 | 0.519 | 0.587 | 0.423 |
| sam40 | infrastructure_pilot | response_independent | 11/0 | nonprivate | 0.2633 | 0.595 | 0.551 | 0.587 | 0.346 |
| sam40 | infrastructure_pilot | response_no_psd | 11/0 | nonprivate | 0.2895 | 0.595 | 0.515 | 0.587 | 0.433 |
| sam40 | infrastructure_pilot | response_unpaired | 11/0 | nonprivate | 0.2947 | 0.595 | 0.510 | 0.587 | 0.447 |
| sam40 | infrastructure_pilot | spectral_gaussian | 11/0 | 7.998 | 0.2955 | 0.595 | 0.552 | 0.587 | 0.630 |
| sam40 | infrastructure_pilot | spectral_gaussian | 11/0 | nonprivate | 0.3155 | 0.595 | 0.593 | 0.587 | 0.683 |
| sam40 | infrastructure_pilot | vae | 11/0 | 7.992 | 0.4611 | 0.595 | 0.537 | 0.587 | 0.486 |
| sam40 | infrastructure_pilot | vae | 11/0 | nonprivate | 0.4665 | 0.595 | 0.544 | 0.587 | 0.486 |

Per-model epsilon values do not describe the privacy cost of releasing the entire experiment sweep. Use the compose command for an explicitly selected release set.

The registered primary W1 values are reported by run; means over overlapping CV folds are descriptive. The paired utility interval resamples participants after averaging repeated predictions, not windows or seeds.
