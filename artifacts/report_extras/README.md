# Report extras

Results and figures used in the Phase I report that are not produced by `nabra_full_pipeline.ipynb`.

## duration_padding/ (report Section 7.4.1, Figs. 11 and 12)

Selected model: XLS-R 300M + WPT, evaluated without retraining.

- `duration_experiment.csv`, `duration_experiment.png`: a balanced sample of 400 final-test clips (`long_sample_ids.csv`) cropped to 1, 2, 3, 4 and 4.04 s, with repeat-padding and zero-padding.
- `padding_experiment.csv`, `padding_experiment.png`: a balanced sample of 400 naturally short final-test clips (`short_sample_ids.csv`), repeat-padding vs zero-padding.

| Experiment | Repeat-padding EER (%) | Zero-padding EER (%) |
|---|---|---|
| Cropped to 1 s | 20.00 | 35.25 |
| Cropped to 4.04 s | 7.75 | 7.75 |
| Naturally short clips | 10.50 | 13.50 |

## figures/

| File | Report figure |
|---|---|
| `metadata_distribution_all_splits` | Fig. 3: dialect, gender and age across splits |
| `acoustic_features_per_split_labeled` | Fig. 5: acoustic features per split |
| `narrowband_spectrum_with_test` | Fig. 6: long-term average spectra |
| `duration_all_splits.png` | Fig. 7: duration distribution across all splits |
| `confusion_matrix.png` | Fig. 10: confusion matrix of XLS-R WPT on the final test |

## dialect_comparison/ (report Tables IX and X, Section 7.2)

Final-test EER per dialect family for all seven final-tested models, using the official test labels.
Seen: Gulf, Egyptian, MSA. Unseen: Levantine, Maghrebi. The 1,827 clips without a dialect label are excluded.

- `compute_dialect_comparison.py`: reads the scores in `artifacts/results/` and the official labels file (`python compute_dialect_comparison.py <track-1_test_labeled.csv.gz>`).
- `test_eer_by_dialect_all_models.csv`: EER (%) per dialect, Seen and Unseen, for every model.
- `xlsr_vs_wavlm_bootstrap_by_dialect.csv`: XLS-R minus WavLM (WPT and Full FT), with 95% CIs from 2,000 paired, label-stratified bootstrap resamples (seed 42).
