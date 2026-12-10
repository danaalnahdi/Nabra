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
