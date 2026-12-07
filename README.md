# Nabra (نبرة): Arabic audio deepfake detection

Graduation project on **ArA-DF 2026, Track 1** (`ArabicSpeech/ArA-DF-2026`, revision `2b1f042d`).

**Main model:** XLS-R 300M (frozen) + Wavelet Prompt Tuning (WPT) + AASIST head.
- 1.74 M of 317 M parameters trained (0.55%). Epoch 18, chosen on dev.
- Threshold 10.4609375: the EER threshold on Track 1 dev-test, fixed before the final test.
- Final test (144,210 clips): **EER 5.93%**, AUC 98.59. At the threshold: accuracy 94.15%, FRR 6.08%, FAR 5.77%.

## Notebook

`nabra_full_pipeline.ipynb` holds the whole project, in order:

| Part | Content |
|---|---|
| A | Data analysis, shortcut audit, clean manifests |
| B | WPT training: learning-rate search, WavLM Large vs XLS-R |
| C | Trainable parameters: Head, LoRA r=8, Partial, Full fine-tuning |
| D | Final test |
| E | Error analysis: clip duration; dialect, gender and age (official test labels) |
| F | GATR explainability |
| G | Golden data |

Training parts are skipped by default and their saved results are shown. EERs and CIs are computed from the saved scores.

Environment: `requirements.txt` (Python 3.13, torch 2.14.1 + CUDA 12.6, transformers 5.18.0).

## Main results (T1 dev-test, whole clip, EER %)

| Method | Trainable % | Dev-test EER [95% CI] | Final-test EER |
|---|---|---|---|
| Head | 0.14 | 6.49 [6.00, 6.94] | 6.59 |
| **WPT** | **0.55** | **6.06 [5.64, 6.46]** | **5.93** |
| LoRA r=8 | 0.64 | 13.70 [13.15, 14.27] | 13.68 |
| Partial (6 layers) | 24.07 | 5.95 [5.53, 6.36] | 5.92 |
| Full FT (lr 1e-6) | 100 | 16.51 [15.80, 17.26] | 16.73 |

- WavLM Large + WPT: dev-test EER 6.44.
- Clips up to 4 s are the hardest (EER 11.67%). Duration alone does not predict the label (EER 46.9%).

## Final test by dialect, gender and age (WPT, EER %)

The organisers released official dialect, gender and age labels for the test set after the challenge
(`metadata_labeled/track-1_test.csv.gz` on Hugging Face). Levantine and Maghrebi are not in the training data.
Full table, including each country and age group: `full_pipeline_outputs/error_analysis/test_by_dialect_gender_age.csv`.

| Group | Clips | EER [95% CI] | FRR | FAR |
|---|---|---|---|---|
| Gulf | 90,595 | 5.47 [5.27, 5.66] | 5.10 | 6.01 |
| Egyptian | 27,587 | 4.93 [4.62, 5.21] | 6.23 | 3.84 |
| MSA | 9,585 | 5.87 [5.29, 6.45] | 4.10 | 8.17 |
| Levantine | 7,314 | 8.09 [7.39, 8.75] | 12.01 | 5.76 |
| Maghrebi | 7,302 | 6.35 [5.73, 6.85] | 5.26 | 7.13 |
| Seen dialects | 127,767 | 5.47 [5.32, 5.62] | 5.27 | 5.70 |
| Unseen dialects | 14,616 | 7.42 [6.97, 7.90] | 8.63 | 6.44 |
| Male | 121,966 | 5.43 [5.26, 5.60] | 4.97 | 6.02 |
| Female | 17,842 | 6.42 [6.02, 6.86] | 9.66 | 4.27 |

- Unseen dialects are harder than seen ones; the CIs do not overlap.
- Levantine is the hardest dialect, mostly from Jordan (EER 10.60, FRR 16.94). The extra errors are bona fide clips rejected (FRR).
- Female speech has a higher FRR than male speech (9.66 vs 4.97).
- Age makes little difference (EER 5.45 to 5.99 across age groups).
- The 1,827 clips with no dialect label have EER 14.01.
- GATR was chosen over GradientSHAP as in the GATR paper: it won 9 of 13 comparisons (golden-set RMA, perturbation tests and the map metrics AD, AI, AG, Fid-In on dev and test). GradientSHAP won 4 of the 6 comparisons on the final test. Grad-CAM gave no usable map.
- GATR beats a random frame order on all four perturbation tests (positive and negative, dev and test).
- Golden data: RMA 40.0% spliced vs 28.2% control (chance 27.9%); RRA 57.7% vs 28.5%.

## Folders

- `artifacts/aradf_eda/`: clean manifests and data-analysis tables.
- `artifacts/results/<run>/`: config, metrics, training log, scores and CodeCarbon emissions of each run.
  - The main run also has `xai_gatr/`, `xai_golden/` and `xai_compare/` (GATR vs GradientSHAP: results and the notebook `nabra_xai_compare.ipynb` that produced them).
- `artifacts/results/summary/`: `devtest_comparison.csv`; `report_tables/` holds the report tables.
- `report_figures/`: data-analysis (1a–1f) and GATR (G1, G2) figures.
- `full_pipeline_outputs/`: the latest tables and figures written by the notebook (F1–F3, bootstrap CIs,
  final-test summary) and `error_analysis/` (duration, dialect, gender and age). Report numbers come from here.
- `streamlit_app/`: the prototype (detection + GATR explanation). See `streamlit_app/README.md`.

## Not included

- Checkpoints (`best.pt`, about 1.3 GB each), kept on Google Drive.
- Audio: from Hugging Face (`ArabicSpeech/ArA-DF-2026`).
