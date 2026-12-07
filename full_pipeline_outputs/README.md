# Notebook outputs

Written by `nabra_full_pipeline.ipynb`. The numbers in the report come from these files.

- `final_test_summary.csv`
  Final-test EER, AUC, accuracy, FRR and FAR of every method, at the threshold fixed on dev-test.
- `devtest_eer_ci.csv`
  Dev-test EER of each model with 95% bootstrap CI.
- `devtest_eer_diff_ci.csv`
  EER difference between two models with 95% CI (is the difference real?).
- `ratio_devtest_eer_ci.csv`
  Dev-test EER with CI for Head, WPT, LoRA, Partial and Full fine-tuning.
- `ratio_devtest_eer_diff_ci.csv`
  EER difference between those methods with 95% CI.
- `F1_lr_search_curves.png`
  Learning-rate search: EER per epoch for each learning rate.
- `F2_eer_vs_trainable.png`
  Dev-test EER vs share of trained parameters.
- `F3_devtest_per_epoch.png`
  Dev-test EER per epoch.
- `error_analysis/`
  Errors of the main model on the final test (see the README inside).
