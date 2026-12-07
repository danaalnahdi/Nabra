# GATR vs GradientSHAP and Grad-CAM

Compared as in the GATR paper, on the same clips as `xai_gatr/` and `xai_golden/`. The method that wins most comparisons is chosen.

- `nabra_xai_compare.ipynb`
  The notebook that produced these results.
- `gatr_paper_comparison.csv`
  The 13 comparisons between GATR and GradientSHAP and the winner of each (GATR wins 9).
- `golden_summary.csv`
  Golden-set RMA of GATR, GradientSHAP and Grad-CAM, vs chance and vs the control.
- `perturbation_dev_summary.csv`, `perturbation_test_summary.csv`
  Perturbation test of GradientSHAP (and Grad-CAM on dev) vs random order, with 95% CI.
- `perturbation_dev_curves.png`, `perturbation_test_curves.png`
  EER as more frames are replaced with noise, per method.
- `map_metrics_gshap.csv`
  AD, AI, AG and Fid-In of the GradientSHAP maps on dev and test.
- `example_gshap_bona_fide_correct.png`, `example_gshap_bona_fide_wrong.png`, `example_gshap_spoof_correct.png`, `example_gshap_spoof_wrong.png`
  GradientSHAP maps on four final-test clips.
