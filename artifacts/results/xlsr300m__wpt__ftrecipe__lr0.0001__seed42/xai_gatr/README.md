# GATR explanations (part F of the notebook)

200 bona fide and 200 spoof clips from dev and from the final test.

- `protocol.json`
  The test plan, written before the run.
- `maps_dev.npz`, `maps_test.npz`
  GATR map of every clip (one value per 20 ms frame), with the clip ids, labels and scores.
- `perturbation_dev.csv`, `perturbation_test.csv`
  Model score after replacing the most or least relevant frames with noise (GATR order and random order).
- `faithfulness.csv`
  Perturbation-test summary: area under the EER curve, GATR vs random order, with 95% CI; window-edge check.
- `perturbation_curves.png`
  EER as more frames are replaced with noise, GATR vs random order.
- `map_metrics.csv`
  AD, AI, AG and Fid-In of the GATR maps on dev and test.
- `rcq_speech.csv`
  How much relevance GATR gives to speech vs non-speech frames (RCQ).
- `limits.json`
  The RCQ values in one file.
- `example_bona_fide_correct.png`, `example_bona_fide_wrong.png`, `example_spoof_correct.png`, `example_spoof_wrong.png`
  GATR maps on four final-test clips (correct and wrong decisions).
