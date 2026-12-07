# Training runs

One folder per run, named `<encoder>__<method>__<recipe>__<learning rate>__<seed>`.
The main model is `xlsr300m__wpt__ftrecipe__lr0.0001__seed42`.

| Folder | Run |
|---|---|
| `xlsr300m__wpt__ftrecipe__lr0.0001__seed42` | XLS-R 300M + WPT, lr 1e-4 (main model) |
| `xlsr300m__wpt__ftrecipe__lr1e-05__seed42` | XLS-R + WPT, lr 1e-5 (learning-rate search) |
| `xlsr300m__wpt__ftrecipe__lr1e-06__seed42` | XLS-R + WPT, lr 1e-6 (learning-rate search) |
| `xlsr300m__head__ftrecipe__lr0.0001__seed42` | XLS-R, AASIST head only |
| `xlsr300m__lora_r8__ftrecipe__lr0.0001__seed42` | XLS-R + LoRA r = 8 |
| `xlsr300m__partial6__ftrecipe__lr0.0001_enc1e-05__seed42` | XLS-R, last 6 layers fine-tuned |
| `xlsr300m__fullft` | XLS-R, full fine-tuning |
| `wavlm_large__wpt__ftrecipe__lr0.0001__seed42` | WavLM Large + WPT |
| `wavlm_large__fullft` | WavLM Large, full fine-tuning |

Files in each run folder:

- `config.json`
  Settings of the run (model, method, learning rate, preprocessing, seed).
- `train_log.csv`
  One row per epoch: loss, dev EER, dev-test EER and time.
- `train_done.json`
  Best epoch (chosen on dev) and its EERs.
- `metrics.json`
  Dev and dev-test EER of the best epoch, and the threshold fixed on dev-test.
- `dev_scores.csv`, `track-1_development_test_scores.csv`
  Score of every clip (higher = more bona fide).
- `track-1_test_scores.csv` or `final_test_scores.csv`
  Score of every final-test clip.
- `final_test_metrics.json` or `devtest_metrics.json`
  Final-test (or dev-test) EER, AUC, accuracy, FRR and FAR at the fixed threshold.
- `emissions_train.csv`, `emissions_eval.csv`, `emissions_final_test.csv`
  Energy and CO2 measured with CodeCarbon.

Other files:

- `summary/`
  Tables that compare the runs (see the README inside).
- `check_scores.py`
  Recomputes the EER of a run from its score files.
