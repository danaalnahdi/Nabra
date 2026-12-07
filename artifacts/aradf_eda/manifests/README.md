# Manifests

One row per clip: id, label (1 = bona fide, 0 = spoof), dialect, gender, duration, path, and `keep` (False = dropped in the data check).

- `train.csv`
  Training split.
- `dev.csv`
  Development split, used to choose the epoch.
- `track-1_development_test.csv`
  Track 1 dev-test, used to fix the decision threshold.
- `track-1_test.csv`
  Track 1 final test (144,210 clips). Dialect and gender are "unknown" here; the official labels are read from Hugging Face in part E.
- `track-2_development_test.csv`
  Track 2 dev-test (not used for training or results).
- `track-2_test.csv`
  Track 2 final test (not used).
