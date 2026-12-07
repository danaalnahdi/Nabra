# Data analysis (part A of the notebook)

- `manifests/`
  Clean list of clips for every split (see the README inside).
- `manifest_summary.csv`
  Clips per split: rows, flagged, dropped, kept, bona fide and spoof.
- `data_issues.csv`
  Clips with a problem (too long or short, silent, duplicate, clipped) and whether they were dropped.
- `split_statistics.csv`
  Size of each split: clips, hours, bona fide / spoof, gender and dialect shares.
- `acoustic_features.csv`
  Duration, loudness (RMS dB), leading and trailing silence and estimated SNR of each clip.
- `shortcut_audit.csv`
  EER when one simple feature (duration, silence, loudness, ...) is used alone as the score, per split (about 50% = no shortcut).
- `silence_by_dialect_gender.csv`
  Leading and trailing silence of bona fide vs spoof clips, by dialect and gender.
- `preprocessing_config.json`
  Dataset revision, label coding (1 = bona fide, 0 = spoof) and the preprocessing settings used for training.
