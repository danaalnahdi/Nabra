# Golden set (part G of the notebook)

200 bona fide dev clips with a 0.6-1.6 s segment replaced by spoof speech of the same dialect and gender; the control uses a bona fide segment instead.

- `protocol.json`
  The test plan, written before the run.
- `golden_items.csv`
  One row per clip: host and donor ids, segment start and length, model scores, and RMA / RRA for the host, control and spliced versions.
- `maps.npz`
  GATR maps of the spliced and control versions and the true segment of every clip.
- `localization.csv`
  RMA and RRA of the spliced clips vs chance and vs the control, with 95% CI.
- `relevance_profile.png`
  Average GATR relevance around the spliced segment.
- `examples.png`
  GATR maps on example spliced clips.
