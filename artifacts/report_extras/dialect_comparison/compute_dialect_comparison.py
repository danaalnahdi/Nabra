"""Final-test EER per dialect for every model, and paired bootstrap differences.

Usage:
    python compute_dialect_comparison.py <test_labels.csv.gz> [out_dir]

test_labels must contain: id, label (1 = bona fide, 0 = spoof), dialect_family.
Scores are read from artifacts/results/<run>/.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "..", "results")
RUNS = {
    "XLS-R Head-only": "xlsr300m__head__ftrecipe__lr0.0001__seed42/track-1_test_scores.csv",
    "XLS-R WPT": "xlsr300m__wpt__ftrecipe__lr0.0001__seed42/track-1_test_scores.csv",
    "XLS-R LoRA": "xlsr300m__lora_r8__ftrecipe__lr0.0001__seed42/track-1_test_scores.csv",
    "XLS-R Partial FT": "xlsr300m__partial6__ftrecipe__lr0.0001_enc1e-05__seed42/track-1_test_scores.csv",
    "XLS-R Full FT": "xlsr300m__fullft/final_test_scores.csv",
    "WavLM WPT": "wavlm_large__wpt__ftrecipe__lr0.0001__seed42/track-1_test_scores.csv",
    "WavLM Full FT": "wavlm_large__fullft/final_test_scores.csv",
}
SEEN, UNSEEN = ["Gulf", "Egyptian", "MSA"], ["Levantine", "Maghrebi"]
GROUPS = ["Gulf", "Egyptian", "MSA", "Levantine", "Maghrebi", "Seen", "Unseen"]
PAIRS = [("XLS-R WPT", "WavLM WPT"), ("XLS-R Full FT", "WavLM Full FT")]
N_BOOT, SEED = 2000, 42


def eer(y, s):  # same as compute_eer in nabra_full_pipeline.ipynb
    fpr, tpr, _ = roc_curve(y, s, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2


def boot_idx(y, rng):  # label-stratified resample
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(N_BOOT):
        yield np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]


def main(labels_path, out_dir):
    meta = pd.read_csv(labels_path)[["id", "label", "dialect_family"]]
    df = meta.dropna(subset=["dialect_family"])
    for name, rel in RUNS.items():
        s = pd.read_csv(os.path.join(RESULTS, rel)).rename(columns={"score": name})
        df = df.merge(s, on="id", how="inner")
    df["group"] = np.where(df.dialect_family.isin(SEEN), "Seen", "Unseen")
    sel = {g: (df.dialect_family == g) if g not in ("Seen", "Unseen") else (df.group == g) for g in GROUPS}

    rows = []
    for g in GROUPS:
        d = df[sel[g]]; y = d.label.values
        row = {"group": g, "clips": len(d), "bona_fide": int((y == 1).sum()), "spoof": int((y == 0).sum())}
        for name in RUNS:
            row[name] = round(eer(y, d[name].values), 2)
        rows.append(row)
    eer_table = pd.DataFrame(rows)

    rows = []
    for a, b in PAIRS:
        for g in GROUPS:
            d = df[sel[g]]; y = d.label.values; sa, sb = d[a].values, d[b].values
            rng = np.random.default_rng(SEED)
            ea, eb, diffs = [], [], []
            for idx in boot_idx(y, rng):
                x, z = eer(y[idx], sa[idx]), eer(y[idx], sb[idx])
                ea.append(x); eb.append(z); diffs.append(x - z)
            rows.append({
                "comparison": f"{a} - {b}", "group": g,
                "eer_a": round(eer(y, sa), 2), "eer_a_95ci": str(np.round(np.percentile(ea, [2.5, 97.5]), 2).tolist()),
                "eer_b": round(eer(y, sb), 2), "eer_b_95ci": str(np.round(np.percentile(eb, [2.5, 97.5]), 2).tolist()),
                "diff": round(eer(y, sa) - eer(y, sb), 2),
                "diff_95ci": str(np.round(np.percentile(diffs, [2.5, 97.5]), 2).tolist()),
            })
            print(rows[-1], flush=True)
    diff_table = pd.DataFrame(rows)

    os.makedirs(out_dir, exist_ok=True)
    eer_table.to_csv(os.path.join(out_dir, "test_eer_by_dialect_all_models.csv"), index=False)
    diff_table.to_csv(os.path.join(out_dir, "xlsr_vs_wavlm_bootstrap_by_dialect.csv"), index=False)
    print(eer_table.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else HERE)
