"""Write the files the app reads.

Run from the repo root, after 02_train_baseline.py:
    python scripts/04_make_outputs.py

Writes:
    outputs/predictions/predictions.parquet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.predict import write_predictions  # noqa: E402


def main():
    cfg = load_config()
    preds, path = write_predictions(cfg)
    n_plays = preds[["game_id", "play_id"]].drop_duplicates().shape[0]
    print(f"Wrote {len(preds):,} rows ({n_plays:,} plays x {preds['t'].nunique()} slices) -> {path}")
    print(preds.groupby("split")[["game_id", "play_id"]].apply(lambda d: d.drop_duplicates().shape[0])
          .rename("plays").to_string())
    test = preds[(preds["split"] == "test") & (preds["t"] == 5)]
    acc = (test["pred_coverage"] == test["true_coverage"]).mean()
    print(f"\nCheck: test accuracy at t=5 from the file = {acc:.3f} (should match 02's cov_acc 0.687)")


if __name__ == "__main__":
    main()
