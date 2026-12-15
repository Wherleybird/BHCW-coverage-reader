"""Write the files the app reads.

Run from the repo root, after 02_train_baseline.py:
    python scripts/04_make_outputs.py

Writes:
    outputs/predictions/predictions.parquet     probabilities per play per slice
    outputs/predictions/key_defenders.parquet   who gave it away, one row per play
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.explain import key_defenders  # noqa: E402
from src.features import prepare_plays  # noqa: E402
from src.predict import write_predictions  # noqa: E402


def main():
    cfg = load_config()
    proc, out = cfg["paths"]["processed"], cfg["paths"]["outputs"]
    preds, path = write_predictions(cfg)
    n_plays = preds[["game_id", "play_id"]].drop_duplicates().shape[0]
    print(f"Wrote {len(preds):,} rows ({n_plays:,} plays x {preds['t'].nunique()} slices) -> {path}")
    test = preds[(preds["split"] == "test") & (preds["t"] == 5)]
    print(f"Check: test accuracy at t=5 = {(test['pred_coverage'] == test['true_coverage']).mean():.3f}")

    print("\nFinding who gave it away (freezing each defender in turn)...")
    plays = prepare_plays(pd.read_parquet(proc / "plays_clean.parquet"))
    kd = []
    for week in sorted(preds["week"].unique()):
        tr = pd.read_parquet(proc / f"tracking_clean_week_{week}.parquet")
        kd.append(key_defenders(tr, plays, preds[preds["week"] == week], cfg["time_slices"], out / "models"))
        print(f"  week {week}", end="\r")
    kd = pd.concat(kd, ignore_index=True)
    kd.to_parquet(out / "predictions" / "key_defenders.parquet", index=False)

    # Fill the contract column too
    preds = preds.drop(columns="key_defender_nfl_id").merge(
        kd[["game_id", "play_id", "key_defender_nfl_id"]], on=["game_id", "play_id"], how="left")
    preds["key_defender_nfl_id"] = preds["key_defender_nfl_id"].astype("Int32")
    preds.to_parquet(path, index=False)

    print(f"Wrote {len(kd):,} key defenders -> key_defenders.parquet")
    print("Most common tells:", kd["tell"].str.split().str[0].value_counts().head(6).to_dict())


if __name__ == "__main__":
    main()
