"""Train one LightGBM model per time slice and draw the baseline read-time curve.

Run from the repo root, after 01_build_data.py:
    python scripts/02_train_baseline.py

Writes:
    data/processed/features_t{t}.parquet       one row per play per slice
    outputs/models/lgbm_t{t}.txt / .json        trained models
    outputs/baseline_read_time_curve.csv        test metrics per slice
    outputs/figures/baseline_read_time_curve.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.evaluate import coverage_metrics, man_zone_metrics, plot_read_time_curve  # noqa: E402
from src.features import build_features, feature_columns, frame_metrics, prepare_plays  # noqa: E402
from src.load import available_weeks  # noqa: E402
from src.models.baseline import man_classes, p_man, save_baseline, train_baseline  # noqa: E402
from src.split import split_by_week  # noqa: E402


def main():
    cfg = load_config()
    proc, out = cfg["paths"]["processed"], cfg["paths"]["outputs"]
    plays = prepare_plays(pd.read_parquet(proc / "plays_clean.parquet"))

    print("Computing per-defender frame metrics...")
    max_slice = max(cfg["time_slices"])
    parts = []
    for w in available_weeks(cfg):
        tr = pd.read_parquet(proc / f"tracking_clean_week_{w}.parquet")
        parts.append(frame_metrics(tr[tr["t"] <= max_slice]))
    fm = pd.concat(parts, ignore_index=True)

    rows = []
    for t in cfg["time_slices"]:
        df = build_features(fm, plays, t)
        df = df[df["coverage"].notna()]
        df.to_parquet(proc / f"features_t{t}.parquet", index=False)
        s = split_by_week(df, cfg)
        cols = feature_columns(df)

        model = train_baseline(s["train"][cols], s["train"]["coverage"],
                               s["val"][cols], s["val"]["coverage"], seed=cfg["seed"])
        man_labels = man_classes(s["train"])
        save_baseline(model, t, out / "models", man_labels)

        test = s["test"]
        probs = model.predict_proba(test[cols])
        res = {"t": t, "n_test": len(test), "n_trees": model.best_iteration_}
        res |= coverage_metrics(test["coverage"], probs, model.classes_)
        res |= man_zone_metrics(test["is_man"], p_man(probs, model.classes_, man_labels))
        rows.append(res)
        print(f"t={t:2d} ({t / 10:.1f}s)  n_test={len(test):,}  man/zone bal acc {res['mz_bal_acc']:.3f}"
              f"  coverage bal acc {res['cov_bal_acc']:.3f}  top-2 {res['cov_top2']:.3f}")

    curve = pd.DataFrame(rows)
    curve.to_csv(out / "baseline_read_time_curve.csv", index=False)
    plot_read_time_curve(curve, out / "figures" / "baseline_read_time_curve.png")
    print("\n" + curve.round(3).to_string(index=False))
    print(f"\nSaved {out / 'figures' / 'baseline_read_time_curve.png'}")


if __name__ == "__main__":
    main()
