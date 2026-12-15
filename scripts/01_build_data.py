"""Build clean, labeled, snap-aligned tracking data for every week (BDB 2026).

Run from the repo root:
    python scripts/01_build_data.py

Writes:
    data/processed/plays_clean.parquet
    data/processed/tracking_clean_week_{1..18}.parquet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.clean import clean_week, filter_pass_plays  # noqa: E402
from src.config import load_config  # noqa: E402
from src.load import available_weeks, load_plays, load_tracking_week  # noqa: E402


def main():
    cfg = load_config()
    plays = load_plays(cfg)
    plays_clean = filter_pass_plays(plays, cfg.get("coverage_map"))
    plays_clean.to_parquet(cfg["paths"]["processed"] / "plays_clean.parquet", index=False)

    print(f"Plays: {len(plays):,} total -> {len(plays_clean):,} labeled")
    print(plays_clean["team_coverage_man_zone"].value_counts().to_string(), "\n")

    total = 0
    for week in available_weeks(cfg):
        clean = clean_week(load_tracking_week(cfg, week), plays_clean, max_t=cfg["max_t"])
        out = cfg["paths"]["processed"] / f"tracking_clean_week_{week}.parquet"
        clean.to_parquet(out, index=False)
        n_plays = clean[["game_id", "play_id"]].drop_duplicates().shape[0]
        total += n_plays
        print(f"Week {week:2d}: {len(clean):>9,} rows, {n_plays:,} plays -> {out.name}")
    print(f"\nTotal plays with tracking: {total:,}")


if __name__ == "__main__":
    main()
