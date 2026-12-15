"""Build clean, labeled, snap-aligned tracking data for every week.

Run from the repo root:
    python scripts/01_build_data.py

Writes:
    data/processed/plays_clean.parquet
    data/processed/tracking_clean_week_{1..9}.parquet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.clean import clean_week, filter_pass_plays  # noqa: E402
from src.config import load_config  # noqa: E402
from src.load import load_games, load_plays, load_tracking_week  # noqa: E402


def main():
    cfg = load_config()
    games = load_games(cfg)
    plays = load_plays(cfg)
    plays_clean = filter_pass_plays(plays, cfg.get("coverage_map"))
    plays_clean.to_parquet(cfg["paths"]["processed"] / "plays_clean.parquet", index=False)

    print(f"Plays: {len(plays):,} total -> {len(plays_clean):,} labeled dropbacks")
    print(plays_clean["pff_manZone"].value_counts().to_string(), "\n")

    weeks = sorted(games["week"].unique())
    for week in weeks:
        tracking = load_tracking_week(cfg, week)
        clean = clean_week(
            tracking, plays_clean,
            frames_before=cfg["frames_before_snap"],
            frames_after=cfg["frames_after_snap"],
        )
        out = cfg["paths"]["processed"] / f"tracking_clean_week_{week}.parquet"
        clean.to_parquet(out, index=False)
        n_plays = clean[["gameId", "playId"]].drop_duplicates().shape[0]
        print(f"Week {week}: {len(clean):,} rows, {n_plays:,} plays -> {out.name}")


if __name__ == "__main__":
    main()
