"""Read the Big Data Bowl 2026 CSVs and cache them as parquet.

Expected files in the raw folder (paths.raw in config.yaml):
    supplementary_data.csv                  one row per play, with coverage labels
    train/input_2023_w01.csv ... w18.csv    tracking from the snap until the throw

The train/output_*.csv files (positions after the throw) aren't used: they come
after the moment we're predicting, so using them would leak the answer.

The first run reads the CSVs (slow); later runs read the parquet cache (fast).
Delete data/processed/*.parquet to force a re-read.
"""
import re

import pandas as pd

# Only the tracking columns we use. Dropping the rest roughly halves memory.
TRACKING_DTYPES = {
    "game_id": "int64", "play_id": "int32", "nfl_id": "int32", "frame_id": "int16",
    "play_direction": "category", "absolute_yardline_number": "float32",
    "player_name": "category", "player_position": "category",
    "player_side": "category", "player_role": "category",
    "x": "float32", "y": "float32", "s": "float32", "a": "float32",
    "dir": "float32", "o": "float32",
}


def _cached(cfg, name, read_fn):
    path = cfg["paths"]["processed"] / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = read_fn()
    df.to_parquet(path, index=False)
    return df


def _raw(cfg, relpath):
    path = cfg["paths"]["raw"] / relpath
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See CONTRIBUTING.md, step 5 (Get the data).")
    return path


def load_plays(cfg):
    """One row per play: game/situation info plus team_coverage_type and team_coverage_man_zone."""
    return _cached(cfg, "plays", lambda: pd.read_csv(_raw(cfg, "supplementary_data.csv"), low_memory=False))


def available_weeks(cfg):
    """Weeks that have a tracking file, e.g. [1, 2, ..., 18]."""
    files = (cfg["paths"]["raw"] / "train").glob("input_2023_w*.csv")
    return sorted(int(re.search(r"w(\d+)", f.stem).group(1)) for f in files)


def load_tracking_week(cfg, week):
    """Tracking for one week, with a `week` column added."""
    def read():
        df = pd.read_csv(
            _raw(cfg, f"train/input_2023_w{week:02d}.csv"),
            usecols=list(TRACKING_DTYPES),
            dtype=TRACKING_DTYPES,
        )
        df["week"] = pd.Series(week, index=df.index, dtype="int8")
        return df
    return _cached(cfg, f"tracking_week_{week}", read)
