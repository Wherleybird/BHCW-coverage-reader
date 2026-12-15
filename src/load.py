"""Read the Big Data Bowl 2025 CSVs and cache them as parquet.

Expected files in data/raw/:
    games.csv, plays.csv, players.csv, player_play.csv,
    tracking_week_1.csv ... tracking_week_9.csv

The first run reads the CSVs (slow); later runs read the parquet cache (fast).
Delete data/processed/*.parquet to force a re-read.
"""
import pandas as pd

# Only the tracking columns we use. Dropping the rest roughly halves memory.
TRACKING_COLS = [
    "gameId", "playId", "nflId", "frameId", "frameType", "club",
    "playDirection", "x", "y", "s", "a", "dis", "o", "dir", "event",
]
TRACKING_DTYPES = {
    "gameId": "int64", "playId": "int32", "nflId": "float32", "frameId": "int16",
    "frameType": "category", "club": "category", "playDirection": "category",
    "x": "float32", "y": "float32", "s": "float32", "a": "float32",
    "dis": "float32", "o": "float32", "dir": "float32", "event": "category",
}


def _cached(cfg, name, read_fn):
    path = cfg["paths"]["processed"] / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = read_fn()
    df.to_parquet(path, index=False)
    return df


def _raw(cfg, filename):
    path = cfg["paths"]["raw"] / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download the Kaggle data into data/raw/.")
    return path


def load_games(cfg):
    return _cached(cfg, "games", lambda: pd.read_csv(_raw(cfg, "games.csv")))


def load_plays(cfg):
    return _cached(cfg, "plays", lambda: pd.read_csv(_raw(cfg, "plays.csv")))


def load_players(cfg):
    return _cached(cfg, "players", lambda: pd.read_csv(_raw(cfg, "players.csv")))


def load_player_play(cfg):
    return _cached(cfg, "player_play", lambda: pd.read_csv(_raw(cfg, "player_play.csv")))


def load_tracking_week(cfg, week):
    def read():
        return pd.read_csv(
            _raw(cfg, f"tracking_week_{week}.csv"),
            usecols=TRACKING_COLS,
            dtype=TRACKING_DTYPES,
        )
    return _cached(cfg, f"tracking_week_{week}", read)
