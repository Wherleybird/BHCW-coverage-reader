"""Turn raw plays + tracking into clean, labeled, snap-aligned data (BDB 2026 format).

After cleaning:
  - only plays with a man/zone and coverage label are kept (no plays wiped out by penalty)
  - every play is flipped so the offense moves toward increasing x
  - every frame has t = frames since the snap (t = 5 means 0.5 s after the snap)
  - every row has `side` ('offense' or 'defense') and `los_x`, the line of scrimmage

The 2026 tracking has no ball rows and no linemen: only coverage defenders, route
runners and the passer.
"""
import pandas as pd

FIELD_LENGTH = 120.0
FIELD_WIDTH = 160.0 / 3.0
MAN_ZONE = {"MAN_COVERAGE": 1, "ZONE_COVERAGE": 0}
KEYS = ["game_id", "play_id"]


def filter_pass_plays(plays, coverage_map=None):
    """Keep plays with a man/zone and coverage label. Adds `is_man` and `coverage` columns.

    If coverage_map is given, `coverage` is the mapped label (NaN = not used for the 8-way task).
    """
    keep = plays["team_coverage_man_zone"].isin(MAN_ZONE) & plays["team_coverage_type"].notna()
    if "play_nullified_by_penalty" in plays:
        keep &= plays["play_nullified_by_penalty"].ne("Y")
    out = plays.loc[keep].copy()
    out["is_man"] = out["team_coverage_man_zone"].map(MAN_ZONE).astype("int8")
    if coverage_map:
        out["coverage"] = out["team_coverage_type"].map(coverage_map)
    else:
        out["coverage"] = out["team_coverage_type"]
    return out


def normalize_direction(tracking):
    """Flip plays moving left so the offense always moves toward increasing x.

    Also adds `los_x`, the line of scrimmage in the flipped coordinates.
    """
    df = tracking.copy()
    left = (df["play_direction"] == "left").to_numpy()
    df.loc[left, "x"] = FIELD_LENGTH - df.loc[left, "x"]
    df.loc[left, "y"] = FIELD_WIDTH - df.loc[left, "y"]
    for col in ("o", "dir"):
        df.loc[left, col] = (df.loc[left, col] + 180.0) % 360.0
    los = df["absolute_yardline_number"].astype("float32")
    df["los_x"] = los.where(~left, FIELD_LENGTH - los)
    return df.drop(columns="absolute_yardline_number")


def add_snap_time(tracking):
    """Add `t` = frames since the snap. In the 2026 data each play's first frame is the snap."""
    df = tracking.copy()
    first = df.groupby(KEYS)["frame_id"].transform("min")
    df["t"] = (df["frame_id"] - first).astype("int16")
    return df


def add_side(tracking):
    """Add `side`: 'offense' or 'defense'."""
    df = tracking.copy()
    df["side"] = df["player_side"].astype(str).str.lower().astype("category")
    return df


def clean_week(tracking, plays_clean, max_t=30):
    """Full cleaning for one week of tracking, using already-filtered plays."""
    labels = plays_clean[KEYS + ["is_man", "coverage", "defensive_team"]]
    df = tracking.merge(labels, on=KEYS, how="inner")
    df = normalize_direction(df)
    df = add_snap_time(df)
    df = df[df["t"] <= max_t]
    df = add_side(df)
    return df.sort_values(KEYS + ["frame_id", "side", "nfl_id"]).reset_index(drop=True)
