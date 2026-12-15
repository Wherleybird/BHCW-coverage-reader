"""Turn raw plays + tracking into clean, labeled, snap-aligned data.

After cleaning:
  - only dropback pass plays with a man/zone label are kept
  - every play is flipped so the offense moves toward increasing x
  - every frame has t = frames since the snap (t = 5 means 0.5 s after the snap)
  - every row says whether it is offense, defense, or the ball
"""
import numpy as np
import pandas as pd

FIELD_LENGTH = 120.0
FIELD_WIDTH = 160.0 / 3.0
SNAP_EVENTS = {"ball_snap", "snap_direct"}


def filter_pass_plays(plays, coverage_map=None):
    """Keep dropbacks with a Man or Zone label. Adds `is_man` and `coverage` columns."""
    keep = plays["pff_manZone"].isin(["Man", "Zone"]) & plays["pff_passCoverage"].notna()
    if "isDropback" in plays:
        keep &= plays["isDropback"].fillna(False).astype(bool)
    for col in ("qbSpike", "qbKneel"):
        if col in plays:
            keep &= ~plays[col].fillna(False).astype(bool)
    out = plays.loc[keep].copy()
    out["is_man"] = (out["pff_manZone"] == "Man").astype("int8")
    if coverage_map:
        out["coverage"] = out["pff_passCoverage"].map(coverage_map)  # NaN = not used for the 8-way task
    else:
        out["coverage"] = out["pff_passCoverage"]
    return out


def normalize_direction(tracking, plays=None):
    """Flip plays moving left so the offense always moves toward increasing x.

    If `plays` is given, also adds `los_x` (line of scrimmage) in the flipped frame.
    """
    df = tracking.copy()
    left = (df["playDirection"] == "left").to_numpy()
    df.loc[left, "x"] = FIELD_LENGTH - df.loc[left, "x"]
    df.loc[left, "y"] = FIELD_WIDTH - df.loc[left, "y"]
    for col in ("o", "dir"):
        df.loc[left, col] = (df.loc[left, col] + 180.0) % 360.0
    if plays is not None and "absoluteYardlineNumber" in plays:
        los = plays[["gameId", "playId", "absoluteYardlineNumber"]]
        df = df.merge(los, on=["gameId", "playId"], how="left")
        df["los_x"] = np.where(left, FIELD_LENGTH - df["absoluteYardlineNumber"], df["absoluteYardlineNumber"])
        df = df.drop(columns="absoluteYardlineNumber")
    return df


def add_snap_time(tracking):
    """Add `t` = frameId - snap frame. Plays with no snap found are dropped."""
    df = tracking
    is_snap = df["frameType"].astype(str).eq("SNAP")
    if "event" in df:
        is_snap |= df["event"].astype(str).isin(SNAP_EVENTS)
    snap = (
        df.loc[is_snap, ["gameId", "playId", "frameId"]]
        .groupby(["gameId", "playId"], as_index=False)["frameId"].min()
        .rename(columns={"frameId": "snap_frame"})
    )
    df = df.merge(snap, on=["gameId", "playId"], how="inner")
    df["t"] = (df["frameId"] - df["snap_frame"]).astype("int16")
    return df


def add_side(tracking, plays):
    """Add `side`: 'offense', 'defense' or 'ball'."""
    teams = plays[["gameId", "playId", "possessionTeam", "defensiveTeam"]]
    df = tracking.merge(teams, on=["gameId", "playId"], how="left")
    club = df["club"].astype(str)
    df["side"] = np.select(
        [club.eq("football"), club.eq(df["possessionTeam"]), club.eq(df["defensiveTeam"])],
        ["ball", "offense", "defense"],
        default="unknown",
    )
    return df.drop(columns=["possessionTeam"])


def clean_week(tracking, plays_clean, frames_before=20, frames_after=20):
    """Full cleaning for one week of tracking, using already-filtered plays."""
    keys = plays_clean[["gameId", "playId"]]
    df = tracking.merge(keys, on=["gameId", "playId"], how="inner")
    df = normalize_direction(df, plays_clean)
    df = add_snap_time(df)
    df = df[(df["t"] >= -frames_before) & (df["t"] <= frames_after)]
    df = add_side(df, plays_clean)
    labels = plays_clean[["gameId", "playId", "is_man", "coverage"]]
    df = df.merge(labels, on=["gameId", "playId"], how="left")
    return df.sort_values(["gameId", "playId", "frameId", "side", "nflId"]).reset_index(drop=True)
