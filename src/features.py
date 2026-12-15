"""Hand-built features for the baseline model: one row per play at time t.

Two steps:
  1. frame_metrics(tracking) computes, once, one row per defender per frame with
     the man/zone signals (nearest receiver, velocity match, hips vs. QB, depth,
     movement since the snap).
  2. build_features(fm, plays, t) turns that into one row per play using only
     frames 0..t, so the model at time t never sees the future.

Angles follow the NFL convention: 0 deg points toward +y, 90 deg toward +x
(the offense's direction after normalize_direction).

Note: the 2026 data only includes defenders who dropped into coverage, and that
was decided after the play. So raw defender counts would hint at blitzes
(e.g. Cover 0). Features here use means, fractions and the deepest/widest
players rather than the number of defenders.
"""
import numpy as np
import pandas as pd

from src.clean import FIELD_WIDTH, KEYS

MID_Y = FIELD_WIDTH / 2
DEEP = 10.0          # yards past the line of scrimmage to count as a deep defender
MIRROR_VEL = 1.5     # yd/s velocity difference under which a defender "mirrors" his receiver
FRAME_KEYS = KEYS + ["frame_id"]

CONTEXT_NUM = ["down", "yards_to_go", "quarter", "los_x", "defenders_in_the_box", "score_diff"]
CONTEXT_CAT = ["offense_formation", "receiver_alignment"]


def _add_velocity(df):
    rad = np.deg2rad(df["dir"].to_numpy())
    df["vx"] = (df["s"] * np.sin(rad)).astype("float32")
    df["vy"] = (df["s"] * np.cos(rad)).astype("float32")
    return df


def _angle_diff(a, b):
    """Smallest absolute difference between two angles in degrees (0..180)."""
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def frame_metrics(tracking):
    """One row per defender per frame with man/zone signals."""
    df = _add_velocity(tracking[FRAME_KEYS + [
        "t", "nfl_id", "side", "player_role", "x", "y", "s", "dir", "o", "los_x",
    ]].copy())
    df["depth"] = df["x"] - df["los_x"]

    receivers = df.loc[(df["side"] == "offense") & (df["player_role"] != "Passer"),
                       FRAME_KEYS + ["x", "y", "vx", "vy"]]
    qb = (df.loc[df["player_role"] == "Passer", FRAME_KEYS + ["x", "y"]]
          .drop_duplicates(FRAME_KEYS)
          .rename(columns={"x": "qb_x", "y": "qb_y"}))
    d = df.loc[df["side"] == "defense"].drop(columns=["side", "player_role"])

    # Nearest receiver to each defender in each frame
    m = d.merge(receivers, on=FRAME_KEYS, suffixes=("", "_r"))
    m["rec_dist"] = np.hypot(m["x"] - m["x_r"], m["y"] - m["y_r"])
    m = m.sort_values("rec_dist").drop_duplicates(FRAME_KEYS + ["nfl_id"])
    m["vel_diff"] = np.hypot(m["vx"] - m["vx_r"], m["vy"] - m["vy_r"])
    m["cushion"] = m["x"] - m["x_r"]
    # Positive = defender is inside (closer to the middle of the field) of his receiver
    m["leverage"] = np.abs(m["y_r"] - MID_Y) - np.abs(m["y"] - MID_Y)
    m = m.drop(columns=["x_r", "y_r", "vx_r", "vy_r"])

    # Are the hips (orientation) facing the QB?
    m = m.merge(qb, on=FRAME_KEYS, how="left")
    bearing = np.degrees(np.arctan2(m["qb_x"] - m["x"], m["qb_y"] - m["y"])) % 360.0
    m["hip_to_qb"] = _angle_diff(m["o"], bearing)
    m = m.drop(columns=["qb_x", "qb_y"])

    # Movement since the snap
    snap = m.loc[m["t"] == 0, KEYS + ["nfl_id", "x", "y", "depth"]].rename(
        columns={"x": "x0", "y": "y0", "depth": "depth0"})
    m = m.merge(snap, on=KEYS + ["nfl_id"], how="left")
    m["disp"] = np.hypot(m["x"] - m["x0"], m["y"] - m["y0"])
    m["d_depth"] = m["depth"] - m["depth0"]
    # Speed toward the middle of the field (positive = closing to the middle)
    m["v_to_mid"] = -m["vy"] * np.sign(m["y"] - MID_Y)
    m["wide0"] = np.abs(m["y0"] - MID_Y)
    return m.sort_values(FRAME_KEYS + ["nfl_id"]).reset_index(drop=True)


def _deep_pair(cur):
    """Depth and spacing of the two deepest defenders."""
    top = cur.sort_values("depth", ascending=False).groupby(KEYS).head(2)
    top["rank"] = top.groupby(KEYS).cumcount() + 1
    w = top.pivot_table(index=KEYS, columns="rank", values=["depth", "y", "v_to_mid"])
    w.columns = [f"deep{r}_{c}" for c, r in w.columns]
    out = pd.DataFrame(index=w.index)
    out["deep1_depth"] = w.get("deep1_depth")
    out["deep2_depth"] = w.get("deep2_depth")
    out["deep1_off_mid"] = np.abs(w.get("deep1_y") - MID_Y)
    out["deep_y_spread"] = np.abs(w.get("deep1_y") - w.get("deep2_y"))
    out["deep1_v_to_mid"] = w.get("deep1_v_to_mid")
    out["deep2_v_to_mid"] = w.get("deep2_v_to_mid")
    return out


def _corners(cur):
    """The two defenders lined up widest at the snap: cushion, leverage, hips, mirroring."""
    top = cur.sort_values("wide0", ascending=False).groupby(KEYS).head(2)
    top["rank"] = top.groupby(KEYS).cumcount() + 1
    cols = ["cushion", "leverage", "hip_to_qb", "vel_diff", "rec_dist", "d_depth"]
    w = top.pivot_table(index=KEYS, columns="rank", values=cols)
    w.columns = [f"cb{r}_{c}" for c, r in w.columns]
    return w


def build_features(fm, plays, t):
    """One row per play at time t, plus labels. Plays that ended before t are left out."""
    cur = fm[fm["t"] == t]
    window = fm[(fm["t"] <= t) & (fm["t"] >= min(t, 1))]
    g = cur.groupby(KEYS)

    feats = pd.DataFrame({
        "deep_frac": g["depth"].apply(lambda s: (s > DEEP).mean()),
        "depth_mean": g["depth"].mean(),
        "hip_to_qb_mean": g["hip_to_qb"].mean(),
        "face_qb_frac": g["hip_to_qb"].apply(lambda s: (s < 60).mean()),
        "vel_diff_mean": g["vel_diff"].mean(),
        "vel_diff_min": g["vel_diff"].min(),
        "rec_dist_mean": g["rec_dist"].mean(),
        "tight_frac": g["rec_dist"].apply(lambda s: (s < 3).mean()),
        "disp_mean": g["disp"].mean(),
        "disp_max": g["disp"].max(),
        "d_depth_mean": g["d_depth"].mean(),
    })

    # Deep-safety shell at the snap and how it changed (rotation = disguise signal)
    snap = fm[fm["t"] == 0]
    shell0 = _deep_pair(snap).add_suffix("_snap")
    feats = feats.join(_deep_pair(cur)).join(shell0[["deep1_depth_snap", "deep1_off_mid_snap",
                                                     "deep_y_spread_snap"]])
    feats["deep_frac_snap"] = snap.groupby(KEYS)["depth"].apply(lambda s: (s > DEEP).mean())
    feats["deep_y_spread_change"] = feats["deep_y_spread"] - feats["deep_y_spread_snap"]

    # Mirroring over the whole window, not just one frame
    per_def = window.groupby(KEYS + ["nfl_id"])[["vel_diff", "rec_dist"]].mean()
    mirror = (per_def["vel_diff"] < MIRROR_VEL) & (per_def["rec_dist"] < 4)
    feats["mirror_frac_window"] = mirror.groupby(KEYS).mean()
    feats["vel_diff_window_mean"] = per_def["vel_diff"].groupby(KEYS).mean()

    feats = feats.join(_corners(cur)).reset_index()
    feats["t"] = t

    ctx = plays[KEYS + ["week", "defensive_team", "is_man", "coverage"]
                + [c for c in CONTEXT_NUM + CONTEXT_CAT if c in plays]]
    return feats.merge(ctx, on=KEYS, how="left")


def prepare_plays(plays_clean):
    """Add derived context columns and fix category levels so every split shares them."""
    p = plays_clean.copy()
    p["los_x"] = np.where(p["yardline_side"] == p["possession_team"],
                          10 + p["yardline_number"], 110 - p["yardline_number"])
    home = p["possession_team"] == p["home_team_abbr"]
    p["score_diff"] = np.where(home, 1, -1) * (p["pre_snap_home_score"] - p["pre_snap_visitor_score"])
    for c in CONTEXT_CAT:
        p[c] = p[c].astype("category")
    return p


def feature_columns(df):
    """Every model input column (excludes ids, labels and the split key)."""
    drop = set(KEYS) | {"t", "week", "defensive_team", "is_man", "coverage"}
    return [c for c in df.columns if c not in drop]
