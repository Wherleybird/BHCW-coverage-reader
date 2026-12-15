"""Who gave it away: which defender's movement revealed the coverage.

For each play we pick the moment to explain (when the model locks in), then
replay the play once per defender with that defender frozen at his snap spot
(same position and facing, no movement). The model is re-run on each replay.
The defender whose freeze drops the model's confidence in its call the most
is the one whose movement gave the coverage away.

This is a counterfactual on the model, not proof of what a coach would say:
check the interesting ones on film.
"""
import numpy as np
import pandas as pd

from src.clean import KEYS
from src.features import MID_Y, MIRROR_VEL, build_features, feature_columns, frame_metrics
from src.models.baseline import load_baseline
from src.predict import lock_in_times

PERTURB = 100        # perturbed play_id = play_id * PERTURB + k  (k = 0 is the real play)
MIN_EXPLAIN_T = 3    # explain at 0.3 s or later: before that nobody has moved much


def explain_slices(preds, slices, threshold=0.8):
    """Slice to explain per play: the lock-in slice (at least MIN_EXPLAIN_T); last slice if it never locks."""
    lock = lock_in_times(preds, threshold)
    # Only the slices each play actually reached (a quick throw ends before 1.5 s)
    avail = preds[preds["t"].isin(slices)].groupby(["game_id", "play_id"])["t"].apply(sorted)

    def pick(key):
        ts, t = avail[key], lock[key]
        if pd.isna(t):
            return ts[-1]
        later = [s for s in ts if s >= max(t, MIN_EXPLAIN_T)]
        return later[0] if later else ts[-1]
    return pd.Series({k: pick(k) for k in lock.index}, name="t_explain").rename_axis(["game_id", "play_id"])


def _replays(track):
    """Copies of each play: k=0 untouched, k=1..n with defender k frozen at his snap spot."""
    defs = (track.loc[track["side"] == "defense", KEYS + ["nfl_id"]].drop_duplicates()
            .rename(columns={"nfl_id": "frozen_id"}))
    defs["k"] = defs.groupby(KEYS).cumcount() + 1
    real = track.assign(k=0, frozen_id=-1)
    rep = track.merge(defs, on=KEYS)

    snap = (track.loc[track["t"] == 0, KEYS + ["nfl_id", "x", "y", "dir", "o"]]
            .rename(columns={"x": "x_s", "y": "y_s", "dir": "dir_s", "o": "o_s"}))
    rep = rep.merge(snap, on=KEYS + ["nfl_id"], how="left")
    frz = ((rep["nfl_id"] == rep["frozen_id"]) & (rep["t"] > 0)).to_numpy()
    for c in ("x", "y", "dir", "o"):
        rep.loc[frz, c] = rep.loc[frz, f"{c}_s"]
    rep.loc[frz, ["s", "a"]] = 0.0
    rep = rep.drop(columns=["x_s", "y_s", "dir_s", "o_s"])

    out = pd.concat([real, rep], ignore_index=True)
    out["orig_play_id"] = out["play_id"]
    out["play_id"] = out["play_id"].astype("int64") * PERTURB + out["k"]
    return out


def describe_tell(r):
    """Plain-English summary of what a defender did between the snap and time t."""
    if r["vel_diff"] < MIRROR_VEL and r["rec_dist"] < 3:
        return "ran stride for stride with his receiver"
    # Where he's been plus where he's heading: movement so far + half a second at his current velocity.
    # Early in the play defenders have barely moved, but their speed and direction already tell.
    lateral = abs(r["y0"] - MID_Y) - abs(r["y"] - MID_Y)  # + = moved toward the middle
    deeper = r["d_depth"] + 0.5 * r["vx"]
    inward = lateral + 0.5 * r["v_to_mid"]
    # Each movement scored against what counts as notable for it; the biggest one wins
    moves = {
        "bailed deep": deeper / 1.5,
        "drove downhill": -deeper / 1.0,
        "rotated toward the middle": inward / 1.5,
        "widened toward the sideline": -inward / 1.5,
    }
    text, score = max(moves.items(), key=lambda kv: kv[1])
    if score >= 1:
        return text
    if r["hip_to_qb"] < 60:
        return "sat square, reading the QB"
    return "held his spot"


def explain_slice(track, plays_ctx, t, models_dir):
    """Key defender for every play in `track`, explained at slice t."""
    track = track[track["t"] <= t]
    rep = _replays(track)
    fm = frame_metrics(rep.drop(columns=["k", "frozen_id", "orig_play_id"]))

    ids = rep[KEYS + ["orig_play_id", "k", "frozen_id"]].drop_duplicates(KEYS)
    ctx = ids.merge(plays_ctx.rename(columns={"play_id": "orig_play_id"}), on=["game_id", "orig_play_id"])
    feats = build_features(fm, ctx, t).merge(ids, on=KEYS)

    booster, classes, _ = load_baseline(t, models_dir)
    probs = booster.predict(feats[feature_columns(feats.drop(columns=["orig_play_id", "k", "frozen_id"]))])

    # Every replay is scored on the real play's top class
    real = (feats["k"] == 0).to_numpy()
    real_top = pd.Series(probs[real].argmax(axis=1),
                         index=pd.MultiIndex.from_frame(feats.loc[real, ["game_id", "orig_play_id"]]))
    feats["top_idx"] = real_top.reindex(pd.MultiIndex.from_frame(feats[["game_id", "orig_play_id"]])).to_numpy()
    feats["p_top"] = probs[np.arange(len(feats)), feats["top_idx"].to_numpy()]

    base = feats.loc[real, ["game_id", "orig_play_id", "p_top", "top_idx"]].rename(columns={"p_top": "p_real"})
    alt = feats.loc[~real, ["game_id", "orig_play_id", "frozen_id", "p_top"]].merge(base, on=["game_id", "orig_play_id"])
    alt["drop"] = alt["p_real"] - alt["p_top"]
    key = alt.sort_values("drop", ascending=False).drop_duplicates(["game_id", "orig_play_id"])

    # What did the key defender do? Use the real play's metrics at time t.
    fm_real = fm[(fm["play_id"] % PERTURB == 0) & (fm["t"] == t)].copy()
    fm_real["orig_play_id"] = fm_real["play_id"] // PERTURB
    key = key.merge(fm_real.rename(columns={"nfl_id": "frozen_id"}), on=["game_id", "orig_play_id", "frozen_id"],
                    how="left")
    who = track[["game_id", "play_id", "nfl_id", "player_position"] +
                (["player_name"] if "player_name" in track else [])].drop_duplicates(KEYS + ["nfl_id"])
    key = key.merge(who.rename(columns={"play_id": "orig_play_id", "nfl_id": "frozen_id"}),
                    on=["game_id", "orig_play_id", "frozen_id"], how="left")

    return pd.DataFrame({
        "game_id": key["game_id"].to_numpy(),
        "play_id": key["orig_play_id"].astype("int32").to_numpy(),
        "t_explain": t,
        "explained_coverage": classes[key["top_idx"].to_numpy()],
        "key_defender_nfl_id": key["frozen_id"].astype("int32").to_numpy(),
        "key_position": key["player_position"].astype(str).to_numpy(),
        "key_name": key["player_name"].astype(str).to_numpy() if "player_name" in key else "",
        "p_real": key["p_real"].astype("float32").to_numpy(),
        "p_frozen": key["p_top"].astype("float32").to_numpy(),
        "drop": key["drop"].astype("float32").to_numpy(),
        "tell": [describe_tell(r) for _, r in key.iterrows()],
    })


def key_defenders(tracking, plays_ctx, preds, slices, models_dir):
    """Run explain_slice for every play, grouped by the slice each play is explained at."""
    t_exp = explain_slices(preds, slices).reset_index()
    out = []
    for t, grp in t_exp.groupby("t_explain"):
        tr = tracking.merge(grp[KEYS], on=KEYS)
        if len(tr):
            out.append(explain_slice(tr, plays_ctx, int(t), models_dir))
    return pd.concat(out, ignore_index=True)
