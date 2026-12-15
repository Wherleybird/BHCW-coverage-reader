"""Write the predictions contract file the app reads.

outputs/predictions/predictions.parquet has one row per play per time slice:
    game_id, play_id, week, split, t, defensive_team,
    p_man, p_zone, p_<coverage> (one column per coverage, e.g. p_cover_3_zone),
    pred_coverage, true_coverage, is_man, key_defender_nfl_id, model_name

The app only depends on these columns, never on model internals, so the model
behind them can change (baseline -> transformer) without breaking the app.
key_defender_nfl_id is empty until explain.py exists.
"""
import numpy as np
import pandas as pd

from src.features import feature_columns
from src.models.baseline import load_baseline


def prob_column(coverage):
    return "p_" + str(coverage).lower()


def split_name(week, cfg):
    for name in ("train", "val", "test"):
        if week in cfg[f"{name}_weeks"]:
            return name
    return "unused"


def predict_baseline_slice(cfg, t):
    """Predictions for every labeled play at slice t, from the saved LightGBM model."""
    feats = pd.read_parquet(cfg["paths"]["processed"] / f"features_t{t}.parquet")
    booster, classes, man_labels = load_baseline(t, cfg["paths"]["outputs"] / "models")
    probs = booster.predict(feats[feature_columns(feats)])

    out = feats[["game_id", "play_id", "week", "t", "defensive_team", "is_man"]].copy()
    out["split"] = out["week"].map(lambda w: split_name(w, cfg))
    for i, c in enumerate(classes):
        out[prob_column(c)] = probs[:, i].astype("float32")
    man_idx = [i for i, c in enumerate(classes) if c in man_labels]
    out["p_man"] = probs[:, man_idx].sum(axis=1).astype("float32")
    out["p_zone"] = (1 - out["p_man"]).astype("float32")
    out["pred_coverage"] = classes[probs.argmax(axis=1)]
    out["true_coverage"] = feats["coverage"].astype(str).to_numpy()
    out["key_defender_nfl_id"] = pd.array([pd.NA] * len(out), dtype="Int32")
    out["model_name"] = "lgbm_baseline"
    return out


def write_predictions(cfg):
    preds = pd.concat([predict_baseline_slice(cfg, t) for t in cfg["time_slices"]], ignore_index=True)
    # A class missing from one slice's model gets probability 0, not NaN
    pcols = [c for c in preds.columns if c.startswith("p_")]
    preds[pcols] = preds[pcols].fillna(0.0)
    path = cfg["paths"]["outputs"] / "predictions" / "predictions.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.sort_values(["game_id", "play_id", "t"]).to_parquet(path, index=False)
    return preds, path


def coverage_prob_columns(preds):
    """The per-coverage probability columns (everything p_* except p_man / p_zone)."""
    return [c for c in preds.columns if c.startswith("p_") and c not in ("p_man", "p_zone")]


def lock_in_times(preds, threshold=0.8, col=None):
    """lock_in_time for every play at once. Returns a Series indexed by (game_id, play_id); NaN = never."""
    p = preds.sort_values(["game_id", "play_id", "t"])
    if col is None:
        conf = p[coverage_prob_columns(p)].max(axis=1)
    else:
        conf = np.maximum(p[col], 1 - p[col])
    keys = [p["game_id"], p["play_id"]]
    # Last slice where the model was still unsure; it locks in at the next slice after that
    last_unsure = p["t"].where(conf < threshold).groupby(keys).max()
    after = p.assign(last_unsure=last_unsure.reindex(pd.MultiIndex.from_arrays(keys)).to_numpy())
    ok = after["last_unsure"].isna() | (after["t"] > after["last_unsure"])
    return after["t"].where(ok).groupby(keys).min().rename("lock_t")


def lock_in_time(play_preds, threshold=0.8, col=None):
    """First t at which the model's top call passes `threshold` and stays there. None if never.

    col=None uses the top coverage probability; col='p_man' etc. uses one column
    (counting either side, so 'p_man' locks for confident man or confident zone).
    """
    p = play_preds.sort_values("t")
    if col is None:
        conf = p[coverage_prob_columns(p)].max(axis=1).to_numpy()
    else:
        conf = np.maximum(p[col], 1 - p[col]).to_numpy()
    above = conf >= threshold
    for i in range(len(above)):
        if above[i:].all():
            return int(p["t"].iloc[i])
    return None
