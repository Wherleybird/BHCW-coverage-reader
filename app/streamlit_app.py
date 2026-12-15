"""Coverage Reader app: pick a play, watch it, and see when the model reads the coverage.

Run from the repo root:
    streamlit run app/streamlit_app.py

Needs data/processed/ (scripts 01, 02) and outputs/predictions/predictions.parquet (script 04).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from field import animate_play, coverage_label, probability_timeline  # noqa: E402
from src.config import load_config  # noqa: E402
from src.predict import lock_in_time, lock_in_times  # noqa: E402

st.set_page_config(page_title="Coverage Reader", layout="wide")
cfg = load_config()
PLAY_COLS = ["game_id", "play_id", "week", "quarter", "game_clock", "down", "yards_to_go",
             "possession_team", "defensive_team", "play_description", "team_coverage_type"]


@st.cache_data
def load_predictions():
    return pd.read_parquet(cfg["paths"]["outputs"] / "predictions" / "predictions.parquet")


@st.cache_data
def load_key_defenders():
    path = cfg["paths"]["outputs"] / "predictions" / "key_defenders.parquet"
    return pd.read_parquet(path).set_index(["game_id", "play_id"]) if path.exists() else None


@st.cache_data
def load_plays():
    return pd.read_parquet(cfg["paths"]["processed"] / "plays_clean.parquet", columns=PLAY_COLS)


@st.cache_data
def load_week(week):
    cols = ["game_id", "play_id", "t", "nfl_id", "side", "player_role", "player_position",
            "player_name", "x", "y", "los_x"]
    return pd.read_parquet(cfg["paths"]["processed"] / f"tracking_clean_week_{week}.parquet", columns=cols)


@st.cache_data
def play_summary(preds):
    """One row per play: final call, and when the model locked in."""
    last = (preds.sort_values("t").groupby(["game_id", "play_id"]).tail(1)
            [["game_id", "play_id", "split", "pred_coverage", "true_coverage"]]
            .rename(columns={"pred_coverage": "pred_final"}))
    lock = lock_in_times(preds, 0.8).reset_index()
    return last.merge(lock, on=["game_id", "play_id"], how="left")


try:
    preds, plays = load_predictions(), load_plays()
except FileNotFoundError:
    st.error("No predictions yet. Run scripts 01_build_data.py, 02_train_baseline.py and "
             "04_make_outputs.py first.")
    st.stop()

summary = play_summary(preds).merge(plays, on=["game_id", "play_id"])

# ---------- Sidebar: choose a play ----------
st.sidebar.header("Pick a play")
split = st.sidebar.radio("Plays", ["test", "val", "train"], index=0,
                         help="Test plays were never seen in training. Use these for honest demos.")
pool = summary[summary["split"] == split]
team = st.sidebar.selectbox("Defense", ["All"] + sorted(pool["defensive_team"].unique()))
if team != "All":
    pool = pool[pool["defensive_team"] == team]
cov = st.sidebar.selectbox("True coverage", ["All"] + sorted(pool["true_coverage"].unique()),
                           format_func=lambda c: c if c == "All" else coverage_label(c.lower()))
if cov != "All":
    pool = pool[pool["true_coverage"] == cov]
result = st.sidebar.radio("Model result", ["Any", "Correct", "Wrong"], horizontal=True)
if result != "Any":
    pool = pool[(pool["pred_final"] == pool["true_coverage"]) == (result == "Correct")]

if pool.empty:
    st.warning("No plays match these filters.")
    st.stop()

pool = pool.sort_values(["week", "game_id", "play_id"])
labels = {
    (r.game_id, r.play_id): f"Wk {r.week} · {r.possession_team} vs {r.defensive_team} · Q{r.quarter} "
                            f"{r.game_clock} · {int(r.down)}&{int(r.yards_to_go)}"
    for r in pool.itertuples()
}
if st.sidebar.button("🎲 Random play"):
    st.session_state["play"] = pool.sample(1)[["game_id", "play_id"]].iloc[0].tolist()
keys = list(labels)
default = tuple(st.session_state.get("play", keys[0]))
choice = st.sidebar.selectbox(f"Play ({len(keys):,})", keys, index=keys.index(default) if default in keys else 0,
                              format_func=labels.get)
game_id, play_id = choice

# ---------- Main view ----------
info = summary[(summary["game_id"] == game_id) & (summary["play_id"] == play_id)].iloc[0]
play_preds = preds[(preds["game_id"] == game_id) & (preds["play_id"] == play_id)]
week_df = load_week(int(info["week"]))
track = week_df[(week_df["game_id"] == game_id) & (week_df["play_id"] == play_id)]

st.title("Coverage Reader")
st.caption(info["play_description"])

lock_t = info["lock_t"]
lock_t = None if pd.isna(lock_t) else int(lock_t)
lock_man = lock_in_time(play_preds, 0.8, col="p_man")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model's final call", coverage_label(info["pred_final"].lower()))
c2.metric("Coverage locked in", "never (stayed unsure)" if lock_t is None else f"{lock_t / 10:.1f}s after snap")
c3.metric("Man/zone locked in", "never" if lock_man is None else f"{lock_man / 10:.1f}s after snap")
with c4:
    reveal = st.toggle("Reveal true coverage")
    if reveal:
        right = info["pred_final"] == info["true_coverage"]
        st.metric("True coverage", coverage_label(info["true_coverage"].lower()),
                  "model correct" if right else "model wrong", delta_color="normal" if right else "inverse")

key = None
kd_all = load_key_defenders()
if kd_all is not None and (game_id, play_id) in kd_all.index:
    kd = kd_all.loc[(game_id, play_id)]
    who = f"{kd['key_position']} {kd['key_name']}"
    key = {"nfl_id": int(kd["key_defender_nfl_id"]), "t": int(kd["t_explain"]),
           "label": f"Gave it away: {who} {kd['tell']}"}
    cov_name = coverage_label(str(kd["explained_coverage"]).lower())
    st.info(f"**Gave it away: {who}** {kd['tell']} by {kd['t_explain'] / 10:.1f}s. "
            f"Freeze him at his snap spot and the model's {cov_name} confidence drops from "
            f"{kd['p_real']:.0%} to {kd['p_frozen']:.0%}.")

los_x = float(track["los_x"].iloc[0])
st.plotly_chart(animate_play(track, play_preds, los_x, los_x + float(info["yards_to_go"]), lock_t, key),
                width="stretch")
st.plotly_chart(probability_timeline(play_preds), width="stretch")

with st.expander("How fast does the model read coverages? (test set)"):
    img = cfg["paths"]["outputs"] / "figures" / "baseline_read_time_curve.png"
    if img.exists():
        st.image(str(img))
    st.markdown("The model is retrained at each moment after the snap, using only what it could have "
                "seen up to then. Blue = line of scrimmage, yellow = first-down line, white ring = QB.")
