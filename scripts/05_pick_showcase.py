"""Rank test plays for the highlight clip, and look up specific plays.

Run from the repo root, after 04_make_outputs.py:
    python scripts/05_pick_showcase.py                 # top 25 -> outputs/showcase.csv
    python scripts/05_pick_showcase.py --find DET KC   # every play with both teams
    python scripts/05_pick_showcase.py --find DET KC --text "Goff pass deep"

A good showcase play: the model is right, locks in early, one defender clearly
gave it away (big confidence drop when he's frozen), and ideally the defense
disguised it (the model's snap read was wrong and it figured it out after).
Only test plays are ranked, since the model never trained on them.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.predict import lock_in_times, prob_column  # noqa: E402

INFO_COLS = ["game_id", "play_id", "week", "game_date", "home_team_abbr", "visitor_team_abbr", "quarter",
             "game_clock", "down", "yards_to_go", "possession_team", "defensive_team", "play_description"]


def play_table(cfg):
    out = cfg["paths"]["outputs"] / "predictions"
    preds = pd.read_parquet(out / "predictions.parquet")
    kd = pd.read_parquet(out / "key_defenders.parquet")
    plays = pd.read_parquet(cfg["paths"]["processed"] / "plays_clean.parquet", columns=INFO_COLS)

    preds = preds.sort_values("t")
    # Probability of the TRUE coverage at the snap and at the last slice
    preds["p_true"] = [row[prob_column(c)] if prob_column(c) in preds else np.nan
                       for c, (_, row) in zip(preds["true_coverage"], preds.iterrows())]
    g = preds.groupby(["game_id", "play_id"])
    tab = pd.DataFrame({
        "split": g["split"].first(),
        "true_coverage": g["true_coverage"].first(),
        "pred_final": g["pred_coverage"].last(),
        "p_true_snap": g["p_true"].first(),
        "p_true_final": g["p_true"].last(),
        "last_t": g["t"].max(),
        "lock_t": lock_in_times(preds, 0.8),
    }).reset_index()
    tab = tab.merge(kd[["game_id", "play_id", "key_position", "key_name", "tell", "drop", "t_explain"]],
                    on=["game_id", "play_id"], how="left")
    tab = tab.merge(plays, on=["game_id", "play_id"], how="left")
    tab["correct"] = tab["pred_final"] == tab["true_coverage"]
    tab["disguise"] = (tab["p_true_final"] - tab["p_true_snap"]).clip(lower=0)
    tab["matchup"] = tab["visitor_team_abbr"] + " @ " + tab["home_team_abbr"]
    return tab


def score(tab):
    early = 1 - tab["lock_t"].fillna(15) / 15
    s = 0.4 * tab["drop"].clip(0, 1) + 0.35 * tab["disguise"] + 0.25 * early
    ok = tab["correct"] & tab["lock_t"].notna() & (tab["last_t"] >= 15) & (tab["split"] == "test")
    return s.where(ok, -1)


def show(df):
    cols = ["game_date", "matchup", "quarter", "game_clock", "down", "yards_to_go", "true_coverage",
            "lock_t", "key_position", "key_name", "tell", "drop", "disguise", "game_id", "play_id"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 40):
        print(df[cols].round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--find", nargs="+", metavar="TEAM", help="team abbreviations, e.g. DET KC")
    ap.add_argument("--text", help="text that appears in the play description")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()

    cfg = load_config()
    tab = play_table(cfg)

    if args.find:
        m = pd.Series(True, index=tab.index)
        for team in args.find:
            m &= (tab["home_team_abbr"] == team) | (tab["visitor_team_abbr"] == team)
        if args.text:
            m &= tab["play_description"].str.contains(args.text, case=False, na=False)
        found = tab[m].sort_values(["game_date", "quarter", "game_clock"], ascending=[True, True, False])
        print(f"{len(found)} plays with tracking found")
        show(found)
        for r in found.head(10).itertuples():
            print(f"  {r.game_id} {r.play_id}  Q{r.quarter} {r.game_clock}  {r.play_description[:110]}")
        return

    tab["score"] = score(tab)
    best = tab[tab["score"] > 0].sort_values("score", ascending=False).head(args.top)
    path = cfg["paths"]["outputs"] / "showcase.csv"
    best.to_csv(path, index=False)
    show(best)
    print(f"\nSaved {path}. Render one with: python scripts/06_render_play.py --game GAME_ID --play PLAY_ID")


if __name__ == "__main__":
    main()
