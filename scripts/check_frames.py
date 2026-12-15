"""One-off check: is BDB 2026 frame 1 the snap, and does BDB 2027 tracking have every player?"""
import pandas as pd

base = r"data\raw\bdb2026\114239_nfl_competition_files_published_analytics_final\train"
d = pd.read_csv(base + r"\input_2023_w01.csv")

print("1. Speed at frame 1 by side:")
f1 = d[d.frame_id == 1]
print(f1.groupby("player_side")["s"].describe())

print("\nQB distance from line of scrimmage at frame 1:")
qb = f1[f1.player_role == "Passer"]
print((qb.x - qb.absolute_yardline_number).abs().describe())

print("\nFrames per play:")
print(d.groupby(["game_id", "play_id"]).frame_id.max().describe())

print("\n2. Players per frame in 2027 tracking:")
g = pd.read_csv(r"data\raw\bdb2027\nfl-big-data-bowl-2027\game_tracking_2023.csv", nrows=500_000)
print(g.groupby(["game_id", "play_id", "time"]).nfl_id.nunique().describe())
print("\nEvents:")
print(g.event.value_counts().head(15))
