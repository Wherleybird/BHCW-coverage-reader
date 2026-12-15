"""Print what's in each downloaded dataset so we can pick one and adapt the pipeline.

Put each download in its own folder:
    data/raw/bdb2026/...
    data/raw/bdb2027/...
Then run from the repo root:
    python scripts/inspect_data.py > inspect_output.txt
and paste inspect_output.txt into the chat.
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
SAMPLE_ROWS = 200_000


def describe(path):
    size_mb = path.stat().st_size / 1e6
    print(f"\n=== {path.relative_to(RAW)}  ({size_mb:,.1f} MB)")
    df = pd.read_csv(path, nrows=SAMPLE_ROWS, low_memory=False)
    print("columns:", df.columns.tolist())
    print("first row:", df.iloc[0].to_dict())

    lower = {c.lower(): c for c in df.columns}

    # Coverage labels
    for c in df.columns:
        if "coverage" in c.lower() or "manzone" in c.lower().replace("_", ""):
            print(f"\n  value counts for {c}:")
            print(df[c].value_counts(dropna=False).head(20).to_string())

    # Tracking-like files: frames, events, players per frame
    frame_col = lower.get("frame_id") or lower.get("frameid")
    game_col = lower.get("game_id") or lower.get("gameid")
    play_col = lower.get("play_id") or lower.get("playid")
    if frame_col and game_col and play_col:
        g, p = df[game_col].iloc[0], df[play_col].iloc[0]
        one = df[(df[game_col] == g) & (df[play_col] == p)]
        print(f"\n  sample play {g}/{p}: frames {one[frame_col].min()}..{one[frame_col].max()}, "
              f"{one[frame_col].nunique()} frames, rows per frame ~{len(one) / max(one[frame_col].nunique(), 1):.1f}")
        for c in df.columns:
            if c.lower() in ("event", "frametype", "frame_type", "player_role", "player_side", "club", "team"):
                print(f"  unique {c}: {df[c].dropna().unique()[:25].tolist()}")


def main():
    files = sorted(RAW.rglob("*.csv"))
    if not files:
        print("No CSVs found under data/raw/")
        return
    print("FILES:")
    for f in files:
        print(f"  {f.relative_to(RAW)}  {f.stat().st_size / 1e6:,.1f} MB")
    # Describe one file of each kind (skip repeated weekly files)
    seen = set()
    for f in files:
        kind = f.parent.name + "/" + "".join(ch for ch in f.stem if not ch.isdigit())
        if kind in seen:
            continue
        seen.add(kind)
        try:
            describe(f)
        except Exception as e:  # keep going if one file is odd
            print(f"\n=== {f.relative_to(RAW)}: could not read ({e})")


if __name__ == "__main__":
    main()