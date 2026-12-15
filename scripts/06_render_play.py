"""Render plays as MP4 clips (2D coach's view + live coverage read).

Run from the repo root, after 04_make_outputs.py:
    python scripts/06_render_play.py --game 2023121600 --play 3220
    python scripts/06_render_play.py --top 3            # top plays from outputs/showcase.csv
    python scripts/06_render_play.py --top 1 --speed 1  # real speed instead of half speed

Writes outputs/clips/<game_id>_<play_id>.mp4 (1920x1080, 30 fps, H.264).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.render import load_scene, render_mp4  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", type=int)
    ap.add_argument("--play", type=int)
    ap.add_argument("--top", type=int, help="render the top N plays from outputs/showcase.csv")
    ap.add_argument("--speed", type=float, default=0.5, help="playback speed (0.5 = half-speed slow motion)")
    args = ap.parse_args()

    cfg = load_config()
    if args.top:
        show = pd.read_csv(cfg["paths"]["outputs"] / "showcase.csv")
        todo = list(show[["game_id", "play_id"]].head(args.top).itertuples(index=False, name=None))
    elif args.game and args.play:
        todo = [(args.game, args.play)]
    else:
        ap.error("give --game and --play, or --top N")

    for game_id, play_id in todo:
        start = time.time()
        scene = load_scene(cfg, int(game_id), int(play_id))
        path = cfg["paths"]["outputs"] / "clips" / f"{game_id}_{play_id}.mp4"
        n = render_mp4(scene, path, speed=args.speed)
        print(f"{path}  ({n} frames, {n / 30:.1f}s video, rendered in {time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
