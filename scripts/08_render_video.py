"""Draw the model's read on top of a real game clip.

Run from the repo root, after calibrating the clip with 07_calibrate_clip.py:
    python scripts/08_render_video.py data/raw/clips/<clip>.calib.json
    python scripts/08_render_video.py data/raw/clips/<clip>.calib.json --check   # alignment image only

Writes:
    outputs/clips/<game_id>_<play_id>_video.mp4    the overlay clip (1920x1080)
    outputs/clips/<game_id>_<play_id>_check.png    snap + mid-play frames with every tracked player
                                                   labeled: check the dots sit on the right players
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.render import load_scene  # noqa: E402
from src.video.overlay import (check_image, load_calibration, read_frames, render_video_overlay,  # noqa: E402
                               solve_camera)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calib", help="calibration file from 07_calibrate_clip.py")
    ap.add_argument("--check", action="store_true", help="only write the alignment check image")
    ap.add_argument("--speed", type=float, default=0.5, help="0.5 = half-speed slow motion")
    args = ap.parse_args()

    cfg = load_config()
    calib = load_calibration(args.calib)
    out = cfg["paths"]["outputs"] / "clips"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{calib['game_id']}_{calib['play_id']}"

    start = time.time()
    frames = read_frames(calib["clip"])
    Hs = solve_camera(calib, frames, cache_dir=cfg["paths"]["outputs"] / "video_cache")
    scene = load_scene(cfg, calib["game_id"], calib["play_id"])
    print(f"Camera followed through frames {min(Hs)}-{max(Hs)} of {len(frames)}")

    snap = calib["snap_frame"]
    mid = min(max(Hs), snap + int(scene.t_end * calib["fps"] / 10 * 0.6))
    check = np.vstack([check_image(scene, calib, frames, Hs, snap), check_image(scene, calib, frames, Hs, mid)])
    cv2.imwrite(str(out / f"{stem}_check.png"), check)
    print(f"Check image: {out / f'{stem}_check.png'} (top = snap, bottom = mid-play)")
    if args.check:
        return

    path = out / f"{stem}_video.mp4"
    n = render_video_overlay(scene, calib, frames, Hs, path, speed=args.speed)
    print(f"{path}  ({n} frames, {n / calib['fps']:.1f}s, rendered in {time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
