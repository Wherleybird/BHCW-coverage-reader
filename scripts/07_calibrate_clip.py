"""Calibrate a game clip: mark the snap and click a few field points so the video lines up with the tracking.

Run from the repo root:
    python scripts/07_calibrate_clip.py data/raw/clips/<clip>.mp4 --game 2023122301 --play 225

Find the game/play ids with:  python scripts/05_pick_showcase.py --find LAC BUF

In the window:
    A / D          back / forward 1 frame          Shift+A / Shift+D   10 frames
    N              mark THIS frame as the snap (ball moves)
    E              mark the end of the play (optional; default = 1.5 s after the throw)
    left click     add a field point on this frame, then type its label in the terminal
    U              undo the last point
    P              preview: draw the projected yard lines and every tracked player
    S              save                Q   save and quit                Esc   quit without saving

Point labels:  [TEAM|OWN|OPP] <yard|GOAL> <TOP|BOTTOM> [SIDELINE]
    'LAC 10 top'       where the LAC 10-yard line crosses the hash row nearer the top of the screen
    'LAC 15 bottom'    the 15 crossing the lower hash row
    '50 top sideline'  where the 50 meets the top sideline
Click 4-6 points on the snap frame, spread out (two yard lines x both hash rows is ideal).
Saves <clip>.calib.json next to the clip; then run 08_render_video.py on it.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.render import COLORS, load_scene  # noqa: E402
from src.video.camera import FIELD_W, fit_homography, line_fix, parse_label, project, reprojection_error  # noqa: E402
from src.video.overlay import read_frames  # noqa: E402

WIN = "Calibrate clip (A/D step, N snap, click points, P preview, Q save+quit)"
KEYS_LEFT, KEYS_RIGHT = (ord("a"), 2424832), (ord("d"), 2555904)


def bgr(rgb):
    return rgb[::-1]


def solve(state, frames):
    pts = state["points"]
    if len(pts) < 4:
        return None, None
    H = fit_homography([(p["x"], p["y"]) for p in pts], [(p["px"], p["py"]) for p in pts])
    err = reprojection_error(H, [(p["x"], p["y"]) for p in pts], [(p["px"], p["py"]) for p in pts])
    fixed = line_fix(frames[state["key_frame"]], H)
    return (fixed if fixed is not None else H), err


def draw(frame, state, scale, frames, scene, preview):
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    f = state["frame"]
    if preview and f == state["key_frame"]:
        H, err = solve(state, frames)
        if H is not None:
            S = np.diag([scale, scale, 1.0]) @ H
            for x in range(10, 111, 5):
                a, b = project(S, [(x, 0), (x, FIELD_W)])
                cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (255, 255, 0), 1, cv2.LINE_AA)
            if scene is not None and state.get("snap_frame") is not None:
                t = max(0.0, (f - state["snap_frame"]) * 10 / state["fps"])
                xs, ys = scene.positions(t)
                for j, pid in enumerate(scene.ids):
                    m = scene.meta.loc[pid]
                    px, py = project(S, [(xs[j], ys[j])])[0]
                    cv2.circle(img, (int(px), int(py)), 6, bgr(COLORS[m["side"]]), -1, cv2.LINE_AA)
                    cv2.putText(img, f"{m['player_position']} {str(m['player_name']).split()[-1]}",
                                (int(px) + 8, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                                cv2.LINE_AA)
            cv2.putText(img, f"click error {err:.1f}px", (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 0), 2, cv2.LINE_AA)
    if f == state["key_frame"]:
        for p in state["points"]:
            c = (int(p["px"] * scale), int(p["py"] * scale))
            cv2.circle(img, c, 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(img, p["label"], (c[0] + 7, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2,
                        cv2.LINE_AA)
    marks = []
    if state.get("snap_frame") is not None:
        marks.append(f"snap={state['snap_frame']}")
    if state.get("end_frame") is not None:
        marks.append(f"end={state['end_frame']}")
    status = f"frame {f}/{len(frames) - 1}   {'  '.join(marks)}   points: {len(state['points'])}"
    if f == state.get("snap_frame"):
        status += "   << SNAP"
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, status, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def ask_label(possession_team, direction):
    while True:
        s = input("  Label for this point (e.g. 'LAC 10 top'; blank = remove point): ").strip()
        if not s:
            return None, None
        try:
            return s, parse_label(s, possession_team, direction)
        except ValueError as e:
            print(f"  Didn't understand that: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--game", type=int, required=True)
    ap.add_argument("--play", type=int, required=True)
    args = ap.parse_args()

    cfg = load_config()
    clip = Path(args.clip)
    out = clip.with_suffix(".calib.json")
    frames = read_frames(str(clip))
    fps = float(cv2.VideoCapture(str(clip)).get(cv2.CAP_PROP_FPS) or 30.0)
    plays = pd.read_parquet(cfg["paths"]["processed"] / "plays_clean.parquet",
                            columns=["game_id", "play_id", "possession_team", "play_description"])
    row = plays[(plays.game_id == args.game) & (plays.play_id == args.play)]
    if row.empty:
        sys.exit(f"Game {args.game} play {args.play} isn't in the data. Look it up with 05_pick_showcase.py --find.")
    possession = row.iloc[0]["possession_team"]
    print(f"\nPlay: {row.iloc[0]['play_description']}\nOffense: {possession}\n")
    scene = load_scene(cfg, args.game, args.play)

    if out.exists():
        state = json.loads(out.read_text())
        print(f"Loaded existing calibration {out.name} ({len(state['points'])} points)")
    else:
        d = ""
        while d not in ("left", "right"):
            d = input(f"Which way is the offense ({possession}) moving on screen at the snap? [left/right]: ")
            d = d.strip().lower()
        state = {"clip": str(clip).replace("\\", "/"), "game_id": args.game, "play_id": args.play, "fps": fps,
                 "snap_frame": None, "end_frame": None, "key_frame": None, "offense_screen_dir": d,
                 "possession_team": possession, "points": []}
    state["frame"] = state.get("snap_frame") or 0
    scale = max(1.0, 1280 / frames[0].shape[1])
    preview = False
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x / scale, y / scale))

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)

    def save():
        data = {k: v for k, v in state.items() if k != "frame"}
        out.write_text(json.dumps(data, indent=2))
        print(f"Saved {out}")

    while True:
        while clicks:
            px, py = clicks.pop(0)
            if state["key_frame"] not in (None, state["frame"]) and state["points"]:
                print(f"Points are on frame {state['key_frame']}; starting over on frame {state['frame']}.")
                state["points"] = []
            state["key_frame"] = state["frame"]
            cv2.imshow(WIN, cv2.circle(draw(frames[state["frame"]], state, scale, frames, scene, preview),
                                       (int(px * scale), int(py * scale)), 6, (0, 255, 255), 2))
            cv2.waitKey(1)
            label, xy = ask_label(possession, state["offense_screen_dir"])
            if label:
                state["points"].append({"px": round(px, 1), "py": round(py, 1), "label": label,
                                        "x": xy[0], "y": xy[1]})
        cv2.imshow(WIN, draw(frames[state["frame"]], state, scale, frames, scene, preview))
        k = cv2.waitKeyEx(30)
        if k == -1:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        ch = k & 0xFF if k < 256 else k
        if ch in KEYS_LEFT or ch == ord("A"):
            state["frame"] = max(0, state["frame"] - (10 if ch == ord("A") else 1))
        elif ch in KEYS_RIGHT or ch == ord("D"):
            state["frame"] = min(len(frames) - 1, state["frame"] + (10 if ch == ord("D") else 1))
        elif ch in (ord("n"), ord("N")):
            state["snap_frame"] = state["frame"]
            print(f"Snap = frame {state['frame']}")
        elif ch in (ord("e"), ord("E")):
            state["end_frame"] = state["frame"]
            print(f"End = frame {state['frame']}")
        elif ch in (ord("u"), ord("U")) and state["points"]:
            print(f"Removed {state['points'].pop()['label']}")
        elif ch in (ord("p"), ord("P")):
            preview = not preview
            if preview and len(state["points"]) < 4:
                print("Preview needs at least 4 points.")
            if preview and state["frame"] != state["key_frame"]:
                print(f"Preview shows on the frame with the points (frame {state['key_frame']}).")
        elif ch in (ord("s"), ord("S")):
            save()
        elif ch in (ord("q"), ord("Q")):
            save()
            break
        elif ch == 27:
            print("Quit without saving.")
            break
    cv2.destroyAllWindows()
    if state.get("snap_frame") is None:
        print("Note: no snap marked yet (press N on the snap frame).")
    elif len(state["points"]) >= 4:
        print(f"\nNext: python scripts/08_render_video.py {out}")


if __name__ == "__main__":
    main()
