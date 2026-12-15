"""Draw the model's read on top of real game video.

Uses a calibration file made by scripts/07_calibrate_clip.py:
    {clip, game_id, play_id, fps, snap_frame, end_frame, key_frame,
     offense_screen_dir, possession_team, points: [{px, py, label, x, y}, ...]}

For each video frame: find the camera (homography), turn the frame's time into
tracking time (t = frames since the snap at 10 fps), project every tracked
player to his feet as a perspective-correct ellipse, ring the key defender,
then lay out the frame with the same header, bars and captions as the 2D clip.
"""
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from src.render import COLORS, SS, H as CANVAS_H, W as CANVAS_W, draw_hud, font, text
from src.video.camera import FIELD_W, circle_polygon, fit_homography, line_fix, project, track_homographies

VIDEO_BOX = (40, 150, 1260, 709)   # x, y, w, h on the 1920x1080 canvas (16:9)
HUD_PANEL = (1340, 160, 520)


def load_calibration(path):
    return json.loads(Path(path).read_text())


def read_frames(clip):
    """All frames as BGR arrays (fine for short clips)."""
    return [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in imageio.get_reader(clip)]


def solve_camera(calib, frames, cache_dir=None):
    """Homography for every frame the camera can be followed through. Cached as .npz."""
    cache = None
    if cache_dir:
        cache = Path(cache_dir) / f"{Path(calib['clip']).stem}_{calib['key_frame']}_{len(calib['points'])}.npz"
        if cache.exists():
            z = np.load(cache)
            return dict(zip(z["idx"].tolist(), z["H"]))
    pts = calib["points"]
    k = calib["key_frame"]
    H0 = fit_homography([(p["x"], p["y"]) for p in pts], [(p["px"], p["py"]) for p in pts])
    H0 = line_fix(frames[k], H0) if line_fix(frames[k], H0) is not None else H0
    end = calib.get("end_frame") or len(frames) - 1
    Hs = track_homographies(frames, k, H0, start=0, end=end)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, idx=np.array(list(Hs)), H=np.array(list(Hs.values())))
    return Hs


def video_t(frame_idx, calib):
    """Tracking time (frames at 10 fps since the snap) for a video frame."""
    return (frame_idx - calib["snap_frame"]) * 10.0 / calib["fps"]


def _blend_poly(img, poly, color, alpha):
    over = img.copy()
    cv2.fillPoly(over, [np.int32(np.round(poly))], color, cv2.LINE_AA)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, dst=img)


def _bgr(rgb):
    return rgb[::-1]


def draw_markers(img, H, scene, t, scale, frame_no):
    """Ellipses at players' feet, LOS / first-down lines, and the key defender's ring.

    img is the upscaled frame; scale converts original-video pixels to img pixels.
    Returns the key defender's label anchor (x, y) in img pixels, or None.
    """
    S = np.diag([scale, scale, 1.0]) @ H
    # Line of scrimmage and first-down line, like a broadcast
    for xline, col in ((scene.info.los_x, "los"), (scene.info.first_down_x, "first_down")):
        seg = project(S, np.c_[np.full(20, xline), np.linspace(0, FIELD_W, 20)])
        over = img.copy()
        cv2.polylines(over, [np.int32(seg)], False, _bgr(COLORS[col]), max(2, int(scale * 1.2)), cv2.LINE_AA)
        cv2.addWeighted(over, 0.55, img, 0.45, 0, dst=img)

    if t < 0 or t > scene.t_end + 0.5:  # tracking ends at the throw; don't leave dots frozen after it
        return None
    xs, ys = scene.positions(min(t, scene.t_end))
    anchor = None
    for j, pid in enumerate(scene.ids):
        side = scene.meta.loc[pid, "side"]
        poly = circle_polygon(S, xs[j], ys[j], r=0.9)
        _blend_poly(img, poly, _bgr(COLORS[side]), 0.45 if side == "defense" else 0.3)
        cv2.polylines(img, [np.int32(poly)], True, _bgr(COLORS[side]), max(1, int(scale * 0.6)), cv2.LINE_AA)
        if scene.key_on(t) and pid == scene.key["nfl_id"]:
            r = 1.7 + 0.25 * np.sin(frame_no / 4)
            ring = circle_polygon(S, xs[j], ys[j], r=r, n=40)
            cv2.polylines(img, [np.int32(ring)], True, _bgr(COLORS["accent"]), max(2, int(scale * 1.1)),
                          cv2.LINE_AA)
            top = ring[np.argmin(ring[:, 1])]
            anchor = (float(top[0]), float(top[1]))
    return anchor


def compose_frame(frame_bgr, H, scene, t, frame_no, ended):
    bx, by, bw, bh = VIDEO_BOX
    big = cv2.resize(frame_bgr, (bw * SS, bh * SS), interpolation=cv2.INTER_CUBIC)
    scale = bw * SS / frame_bgr.shape[1]
    anchor = draw_markers(big, H, scene, t, scale, frame_no) if H is not None else None

    canvas = Image.new("RGB", (CANVAS_W * SS, CANVAS_H * SS), COLORS["bg"])
    canvas.paste(Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB)), (bx * SS, by * SS))
    d = ImageDraw.Draw(canvas)
    if anchor is not None:
        ax, ay = bx + anchor[0] / SS, by + anchor[1] / SS
        label = f"{scene.key['name']}"
        w = d.textlength(label, font=font(18, True)) / SS
        d.rectangle([(ax - w / 2 - 8) * SS, (ay - 34) * SS, (ax + w / 2 + 8) * SS, (ay - 8) * SS],
                    fill=COLORS["bg"])
        text(d, (ax, ay - 21), label, 18, COLORS["accent"], bold=True, anchor="mm")
    draw_hud(d, scene, t, ended, panel=HUD_PANEL)
    return canvas.resize((CANVAS_W, CANVAS_H), Image.LANCZOS)


def video_timeline(calib, scene, Hs, speed=0.5, freeze=1.4, pre_roll_s=1.0, end_hold=2.0):
    """(video_frame, t, ended) for every output frame."""
    fps = calib["fps"]
    first = max(min(Hs), calib["snap_frame"] - int(pre_roll_s * fps))
    # Default end: 1.5 s of real footage after the tracking stops (the throw), enough to see the catch
    default_end = calib["snap_frame"] + int(scene.t_end * fps / 10 + 1.5 * fps)
    last = min(max(Hs), calib.get("end_frame") or default_end)
    repeat = max(1, round(1 / speed))
    freeze_t = scene.key["t"] if scene.key else scene.lock_t
    out, frozen = [], False
    for f in range(first, last + 1):
        t = video_t(f, calib)
        out += [(f, t, False)] * repeat
        if not frozen and freeze_t is not None and t >= freeze_t:
            out += [(f, t, False)] * int(freeze * fps)
            frozen = True
    f_end = out[-1][0]
    out += [(f_end, video_t(f_end, calib), True)] * int(end_hold * fps)
    return out


def render_video_overlay(scene, calib, frames, Hs, path, speed=0.5):
    path.parent.mkdir(parents=True, exist_ok=True)
    plan = video_timeline(calib, scene, Hs, speed)
    with imageio.get_writer(path, fps=calib["fps"], codec="libx264", quality=8, macro_block_size=8) as w:
        for i, (f, t, ended) in enumerate(plan):
            w.append_data(np.asarray(compose_frame(frames[f], Hs.get(f), scene, t, i, ended)))
    return len(plan)


def hd_geometry(frame_shape, size=(1920, 1080)):
    """Scale + crop that fills `size` with the clip (cover-fit). Returns (upscaled_size, matrix original->HD px)."""
    h0, w0 = frame_shape[:2]
    s = max(size[0] / w0, size[1] / h0)
    uw, uh = int(round(w0 * s)), int(round(h0 * s))
    ox, oy = (uw - size[0]) / 2, (uh - size[1]) / 2
    return (uw, uh), np.array([[s, 0, -ox], [0, s, -oy], [0, 0, 1.0]]), (int(ox), int(oy))


def render_broadcast(scene, calib, frames, Hs, path, speed=0.5, cache_dir=None, superres=True, plan=None,
                     only=None):
    """Full-screen broadcast-style render (src/video/broadcast.py). `only`: list of output-frame indices
    to return as images instead of writing a video (for previews)."""
    from src.video.broadcast import W as BW, H as BH, animation_counters, compose_broadcast
    from src.video.enhance import upscale_frames

    plan = plan or video_timeline(calib, scene, Hs, speed)
    anims = animation_counters(plan, scene)
    (uw, uh), M, (ox, oy) = hd_geometry(frames[0].shape, (BW, BH))
    need = sorted({plan[i][0] for i in (only if only is not None else range(len(plan)))})
    cache = None
    if cache_dir and superres:
        cache = Path(cache_dir) / f"{Path(calib['clip']).stem}_sr_{uw}x{uh}.npz"
    hd = upscale_frames(frames, need, (uw, uh), cache, use_model=superres)

    def frame_at(i):
        f, t, ended = plan[i]
        img = hd[f][oy:oy + BH, ox:ox + BW]
        Hf = Hs.get(f)
        return compose_broadcast(img, None if Hf is None else M @ Hf, scene, t, i, ended, anims[i])

    if only is not None:
        return [frame_at(i) for i in only]
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=calib["fps"], codec="libx264", quality=9, macro_block_size=8,
                            ffmpeg_params=["-preset", "slow", "-pix_fmt", "yuv420p"]) as w:
        for i in range(len(plan)):
            w.append_data(np.asarray(frame_at(i)))
    return len(plan)


def check_image(scene, calib, frames, Hs, frame_idx=None):
    """Snap frame with every projected player labeled, plus the projected field lines, to verify alignment."""
    f = calib["snap_frame"] if frame_idx is None else frame_idx
    H = Hs[f]
    img = cv2.resize(frames[f], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    S = np.diag([2.0, 2.0, 1.0]) @ H
    for x in range(10, 111, 5):
        seg = project(S, [(x, 0), (x, FIELD_W)])
        cv2.line(img, tuple(np.int32(seg[0])), tuple(np.int32(seg[1])), (255, 255, 0), 1, cv2.LINE_AA)
    xs, ys = scene.positions(max(video_t(f, calib), 0))
    for j, pid in enumerate(scene.ids):
        m = scene.meta.loc[pid]
        px, py = project(S, [(xs[j], ys[j])])[0]
        col = _bgr(COLORS[m["side"]])
        cv2.circle(img, (int(px), int(py)), 6, col, -1, cv2.LINE_AA)
        name = str(m.get("player_name", m["player_position"])).split()[-1]
        cv2.putText(img, f"{m['player_position']} {name}", (int(px) + 8, int(py) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img
