"""Broadcast-style overlay on full-screen game video.

Everything is drawn in three layers per frame:
  1. Video: super-resolved frame, light color grade and vignette, and a spotlight
     that dims everything but the key defender while the model "locks in".
  2. Turf graphics: player rings, line of scrimmage, first-down line, the
     predicted coverage zones (or man threads). They're painted only where the
     pixels are turf or field paint, so players' bodies pass in front of them,
     like the graphics on a TV broadcast.
  3. HUD: glass panels for the score bug, the live coverage read, the lock-in
     banner and a card for the defender who gave it away, with his headshot.

Animations count output frames (`anim` dict), so they keep moving through the
freeze-frame while the play itself stands still.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.render import coverage_label
from src.video.camera import FIELD_W, circle_polygon, project
from src.video.players import headshot, player_details, team_colors, vivid

W, H = 1920, 1080
FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
GOLD = (255, 200, 61)
WHITE = (246, 248, 250)
MUTED = (165, 174, 186)
INK = (10, 13, 18)
GLASS_TINT = (9, 13, 19)
LOS_BLUE = (64, 128, 255)
FIRST_DOWN = (255, 214, 10)
ZONE = (255, 238, 180)


# ---------------------------------------------------------------- helpers

@lru_cache(maxsize=64)
def F(size, weight="Bold"):
    try:
        return ImageFont.truetype(str(FONT_DIR / f"BarlowCondensed-{weight}.ttf"), size)
    except OSError:  # fonts missing: fall back to the 2D renderer's font
        from src.render import _font
        return _font(size / 2, weight in ("Bold", "ExtraBold"))


def ease(x):
    x = min(max(float(x), 0.0), 1.0)
    return 1 - (1 - x) ** 3


def spaced(s, n=1):
    """Letter-spaced caps for small labels."""
    return (" " * n).join(s.upper()) if n else s.upper()


@lru_cache(maxsize=32)
def rounded_mask(w, h, r):
    """Anti-aliased rounded-rectangle mask (drawn 4x and shrunk)."""
    big = Image.new("L", (w * 4, h * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle([0, 0, w * 4 - 1, h * 4 - 1], r * 4, fill=255)
    return big.resize((w, h), Image.LANCZOS)


def glass(img, box, r=14, alpha=0.68, blur=16, tint=GLASS_TINT, border=True):
    """Frosted-glass panel: blur what's behind it, tint dark, rounded corners, hairline border."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, img.width), min(y1, img.height)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    region = img.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(blur))
    region = Image.blend(region, Image.new("RGB", region.size, tint), alpha)
    img.paste(region, (x0, y0), rounded_mask(x1 - x0, y1 - y0, r))
    if border:
        ImageDraw.Draw(img, "RGBA").rounded_rectangle([x0, y0, x1 - 1, y1 - 1], r, outline=(255, 255, 255, 38))


def pill(d, box, fill, r=None):
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, r if r is not None else (y1 - y0) / 2, fill=fill)


def arrow(d, x, y, fill, w=14):
    d.line((x, y, x + w - 4, y), fill=fill, width=2)
    d.polygon([(x + w - 6, y - 5), (x + w, y), (x + w - 6, y + 5)], fill=fill)


def fit_text(d, s, max_w, size, weight):
    while size > 12 and d.textlength(s, font=F(size, weight)) > max_w:
        size -= 2
    return F(size, weight)


def wrap(d, s, max_w, font):
    words, lines, cur = s.split(), [], ""
    for w in words:
        nxt = f"{cur} {w}".strip()
        if d.textlength(nxt, font=font) <= max_w or not cur:
            cur = nxt
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


# ---------------------------------------------------------------- video layer

@lru_cache(maxsize=4)
def _vignette(w, h, strength=0.24):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    return (1 - strength * np.clip(d - 0.35, 0, None) / 1.65)[..., None].astype(np.float32)


@lru_cache(maxsize=1)
def _curve():
    x = np.arange(256, dtype=np.float32) / 255
    y = np.clip(x - 0.022 * np.sin(2 * np.pi * x) + 0.008, 0, 1)  # gentle S-curve, slight lift
    return (y * 255).astype(np.uint8)


def grade(img):
    """Gentle contrast, a touch more color, vignette. img: BGR uint8."""
    img = cv2.LUT(img, _curve())
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=1.1)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
    return img * _vignette(img.shape[1], img.shape[0])


def turf_mask(frame):
    """Soft 0-1 mask of turf and field paint: where ground graphics may be drawn (players stay on top)."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (28, 35, 25), (95, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 135), (180, 75, 255))
    # White yard lines and hashes are thin; white jerseys are blobs. Keep the thin white as "field".
    blobs = cv2.morphologyEx(white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    lines = cv2.subtract(white, cv2.dilate(blobs, np.ones((5, 5), np.uint8)))
    m = cv2.bitwise_or(green, lines)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(m, (0, 0), 1.2).astype(np.float32) / 255


def spotlight(img, center, radius, strength):
    """Darken everything except a soft ellipse around center."""
    if strength <= 0:
        return img
    h, w = img.shape[:2]
    cx, cy = center
    yy, xx = np.ogrid[0:h, 0:w]
    d = ((xx - cx) / radius) ** 2 + ((yy - cy) / (radius * 0.8)) ** 2
    lit = np.exp(-d * 0.9).astype(np.float32)
    return img * (1 - strength * (1 - lit))[..., None]


class Ground:
    """Graphics painted on the turf: premultiplied color + alpha, composited under the players."""

    def __init__(self, h, w):
        self.h, self.w = h, w
        self.c = np.zeros((h, w, 3), np.float32)
        self.a = np.zeros((h, w), np.float32)

    def shape(self, pts, color, alpha, fill=False, thick=2, closed=True, blur=0.0):
        pts = np.asarray(pts, np.float64)
        if alpha <= 0 or len(pts) < 2 or not np.all(np.isfinite(pts)) or np.abs(pts).max() > 3e4:
            return
        pad = thick + 3 * blur + 3
        x0, y0 = int(max(0, np.floor(pts[:, 0].min() - pad))), int(max(0, np.floor(pts[:, 1].min() - pad)))
        x1, y1 = int(min(self.w, np.ceil(pts[:, 0].max() + pad))), int(min(self.h, np.ceil(pts[:, 1].max() + pad)))
        if x1 <= x0 or y1 <= y0:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        p = np.int32(np.round((pts - [x0, y0]) * 16)).reshape(-1, 1, 2)
        if fill:
            cv2.fillPoly(m, [p], 255, cv2.LINE_AA, shift=4)
        else:
            cv2.polylines(m, [p], closed, 255, int(thick), cv2.LINE_AA, shift=4)
        k = m.astype(np.float32) / 255
        if blur:
            k = np.clip(cv2.GaussianBlur(k, (0, 0), blur) * 1.8, 0, 1)
        k *= alpha
        c, a = self.c[y0:y1, x0:x1], self.a[y0:y1, x0:x1]
        c *= (1 - k)[..., None]
        c += np.array(color[::-1], np.float32) * k[..., None]
        a *= 1 - k
        a += k

    def texture(self, rgba, alpha=1.0):
        """Paint an RGBA image (already in frame pixels) onto the turf layer."""
        k = rgba[..., 3].astype(np.float32) / 255 * alpha
        self.c *= (1 - k)[..., None]
        self.c += rgba[..., 2::-1].astype(np.float32) * k[..., None]   # RGB -> BGR
        self.a *= 1 - k
        self.a += k

    def composite(self, img, mask):
        k = self.a * mask
        return img * (1 - k)[..., None] + self.c * mask[..., None]


# ---------------------------------------------------------------- the play on the turf

def pred_coverage(scene):
    """Coverage column the model locked in on (or its final best guess)."""
    t = scene.lock_t if scene.lock_t is not None else scene.t_end
    return scene.prob_cols[int(np.argmax(scene.probs(t)))]


ZONE_SPLITS = {"cover_2": ([0, .5, 1], ["DEEP HALF"] * 2),
               "cover_3": ([0, 1 / 3, 2 / 3, 1], ["DEEP THIRD"] * 3),
               "cover_4": ([0, .25, .5, .75, 1], ["DEEP QUARTER"] * 4),
               "cover_6": ([0, .25, .5, 1], ["QUARTER", "QUARTER", "DEEP HALF"])}
ZONE_DEPTH = (12, 36)   # yards past the line of scrimmage


def zone_polygons(coverage, los_x):
    """[(rect in field coords, label)] for the deep zones of a zone coverage. Offense moves toward +x."""
    c = coverage.lower()
    key = next((k for k in ZONE_SPLITS if k in c), None)
    if key is None or "man" in c:
        return []
    splits, labels = ZONE_SPLITS[key]
    x0, x1 = los_x + ZONE_DEPTH[0], min(los_x + ZONE_DEPTH[1], 119.0)
    ys = [v * FIELD_W for v in splits]
    return [(np.array([(x0, a), (x1, a), (x1, b), (x0, b)]), lab) for a, b, lab in zip(ys[:-1], ys[1:], labels)]


def _canvas_axes(S, x0, x1, ppy):
    """Top-down canvas oriented so its text reads upright in this camera view.

    Returns (A, size): A maps canvas pixels (col, row, 1) to field (x, y, 1)."""
    mid = (x0 + x1) / 2
    c = project(S, [(mid, FIELD_W / 2)])[0]
    ex = project(S, [(mid + 1, FIELD_W / 2)])[0] - c
    ey = project(S, [(mid, FIELD_W / 2 + 1)])[0] - c
    ext = {"x": (x0, x1), "y": (0.0, FIELD_W)}
    if abs(ex[0]) / np.linalg.norm(ex) >= abs(ey[0]) / np.linalg.norm(ey):
        col, row = ("x", np.sign(ex[0]) or 1), ("y", np.sign(ey[1]) or 1)
    else:
        col, row = ("y", np.sign(ey[0]) or 1), ("x", np.sign(ex[1]) or 1)
    A = np.zeros((3, 3))
    A[2, 2] = 1
    for k, (axis, sign) in enumerate((col, row)):
        lo, hi = ext[axis]
        i = 0 if axis == "x" else 1
        A[i, k] = sign / ppy
        A[i, 2] = lo if sign > 0 else hi
    size = (int((ext[col[0]][1] - ext[col[0]][0]) * ppy), int((ext[row[0]][1] - ext[row[0]][0]) * ppy))
    return A, size


_LABEL_SPOTS = {}


def label_spots(S, coverage, los_x, frame_size, margin=40):
    """Where along each zone to put its label so the whole word is on screen. Chosen once per play
    (the first time the zones appear) so labels don't slide as the camera pans. None = no label."""
    key = (coverage, round(los_x, 2))
    if key in _LABEL_SPOTS:
        return _LABEL_SPOTS[key]
    w, h = frame_size
    x0, x1 = los_x + ZONE_DEPTH[0], min(los_x + ZONE_DEPTH[1], 119.0)
    spots = []
    for rect, _ in zone_polygons(coverage, los_x):
        yc = (rect[0, 1] + rect[2, 1]) / 2
        best = None
        for room in (8.0, 6.5, 5.0):
            for c in np.arange(x0 + room / 2 + 0.5, x1 - room / 2, 0.5):
                ends = project(S, [(c - room / 2, yc), (c + room / 2, yc), (c, yc - 1.5), (c, yc + 1.5)])
                if np.all((ends[:, 0] > margin) & (ends[:, 0] < w - margin) & (ends[:, 1] > margin)
                          & (ends[:, 1] < h - margin)):
                    best = (float(c), room)
                    break
            if best:
                break
        spots.append(best)
    _LABEL_SPOTS[key] = tuple(spots)
    return _LABEL_SPOTS[key]


@lru_cache(maxsize=8)
def _zone_canvas(coverage, los_x, A_key, size, ppy, spots):
    """RGBA top-down painting of the zones (cached: only the camera changes frame to frame)."""
    A = np.array(A_key).reshape(3, 3)
    Ainv = np.linalg.inv(A)
    to_px = lambda xy: [tuple((Ainv @ [x, y, 1])[:2]) for x, y in xy]  # noqa: E731
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    zones = zone_polygons(coverage, los_x)
    x0, x1 = los_x + ZONE_DEPTH[0], min(los_x + ZONE_DEPTH[1], 119.0)
    # fill: fades in with depth (deeper = stronger), so the zone reads as "over the top"
    n = 24
    for rect, _ in zones:
        ya, yb = rect[0, 1], rect[2, 1]
        for i in range(n):
            xa, xb = x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n
            a = int(255 * (0.13 + 0.12 * (i / (n - 1))))
            ImageDraw.Draw(img).polygon(to_px([(xa, ya), (xb, ya), (xb, yb), (xa, yb)]), fill=ZONE + (a,))
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    lw = max(2, int(0.25 * ppy))
    for rect, _ in zones:
        ya, yb = rect[0, 1], rect[2, 1]
        for y in (ya, yb):
            if 0.5 < y < FIELD_W - 0.5:  # borders between zones, dashed so they don't read as yard lines
                for xa in np.arange(x0, x1, 2.0):
                    d.line(to_px([(xa, y), (min(xa + 1.1, x1), y)]), fill=(255, 255, 255, 200), width=lw)
    for (rect, label), spot in zip(zones, spots):
        if spot is None:
            continue
        ya, yb = rect[0, 1], rect[2, 1]
        cx, cy = to_px([(spot[0], (ya + yb) / 2)])[0]
        room = spot[1] if A[0, 0] != 0 else abs(yb - ya) * 0.8   # text runs along the canvas columns
        f = fit_text(d, label, room * ppy, int(2.2 * ppy), "ExtraBold")
        d.text((cx, cy), label, font=f, fill=(255, 255, 255, 165), anchor="mm")
    img.alpha_composite(layer)
    return np.array(img)


def paint_zones(ground, S, coverage, los_x, alpha, ppy=36):
    zones = zone_polygons(coverage, los_x)
    if not zones or alpha <= 0:
        return
    x0, x1 = los_x + ZONE_DEPTH[0], min(los_x + ZONE_DEPTH[1], 119.0)
    A, size = _canvas_axes(S, x0, x1, ppy)
    spots = label_spots(S, coverage, los_x, (ground.w, ground.h))
    canvas = _zone_canvas(coverage, round(los_x, 2), tuple(np.round(A, 6).ravel()), size, ppy, spots)
    warped = cv2.warpPerspective(canvas, S @ A, (ground.w, ground.h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    ground.texture(warped, alpha)


def man_threads(scene, xs, ys):
    """(defender_index, receiver_index) pairs: each underneath defender to his nearest route runner."""
    roles = scene.meta["player_role"].to_numpy()
    sides = scene.meta["side"].to_numpy()
    rec = [j for j in range(len(scene.ids)) if sides[j] == "offense" and roles[j] != "Passer"]
    if not rec:
        return []
    pairs = []
    for j in range(len(scene.ids)):
        if sides[j] != "defense":
            continue
        if xs[j] - scene.info.los_x > 12 and abs(ys[j] - FIELD_W / 2) < 12:  # deep middle safety: no man
            continue
        d = [np.hypot(xs[j] - xs[r], ys[j] - ys[r]) for r in rec]
        if min(d) < 8:
            pairs.append((j, rec[int(np.argmin(d))]))
    return pairs


def dashed(p0, p1, dash=14, gap=10):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    if L < 1:
        return []
    u = (p1 - p0) / L
    return [(p0 + u * s, p0 + u * min(s + dash, L)) for s in np.arange(0, L, dash + gap)]


def draw_turf(ground, S, scene, t, anim, frame_no):
    """Paint lines, zones and player rings. Returns {nfl_id: (foot_px, px_per_yard)} for labels."""
    info = scene.info
    # Line of scrimmage and line to gain, sideline to sideline
    for xline, col, a in ((info.los_x, LOS_BLUE, 0.85), (info.first_down_x, FIRST_DOWN, 0.9)):
        seg = project(S, [(xline, 0), (xline, FIELD_W)])
        ground.shape(seg, col, a * 0.5, thick=12, closed=False, blur=4)
        ground.shape(seg, col, a, thick=5, closed=False)

    # Predicted coverage, painted once the model locks in
    lock_fade = ease(anim["since_lock"] / 18) if anim["since_lock"] is not None else 0
    cov = pred_coverage(scene)
    if lock_fade > 0:
        paint_zones(ground, S, cov, info.los_x, lock_fade)

    out = {}
    if t < 0:
        return out
    tt = min(t, scene.t_end)
    xs, ys = scene.positions(tt)
    grow = 0.45 + 0.55 * ease(t / 2.0)                      # rings pop in at the snap
    fade = 1 - ease((t - scene.t_end) / 1.5) if t > scene.t_end else 1.0
    if fade <= 0:
        return out

    if lock_fade > 0 and "man" in cov.lower():
        for j, r in man_threads(scene, xs, ys):
            a, b = project(S, [(xs[j], ys[j]), (xs[r], ys[r])])
            for q0, q1 in dashed(a, b):
                ground.shape([q0, q1], WHITE, 0.7 * lock_fade * fade, thick=3, closed=False)

    key_id = scene.key["nfl_id"] if scene.key else None
    for j, pid in enumerate(scene.ids):
        side = scene.meta.loc[pid, "side"]
        team = info.defense if side == "defense" else info.offense
        col = vivid(team)
        foot = project(S, [(xs[j], ys[j])])[0]
        ppy = float(np.linalg.norm(project(S, [(xs[j], ys[j] + 1)])[0] - foot))
        out[pid] = (foot, ppy)
        r = 1.0 * grow
        ring = circle_polygon(S, xs[j], ys[j], r=r, n=48)
        if side == "defense":
            ground.shape(ring, col, 0.55 * fade, thick=8, blur=3)           # glow
            ground.shape(ring, col, 0.28 * fade, fill=True)
            ground.shape(ring, col, 0.95 * fade, thick=4)
            ground.shape(circle_polygon(S, xs[j], ys[j], r=r * 0.82, n=48), WHITE, 0.5 * fade, thick=1)
        else:
            ground.shape(ring, WHITE, 0.6 * fade, thick=2)
            ground.shape(ring, WHITE, 0.08 * fade, fill=True)

        if pid == key_id and anim["since_key"] is not None:
            k = anim["since_key"]
            pulse = 0.12 * np.sin(frame_no / 5)
            gold = circle_polygon(S, xs[j], ys[j], r=1.55 + pulse, n=64)
            ground.shape(gold, GOLD, 0.8 * fade, thick=14, blur=6)
            ground.shape(gold, GOLD, fade, thick=5)
            ground.shape(circle_polygon(S, xs[j], ys[j], r=2.0 + pulse, n=64), GOLD, 0.55 * fade, thick=2)
            if k < 24:  # ripple when he's revealed
                rr = 1.6 + 3.6 * ease(k / 24)
                ground.shape(circle_polygon(S, xs[j], ys[j], r=rr, n=64), GOLD, 0.9 * (1 - k / 24), thick=4)
    return out


# ---------------------------------------------------------------- HUD

def draw_tags(img, scene, feet, anim):
    """Jersey-number chips above defenders; a name tag above the key defender."""
    d = ImageDraw.Draw(img, "RGBA")
    key_id = scene.key["nfl_id"] if scene.key else None
    for pid, (foot, ppy) in feet.items():
        if scene.meta.loc[pid, "side"] != "defense":
            continue
        det = player_details(int(pid))
        num = det.get("number", "")
        hx, hy = foot[0], foot[1] - 2.9 * ppy - 8
        if pid == key_id and anim["since_key"] is not None:
            e = ease(anim["since_key"] / 8)
            last = str(scene.key["name"]).split()[-1].upper()
            label = f"{num}  {last}" if num else last
            f = F(24, "ExtraBold")
            tw = d.textlength(label, font=f)
            y1 = hy - 6 - 10 * (1 - e)
            box = (hx - tw / 2 - 12, y1 - 34, hx + tw / 2 + 12, y1)
            pill(d, box, GOLD + (int(255 * e),), r=6)
            d.polygon([(hx - 7, y1 - 1), (hx + 7, y1 - 1), (hx, y1 + 8)], fill=GOLD + (int(255 * e),))
            d.text((hx, y1 - 17), label, font=f, fill=INK + (int(255 * e),), anchor="mm")
        elif num:
            col = vivid(scene.info.defense)
            f = F(19, "Bold")
            tw = max(d.textlength(num, font=f), 14)
            box = (hx - tw / 2 - 7, hy - 22, hx + tw / 2 + 7, hy)
            pill(d, box, (*INK, 190), r=5)
            d.rectangle((box[0] + 3, box[3] - 3, box[2] - 3, box[3] - 1), fill=col + (255,))
            d.text((hx, hy - 12), num, font=f, fill=WHITE, anchor="mm")


def draw_scorebug(img, scene, t):
    """Bottom-left: teams, situation, clock since the snap, reading / locked status, progress."""
    info = scene.info
    d = ImageDraw.Draw(img, "RGBA")
    x, y, h = 40, 958, 76
    parts = [p.strip() for p in info.situation.split("·")]
    quarter_clock = parts[0] if parts else ""
    down = parts[1] if len(parts) > 1 else ""

    # team blocks
    def team_block(x, team, label):
        prim, sec = team_colors(team)
        d.rectangle((x, y, x + 116, y + h), fill=prim)
        d.rectangle((x, y + h - 6, x + 116, y + h), fill=sec)
        d.text((x + 58, y + 30), team, font=F(40, "ExtraBold"), fill=WHITE, anchor="mm")
        d.text((x + 58, y + 58), spaced(label, 0), font=F(15, "Bold"), fill=(255, 255, 255, 190), anchor="mm")
        return x + 116

    total_w = 116 * 2 + 200 + 200 + 230
    glass(img, (x, y, x + total_w, y + h), r=10, alpha=0.75)
    d = ImageDraw.Draw(img, "RGBA")
    cx = team_block(x, info.defense, "DEFENSE")
    cx = team_block(cx, info.offense, "OFFENSE")

    d.text((cx + 100, y + 26), quarter_clock.upper(), font=F(28, "Bold"), fill=WHITE, anchor="mm")
    d.text((cx + 100, y + 54), down.upper(), font=F(24, "SemiBold"), fill=MUTED, anchor="mm")
    cx += 200
    d.line((cx, y + 14, cx, y + h - 14), fill=(255, 255, 255, 40), width=1)
    clock = "PRE-SNAP" if t < 0 else f"+{t / 10:.2f}s"
    d.text((cx + 100, y + 28), clock, font=F(34, "ExtraBold"), fill=WHITE, anchor="mm")
    d.text((cx + 100, y + 58), spaced("after the snap" if t >= 0 else "formation", 0), font=F(16, "Bold"),
           fill=MUTED, anchor="mm")
    cx += 200
    d.line((cx, y + 14, cx, y + h - 14), fill=(255, 255, 255, 40), width=1)
    if scene.locked(t):
        pill(d, (cx + 18, y + 18, cx + 212, y + h - 18), GOLD + (255,), r=8)
        d.text((cx + 115, y + h / 2), "LOCKED IN", font=F(30, "ExtraBold"), fill=INK, anchor="mm")
    else:
        dots = "." * (1 + int(max(t, 0) * 1.5) % 3)
        d.text((cx + 24, y + h / 2), f"READING{dots}", font=F(30, "ExtraBold"), fill=MUTED, anchor="lm")

    # progress: snap -> throw, with the lock-in moment marked
    py = y + h + 6
    d.rectangle((x, py, x + total_w, py + 4), fill=(255, 255, 255, 50))
    if t >= 0:
        frac = min(t / max(scene.t_end, 1), 1)
        d.rectangle((x, py, x + total_w * frac, py + 4), fill=WHITE + (230,))
    if scene.lock_t is not None:
        lx = x + total_w * min(scene.lock_t / max(scene.t_end, 1), 1)
        d.rectangle((lx - 2, py - 4, lx + 2, py + 8), fill=GOLD + (255,))


def draw_read_panel(img, scene, t, anim):
    """Top-right: the locked-in call (once there is one), live probability for every coverage, man/zone split."""
    x0, y0, w = 1520, 36, 360
    rows = scene.prob_cols
    row_h = 36
    k = anim["since_lock"]
    head = 0 if k is None else 104 * ease(k / 9)
    h = 74 + len(rows) * row_h + 80 + head
    glass(img, (x0, y0, x0 + w, y0 + h), r=14)
    d = ImageDraw.Draw(img, "RGBA")
    pad = 22
    if head > 2:
        e = head / 104
        hb = (x0 + 6, y0 + 6, x0 + w - 6, y0 + head)
        d.rounded_rectangle(hb, 10, fill=(255, 200, 61, int(34 * e)))
        if k < 24:  # flash when it locks
            d.rounded_rectangle(hb, 10, outline=GOLD + (int(255 * (1 - k / 24)),), width=3)
        d.text((x0 + pad, y0 + 30), spaced(f"locked in  ·  {scene.lock_t / 10:.1f}s", 1), font=F(18, "Bold"),
               fill=GOLD + (int(255 * e),), anchor="lm")
        cov = coverage_label(pred_coverage(scene)).upper()
        d.text((x0 + pad, y0 + 72), cov, font=fit_text(d, cov, w - 2 * pad, 52, "ExtraBold"),
               fill=WHITE + (int(255 * e),), anchor="lm")
        y0 += head
    d.text((x0 + pad, y0 + 22), spaced("coverage read", 1), font=F(20, "Bold"), fill=WHITE, anchor="lm")
    live = (255, 72, 72) if not scene.locked(t) else GOLD
    d.ellipse((x0 + w - pad - 10, y0 + 17, x0 + w - pad, y0 + 27), fill=live + (255,))
    d.text((x0 + w - pad - 18, y0 + 22), "LOCKED" if scene.locked(t) else "LIVE", font=F(16, "Bold"),
           fill=MUTED, anchor="rm")
    d.line((x0 + pad, y0 + 46, x0 + w - pad, y0 + 46), fill=(255, 255, 255, 36))

    probs = scene.probs(max(t, 0))
    top = int(probs.argmax())
    y = y0 + 58
    bw = w - 2 * pad
    for i, (col, p) in enumerate(zip(rows, probs)):
        is_top = i == top
        if is_top:
            d.rounded_rectangle((x0 + 8, y - 6, x0 + w - 8, y + row_h - 3), 8, fill=(255, 255, 255, 18))
        fcol = WHITE if is_top else MUTED
        d.text((x0 + pad, y + 9), coverage_label(col).upper(), font=F(21, "Bold" if is_top else "Medium"),
               fill=fcol, anchor="lm")
        d.text((x0 + w - pad, y + 9), f"{p:.0%}", font=F(21, "Bold" if is_top else "Medium"), fill=fcol,
               anchor="rm")
        d.rounded_rectangle((x0 + pad, y + 23, x0 + pad + bw, y + 28), 2, fill=(255, 255, 255, 28))
        bar = GOLD if (is_top and scene.locked(t)) else WHITE if is_top else (150, 160, 172)
        if p > 0.004:
            d.rounded_rectangle((x0 + pad, y + 23, x0 + pad + max(bw * p, 5), y + 28), 2, fill=bar + (255,))
        y += row_h

    y += 14
    pm = scene.p_man(max(t, 0))
    d.text((x0 + pad, y + 8), f"MAN {pm:.0%}", font=F(20, "Bold"), fill=WHITE, anchor="lm")
    d.text((x0 + w - pad, y + 8), f"ZONE {1 - pm:.0%}", font=F(20, "Bold"), fill=WHITE, anchor="rm")
    d.rounded_rectangle((x0 + pad, y + 24, x0 + pad + bw, y + 34), 5, fill=(84, 150, 255, 255))
    if pm > 0.01:
        d.rounded_rectangle((x0 + pad, y + 24, x0 + pad + max(bw * pm, 10), y + 34), 5, fill=(255, 92, 92, 255))


def draw_lock_banner(img, scene, anim, hold=80):
    """Top-centre banner when the model locks in; fades out after `hold` frames."""
    k = anim["since_lock"]
    if k is None or k > hold + 12:
        return
    e = ease(k / 9) * (1 - ease((k - hold) / 12) if k > hold else 1)
    if e <= 0.01:
        return
    cov = coverage_label(pred_coverage(scene)).upper()
    probe = ImageDraw.Draw(img)
    big = F(76, "ExtraBold")
    w = max(probe.textlength(cov, font=big), 420) + 90
    cx, y0 = W / 2, 34 - 18 * (1 - e)
    box = (cx - w / 2, y0, cx + w / 2, y0 + 134)
    # draw on a separate layer so the whole banner can fade
    layer = img.copy()
    glass(layer, box, r=16, alpha=0.72)
    d = ImageDraw.Draw(layer, "RGBA")
    d.rectangle((box[0] + 16, box[3] - 5, box[2] - 16, box[3] - 1), fill=GOLD + (255,))
    d.text((cx, y0 + 30), spaced(f"locked in  ·  {scene.lock_t / 10:.1f}s after the snap", 1),
           font=F(20, "Bold"), fill=GOLD, anchor="mm")
    d.text((cx, y0 + 84), cov, font=big, fill=WHITE, anchor="mm")
    img.paste(Image.blend(img, layer, e))


def draw_key_card(img, scene, anim, feet):
    """Bottom-right card for the defender who gave it away: headshot, name, the tell, the freeze test."""
    k = anim["since_key"]
    if k is None or not scene.key:
        return
    key = scene.key
    e = ease(k / 10)
    w, h = 560, 236
    x0 = W - 40 - w + (1 - e) * (w + 60)
    y0 = 958 + 86 - h
    pid = key["nfl_id"]
    det = player_details(int(pid))
    team = det.get("team") or scene.info.defense
    prim, sec = team_colors(team)

    glass(img, (x0, y0, x0 + w, y0 + h), r=14, alpha=0.78)
    # headshot tile: team-color gradient behind the photo
    tw = 196
    grad = np.linspace(1.0, 0.45, h)[:, None, None] * np.array(prim, float)[None, None, :]
    tile = Image.fromarray(np.repeat(grad, tw, axis=1).clip(0, 255).astype(np.uint8))
    shot = headshot(int(pid))
    if shot is not None:
        s = (h + 30) / shot.height
        shot = shot.resize((int(shot.width * s), int(shot.height * s)), Image.LANCZOS)
        if shot.getextrema()[3][0] == 255:  # NFL fallback has a white backdrop: make it transparent
            a = np.array(shot)
            white = (a[..., :3].min(axis=2) > 232).astype(np.uint8) * 255
            a[..., 3] = 255 - cv2.GaussianBlur(white, (0, 0), 1.5)
            shot = Image.fromarray(a)
        tile.paste(shot, ((tw - shot.width) // 2, h - shot.height + 6), shot)
    mask = Image.new("L", (tw, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, tw + 20, h - 1], 14, fill=255)
    img.paste(tile, (int(x0), int(y0)), mask)

    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle((x0 + tw, y0 + 14, x0 + tw + 3, y0 + h - 14), fill=GOLD + (255,))
    tx, tr = x0 + tw + 26, x0 + w - 22
    d.ellipse((tx, y0 + 22, tx + 16, y0 + 38), outline=GOLD, width=2)
    d.ellipse((tx + 5, y0 + 27, tx + 11, y0 + 33), fill=GOLD)
    d.text((tx + 26, y0 + 30), spaced("gave it away", 1), font=F(20, "Bold"), fill=GOLD, anchor="lm")
    d.text((tr, y0 + 30), f"+{key['t'] / 10:.1f}s", font=F(20, "Bold"), fill=MUTED, anchor="rm")
    name = (det.get("name") or key["name"]).upper()
    d.text((tx, y0 + 70), name, font=fit_text(d, name, tr - tx, 46, "ExtraBold"), fill=WHITE, anchor="lm")
    meta = "  ·  ".join(p for p in (f"#{det['number']}" if det.get("number") else "", key["position"], team) if p)
    d.text((tx, y0 + 106), meta, font=F(22, "SemiBold"), fill=MUTED, anchor="lm")
    f = F(27, "SemiBold")
    tell = key["tell"][0].upper() + key["tell"][1:]
    yy = y0 + 146
    for line in wrap(d, tell, tr - tx, f)[:2]:
        d.text((tx, yy), line, font=f, fill=WHITE, anchor="lm")
        yy += 32
    if "p_real" in key and "p_frozen" in key:
        cov = coverage_label(key.get("explained_coverage", pred_coverage(scene))).upper()
        left = f"IF HE HADN'T MOVED:  {cov}  {key['p_real']:.0%}"
        f2 = fit_text(d, left + "  >>  100%", tr - tx, 19, "Bold")
        d.text((tx, y0 + h - 24), left, font=f2, fill=(255, 255, 255, 170), anchor="lm")
        ax = tx + d.textlength(left, font=f2) + 8
        arrow(d, ax, y0 + h - 24, (255, 255, 255, 170))
        d.text((ax + 22, y0 + h - 24), f"{key['p_frozen']:.0%}", font=f2, fill=GOLD, anchor="lm")


def draw_verdict(img, scene, t):
    """End of the clip: the true coverage and whether the model got it."""
    cov = coverage_label(scene.info.true_coverage).upper()
    right = cov == coverage_label(pred_coverage(scene)).upper()
    probe = ImageDraw.Draw(img)
    big = F(64, "ExtraBold")
    w = probe.textlength(cov, font=big) + 330
    cx, y0 = W / 2, 34
    box = (cx - w / 2, y0, cx + w / 2, y0 + 120)
    glass(img, box, r=16, alpha=0.75)
    d = ImageDraw.Draw(img, "RGBA")
    d.text((box[0] + 34, y0 + 30), spaced("actual coverage", 1), font=F(20, "Bold"), fill=MUTED, anchor="lm")
    d.text((box[0] + 34, y0 + 78), cov, font=big, fill=WHITE, anchor="lm")
    col = (64, 214, 120) if right else (255, 90, 90)
    pb = (box[2] - 230, y0 + 40, box[2] - 30, y0 + 92)
    pill(d, pb, col + (255,), r=10)
    d.text(((pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2), "MODEL CORRECT" if right else "MODEL MISSED",
           font=F(28, "ExtraBold"), fill=INK, anchor="mm")


def draw_credit(img):
    d = ImageDraw.Draw(img, "RGBA")
    d.text((W - 40, H - 14), "Tracking: NFL Big Data Bowl 2026   ·   Model: LightGBM, read every 0.1 s   ·   "
                             "BHCW Coverage Reader", font=F(16, "Medium"), fill=(255, 255, 255, 130), anchor="rs")


# ---------------------------------------------------------------- frame

def compose_broadcast(frame_hd, H_hd, scene, t, frame_no, ended, anim):
    """frame_hd: the upscaled BGR frame (W x H). H_hd: field -> frame_hd pixels, or None if the camera was lost."""
    img = grade(frame_hd)
    feet = {}
    if H_hd is not None:
        # spotlight on the key defender while the model locks in
        if scene.key and anim["since_key"] is not None and t >= 0:
            k = anim["since_key"]
            strength = 0.34 * ease(k / 10) * (1 - ease((k - 70) / 20) if k > 70 else 1)
            j = scene.ids.index(scene.key["nfl_id"]) if scene.key["nfl_id"] in scene.ids else None
            if j is not None and strength > 0:
                xs, ys = scene.positions(min(t, scene.t_end))
                foot = project(H_hd, [(xs[j], ys[j])])[0]
                ppy = float(np.linalg.norm(project(H_hd, [(xs[j], ys[j] + 1)])[0] - foot))
                img = spotlight(img, (foot[0], foot[1] - 1.2 * ppy), 5.5 * ppy, strength)
        ground = Ground(*img.shape[:2])
        feet = draw_turf(ground, H_hd, scene, t, anim, frame_no)
        img = ground.composite(img, turf_mask(frame_hd))

    rgb = Image.fromarray(cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
    if feet and t <= scene.t_end + 0.5:
        draw_tags(rgb, scene, feet, anim)
    draw_read_panel(rgb, scene, t, anim)
    draw_scorebug(rgb, scene, t)
    draw_key_card(rgb, scene, anim, feet)
    if ended:
        draw_verdict(rgb, scene, t)
    draw_credit(rgb)
    return rgb


def animation_counters(plan, scene):
    """For each output frame: frames since the model locked in / since the key defender was revealed."""
    out, lock_i, key_i = [], None, None
    for i, (_, t, _) in enumerate(plan):
        if lock_i is None and scene.locked(t):
            lock_i = i
        if key_i is None and scene.key_on(t):
            key_i = i
        out.append({"since_lock": None if lock_i is None else i - lock_i,
                    "since_key": None if key_i is None else i - key_i})
    return out
