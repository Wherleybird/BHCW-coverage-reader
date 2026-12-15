"""Render a play as an MP4: coach's-view field plus the model's live coverage read.

Two layers, so the same pieces drive the NFL-video overlay later:
  - Scene: everything known about the play at any (fractional) time t:
    smoothed player positions, probabilities, lock-in, key defender.
  - Drawing: draw_field_2d() draws the field and players; draw_hud() draws the
    header, probability bars and captions. The video overlay will swap
    draw_field_2d() for real footage + projected markers and reuse draw_hud().

Tracking is 10 fps; frames in between are linearly interpolated so the dots glide.
The model only runs at the time slices in config (0, 0.1, ... 1.5 s); in between,
its probabilities are interpolated too. That's a visual smoothing, not extra predictions.
"""
from dataclasses import dataclass

import imageio.v2 as imageio
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from src.predict import coverage_prob_columns, lock_in_time

FIELD_WIDTH = 160 / 3
HASH_FROM_SIDELINE = 23.58
W, H = 1920, 1080
SS = 2  # supersampling: draw at 2x, shrink for smooth edges

COLORS = {
    "bg": (14, 21, 18), "turf": (19, 32, 26), "line": (47, 67, 57), "text": (214, 224, 218),
    "muted": (111, 128, 120), "offense": (108, 142, 191), "defense": (232, 116, 59),
    "los": (79, 124, 255), "first_down": (227, 195, 79), "accent": (244, 211, 94),
    "bar": (40, 54, 48), "bar_top": (150, 165, 158), "man": (226, 226, 226), "zone": (84, 104, 96),
}

COVERAGE_ORDER = ["cover_0_man", "cover_1_man", "cover_2_man", "cover_2_zone", "cover_3_zone",
                  "cover_4_zone", "cover_6_zone", "prevent"]


def coverage_label(name):
    return str(name).lower().removeprefix("p_").replace("_", " ").title()


# ---------------------------------------------------------------- scene

@dataclass
class PlayInfo:
    matchup: str
    situation: str
    true_coverage: str
    los_x: float
    first_down_x: float
    offense: str = ""
    defense: str = ""


class Scene:
    """Positions and model state for one play at any time t (t in tracking frames, 0 = snap)."""

    def __init__(self, track, preds, info, key=None, lock_threshold=0.8):
        self.info, self.key = info, key
        piv = track.pivot_table(index="t", columns="nfl_id", values=["x", "y"]).sort_index().ffill().bfill()
        self.ts = piv.index.to_numpy(dtype=float)
        self.ids = list(piv["x"].columns)
        self.X, self.Y = piv["x"].to_numpy(), piv["y"].to_numpy()
        meta = track.drop_duplicates("nfl_id").set_index("nfl_id")
        self.meta = meta.loc[self.ids]
        self.t_end = float(self.ts[-1])

        cols = [f"p_{c}" for c in COVERAGE_ORDER if f"p_{c}" in preds]
        cols += [c for c in coverage_prob_columns(preds) if c not in cols]
        p = preds.sort_values("t")
        self.prob_cols, self.pt = cols, p["t"].to_numpy(dtype=float)
        self.P, self.pman = p[cols].to_numpy(), p["p_man"].to_numpy()
        self.lock_t = lock_in_time(p, lock_threshold)

    def positions(self, t):
        """(x, y) arrays for every player at time t, linearly interpolated between frames."""
        t = float(np.clip(t, self.ts[0], self.ts[-1]))
        i = int(np.clip(np.searchsorted(self.ts, t) - 1, 0, len(self.ts) - 2)) if len(self.ts) > 1 else 0
        if len(self.ts) == 1:
            return self.X[0], self.Y[0]
        w = (t - self.ts[i]) / (self.ts[i + 1] - self.ts[i])
        return self.X[i] * (1 - w) + self.X[i + 1] * w, self.Y[i] * (1 - w) + self.Y[i + 1] * w

    def probs(self, t):
        p = np.array([np.interp(t, self.pt, self.P[:, j]) for j in range(self.P.shape[1])])
        return p / p.sum()

    def p_man(self, t):
        return float(np.interp(t, self.pt, self.pman))

    def locked(self, t):
        return self.lock_t is not None and t >= self.lock_t

    def key_on(self, t):
        return self.key is not None and t >= self.key["t"]


# ---------------------------------------------------------------- drawing helpers

def _font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size * SS)


FONTS = {}


def font(size, bold=False):
    if (size, bold) not in FONTS:
        FONTS[(size, bold)] = _font(size, bold)
    return FONTS[(size, bold)]


def _s(*v):
    """1x layout units -> supersampled pixels."""
    return [x * SS for x in v]


def text(d, xy, s, size, color, bold=False, anchor="la"):
    d.text(_s(*xy), s, font=font(size, bold), fill=color, anchor=anchor)


def blend(c1, c2, a):
    return tuple(int(c1[i] * a + c2[i] * (1 - a)) for i in range(3))


class FieldView:
    """Maps field coordinates to the screen: offense moving up, as in end-zone film."""

    def __init__(self, scene, box=(60, 160, 1200, 880)):
        bx, by, bw, bh = box
        x0 = min(scene.info.los_x - 12, float(np.nanmin(scene.X)) - 2)
        x1 = max(scene.info.los_x + 25, float(np.nanmax(scene.X)) + 3)
        self.x0, self.x1 = x0, x1
        self.scale = min(bw / FIELD_WIDTH, bh / (x1 - x0))
        self.left = bx + (bw - FIELD_WIDTH * self.scale) / 2
        self.top = by

    def to_screen(self, x, y):
        return self.left + (FIELD_WIDTH - y) * self.scale, self.top + (self.x1 - x) * self.scale


def draw_field_2d(d, scene, view, t, frame_no):
    sc = view.scale
    fx0, fy0 = view.to_screen(view.x1, FIELD_WIDTH)
    fx1, fy1 = view.to_screen(view.x0, 0)
    d.rectangle(_s(fx0, fy0, fx1, fy1), fill=COLORS["turf"])
    for x in range(10, 111, 5):
        if view.x0 <= x <= view.x1:
            _, sy = view.to_screen(x, 0)
            d.line(_s(fx0, sy, fx1, sy), fill=COLORS["line"], width=(3 if x % 10 == 0 else 1) * SS)
            if x % 10 == 0 and 10 < x < 110:
                num = str(x - 10 if x <= 60 else 110 - x)
                text(d, (fx0 + 28, sy), num, 22, COLORS["line"], bold=True, anchor="mm")
                text(d, (fx1 - 28, sy), num, 22, COLORS["line"], bold=True, anchor="mm")
    for x in range(int(np.ceil(view.x0)), int(view.x1) + 1):
        if 10 < x < 110:
            _, sy = view.to_screen(x, 0)
            for hy in (HASH_FROM_SIDELINE, FIELD_WIDTH - HASH_FROM_SIDELINE):
                sx, _ = view.to_screen(x, hy)
                d.line(_s(sx - 0.35 * sc, sy, sx + 0.35 * sc, sy), fill=COLORS["line"], width=SS)
    for xline, color in ((scene.info.los_x, "los"), (scene.info.first_down_x, "first_down")):
        if view.x0 <= xline <= view.x1:
            _, sy = view.to_screen(xline, 0)
            d.line(_s(fx0, sy, fx1, sy), fill=COLORS[color], width=3 * SS)

    # Fading trails over the last 0.6 s
    r = 0.85 * sc
    for back in (6, 5, 4, 3, 2, 1):
        tx, ty = scene.positions(t - back)
        if t - back < 0:
            continue
        a = 0.35 * (1 - back / 7)
        for j, pid in enumerate(scene.ids):
            sx, sy = view.to_screen(tx[j], ty[j])
            col = blend(COLORS[scene.meta.loc[pid, "side"]], COLORS["turf"], a)
            rr = r * 0.35
            d.ellipse(_s(sx - rr, sy - rr, sx + rr, sy + rr), fill=col)

    xs, ys = scene.positions(t)
    for j, pid in enumerate(scene.ids):
        m = scene.meta.loc[pid]
        sx, sy = view.to_screen(xs[j], ys[j])
        is_qb = m["player_role"] == "Passer"
        d.ellipse(_s(sx - r, sy - r, sx + r, sy + r), fill=COLORS[m["side"]],
                  outline=(255, 255, 255) if is_qb else COLORS["bg"], width=(3 if is_qb else 2) * SS)
        text(d, (sx, sy), str(m["player_position"]), 13, COLORS["bg"], bold=True, anchor="mm")

    if scene.key_on(t) and scene.key["nfl_id"] in scene.ids:
        j = scene.ids.index(scene.key["nfl_id"])
        sx, sy = view.to_screen(xs[j], ys[j])
        rr = r * (1.75 + 0.25 * np.sin(frame_no / 4))
        d.ellipse(_s(sx - rr, sy - rr, sx + rr, sy + rr), outline=COLORS["accent"], width=4 * SS)


def draw_hud(d, scene, t, ended=False, panel=(1330, 160, 530)):
    """Header, coverage bars, man/zone split and captions. Reused by the video overlay."""
    info = scene.info
    text(d, (60, 42), f"{info.matchup}   ·   {info.situation}", 28, COLORS["text"], bold=True)
    status, scol = ("LOCKED IN", COLORS["accent"]) if scene.locked(t) else ("READING...", COLORS["muted"])
    text(d, (60, 92), "Pre-snap" if t < 0 else f"{t / 10:.1f}s after the snap", 24, COLORS["text"])
    text(d, (360, 92), status, 24, scol, bold=True)

    px, py, pw = panel
    text(d, (px, py - 8), "MODEL'S COVERAGE READ", 16, COLORS["muted"], bold=True, anchor="ls")
    probs = scene.probs(t)
    top = int(probs.argmax())
    row_h = 62
    for i, (col, p) in enumerate(zip(scene.prob_cols, probs)):
        y = py + 14 + i * row_h
        is_top = i == top
        tcol = COLORS["text"] if is_top else COLORS["muted"]
        text(d, (px, y), coverage_label(col), 20, tcol, bold=is_top)
        text(d, (px + pw, y), f"{p:.0%}", 20, tcol, bold=is_top, anchor="ra")
        d.rectangle(_s(px, y + 30, px + pw, y + 44), fill=COLORS["bar"])
        fill = COLORS["accent"] if (is_top and scene.locked(t)) else COLORS["bar_top"] if is_top else COLORS["muted"]
        d.rectangle(_s(px, y + 30, px + pw * p, y + 44), fill=fill)

    y = py + 14 + len(probs) * row_h + 14
    pm = scene.p_man(t)
    text(d, (px, y), f"MAN {pm:.0%}", 16, COLORS["man"], bold=True)
    text(d, (px + pw, y), f"ZONE {1 - pm:.0%}", 16, COLORS["muted"], bold=True, anchor="ra")
    d.rectangle(_s(px, y + 26, px + pw, y + 40), fill=COLORS["zone"])
    d.rectangle(_s(px, y + 26, px + pw * pm, y + 40), fill=COLORS["man"])

    y += 70
    if scene.locked(t):
        text(d, (px, y), f"LOCKED IN at {scene.lock_t / 10:.1f}s", 20, COLORS["accent"], bold=True)
        y += 34
    if scene.key_on(t):
        k = scene.key
        text(d, (px, y), "◎ GAVE IT AWAY", 18, COLORS["accent"], bold=True)
        text(d, (px, y + 28), f"{k['position']} {k['name']}", 22, COLORS["text"], bold=True)
        text(d, (px, y + 58), k["tell"], 20, COLORS["text"])
        y += 96
    if ended:
        pred = scene.prob_cols[top]
        right = coverage_label(pred) == coverage_label(info.true_coverage)
        text(d, (px, y + 6), f"Actual: {coverage_label(info.true_coverage)}  " + ("✓" if right else "✗"),
             22, COLORS["accent"] if right else COLORS["defense"], bold=True)

    text(d, (60, H - 34), "Tracking: NFL Big Data Bowl 2026  ·  Model: LightGBM read at each 0.1 s  ·  "
                          "BHCW Coverage Reader", 15, COLORS["muted"])


# ---------------------------------------------------------------- video

def timeline(scene, fps=30, speed=0.5, pre_roll=0.6, freeze=1.4, end_hold=2.2):
    """List of (t, ended) for every output frame: pre-roll, slow-motion play, freeze at the key moment, end hold."""
    dt = 10 * speed / fps            # tracking frames advanced per output frame
    freeze_t = scene.key["t"] if scene.key else scene.lock_t
    out = [(0.0, False)] * int(pre_roll * fps)
    t, frozen = 0.0, False
    while t <= scene.t_end:
        out.append((t, False))
        if not frozen and freeze_t is not None and t >= freeze_t:
            out += [(t, False)] * int(freeze * fps)
            frozen = True
        t += dt
    out += [(scene.t_end, True)] * int(end_hold * fps)
    return out


def render_frame(scene, view, t, frame_no, ended):
    img = Image.new("RGB", (W * SS, H * SS), COLORS["bg"])
    d = ImageDraw.Draw(img)
    draw_field_2d(d, scene, view, t, frame_no)
    draw_hud(d, scene, t, ended)
    return img.resize((W, H), Image.LANCZOS)


def render_mp4(scene, path, fps=30, speed=0.5):
    view = FieldView(scene)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = timeline(scene, fps, speed)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8) as w:
        for i, (t, ended) in enumerate(frames):
            w.append_data(np.asarray(render_frame(scene, view, t, i, ended)))
    return len(frames)


def load_scene(cfg, game_id, play_id):
    """Build a Scene for one play from the processed data and outputs."""
    import pandas as pd

    out, proc = cfg["paths"]["outputs"] / "predictions", cfg["paths"]["processed"]
    preds = pd.read_parquet(out / "predictions.parquet", filters=[("game_id", "==", game_id),
                                                                  ("play_id", "==", play_id)])
    if preds.empty:
        raise ValueError(f"No predictions for game {game_id} play {play_id}")
    plays = pd.read_parquet(proc / "plays_clean.parquet")
    p = plays[(plays["game_id"] == game_id) & (plays["play_id"] == play_id)].iloc[0]
    track = pd.read_parquet(proc / f"tracking_clean_week_{p['week']}.parquet",
                            filters=[("game_id", "==", game_id), ("play_id", "==", play_id)])

    key = None
    kd_path = out / "key_defenders.parquet"
    if kd_path.exists():
        kd = pd.read_parquet(kd_path, filters=[("game_id", "==", game_id), ("play_id", "==", play_id)])
        if len(kd):
            k = kd.iloc[0]
            key = {"nfl_id": int(k["key_defender_nfl_id"]), "t": int(k["t_explain"]),
                   "position": k["key_position"], "name": k["key_name"], "tell": k["tell"]}
            for col in ("p_real", "p_frozen", "explained_coverage"):
                if col in k:
                    key[col] = k[col]

    down = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}.get(int(p["down"]), str(p["down"]))
    los_x = float(track["los_x"].iloc[0])
    info = PlayInfo(
        matchup=f"{p['defensive_team']} defense vs {p['possession_team']}",
        situation=f"Q{p['quarter']} {p['game_clock']}  ·  {down} & {int(p['yards_to_go'])}  ·  Wk {p['week']}",
        true_coverage=p["team_coverage_type"], los_x=los_x, first_down_x=los_x + float(p["yards_to_go"]),
        offense=p["possession_team"], defense=p["defensive_team"],
    )
    return Scene(track, preds, info, key)
