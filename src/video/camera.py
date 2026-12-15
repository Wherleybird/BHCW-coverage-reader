"""Map field coordinates onto video frames.

A homography H (3x3) maps a point on the field (x, y in yards, the cleaned
coordinates where the offense moves toward +x and low y is the offense's right)
to a pixel in one video frame. We get it in three steps:

  1. fit_homography: from 4+ points the user clicked and labeled on one frame.
  2. line_fix: an absolute fix from the painted lines. Each yard line and hash
     row is fitted near where the current H predicts it, and their intersections
     (exact, known field points) give a new H.
  3. track_homographies: follow the camera's pan/zoom frame to frame (optical
     flow on the turf), resetting to a line_fix whenever one succeeds, so every
     frame gets its own H without drifting.
     Tracking stops at a camera cut (when the frames stop matching).
"""
import re

import cv2
import numpy as np

FIELD_W = 160 / 3
HASH_RIGHT = 23.58            # offense's right hash (y measured from the offense's right sideline)
HASH_LEFT = FIELD_W - 23.58   # offense's left hash


# ---------------------------------------------------------------- labels

def parse_label(label, possession_team, offense_screen_dir):
    """'LAC 10 top' -> field (x, y).

    Grammar:  [TEAM | OWN | OPP] <yard number | GOAL> <TOP | BOTTOM> [SIDELINE]
      TEAM/OWN/OPP: whose half the yard line is in (OWN = the offense's own half).
                    Not needed for the 50.
      TOP/BOTTOM:   which hash row (or sideline, with SIDELINE) as seen on screen.
    offense_screen_dir: 'left' or 'right', the way the offense is moving on screen.
    """
    tok = label.upper().replace(",", " ").split()
    if not tok:
        raise ValueError("empty label")
    side = None
    if tok[0] in ("OWN", "OPP") or re.fullmatch(r"[A-Z]{2,3}", tok[0]) and tok[0] not in ("TOP", "BOTTOM", "BOT"):
        side, tok = tok[0], tok[1:]
    if not tok:
        raise ValueError("missing yard number")
    yard = 0 if tok[0] == "GOAL" else int(tok[0])
    if not 0 <= yard <= 50:
        raise ValueError("yard number must be 0-50 (or GOAL)")
    rest = set(tok[1:])
    top = bool(rest & {"TOP", "T"})
    bottom = bool(rest & {"BOTTOM", "BOT", "B"})
    if top == bottom:
        raise ValueError("say TOP or BOTTOM")
    sideline = bool(rest & {"SIDELINE", "SIDE", "S"})

    if yard == 50:
        x = 60.0
    else:
        if side is None:
            raise ValueError("say whose half: OWN, OPP or a team, e.g. 'LAC 10 top'")
        own = side == "OWN" or side == possession_team.upper()
        x = 10.0 + yard if own else 110.0 - yard

    # Offense moving left on screen -> its right side is at the top of the screen (and vice versa)
    top_is_right = offense_screen_dir.lower() == "left"
    on_right = top == top_is_right
    if sideline:
        y = 0.0 if on_right else FIELD_W
    else:
        y = HASH_RIGHT if on_right else HASH_LEFT
    return x, y


# ---------------------------------------------------------------- homography

def project(H, xy):
    """Field points (N, 2) -> pixels (N, 2)."""
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def fit_homography(field_xy, pixel_xy):
    if len(field_xy) < 4:
        raise ValueError("need at least 4 labeled points")
    H, _ = cv2.findHomography(np.float64(field_xy), np.float64(pixel_xy), 0)
    if H is None:
        raise ValueError("points don't define a homography (are 3 of them on one line?)")
    return H


def reprojection_error(H, field_xy, pixel_xy):
    return float(np.linalg.norm(project(H, field_xy) - np.asarray(pixel_xy), axis=1).mean())


def field_segments():
    """Painted lines as field-coordinate segments: yard lines every 5, sidelines, goal lines, hashes."""
    segs = [((x, 0), (x, FIELD_W)) for x in range(10, 111, 5)]
    segs += [((0, 0), (120, 0)), ((0, FIELD_W), (120, FIELD_W))]
    for x in range(11, 110):
        if x % 5:
            for hy in (HASH_RIGHT, HASH_LEFT):
                segs.append(((x, hy - 0.33), (x, hy + 0.33)))
    return segs


def draw_lines_template(H, shape, thickness=2):
    """Image of the field's painted lines as they'd appear under H."""
    img = np.zeros(shape[:2], np.uint8)
    for a, b in field_segments():
        # sample along the segment so lines that leave the frame stay well behaved
        pts = project(H, np.linspace(a, b, 12))
        ok = np.all(np.isfinite(pts), axis=1)
        pts = pts[ok]
        if len(pts) >= 2:
            cv2.polylines(img, [np.int32(np.round(pts))], False, 255, thickness, cv2.LINE_AA)
    return img


def white_mask(frame_bgr):
    """Bright, unsaturated pixels: the painted lines (and jerseys, which ECC tolerates)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
    return m


def field_mask(H, shape, margin=0.0):
    corners = project(H, [(0 - margin, 0 - margin), (120 + margin, 0 - margin),
                          (120 + margin, FIELD_W + margin), (0 - margin, FIELD_W + margin)])
    m = np.zeros(shape[:2], np.uint8)
    if np.all(np.isfinite(corners)):
        cv2.fillPoly(m, [np.int32(corners)], 255)
    return m


def template_points():
    """Field points on the painted markings: along every 5-yard line, plus every hash mark."""
    pts = [(x, y) for x in range(10, 111, 5) for y in np.arange(0.5, FIELD_W, 0.5)]
    pts += [(x, hy) for x in range(11, 110) if x % 5 for hy in (HASH_RIGHT, HASH_LEFT)]
    return np.array(pts, dtype=np.float64)


TEMPLATE = template_points()


def _nearest_white(mask):
    """For every pixel, the coordinates of the nearest white (line) pixel and the distance to it."""
    dist, labels = cv2.distanceTransformWithLabels(255 - mask, cv2.DIST_L2, 5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(mask)
    lut = np.zeros((labels.max() + 1, 2), np.float64)
    # labels number the zero pixels of (255 - mask), i.e. the white pixels, in raster order
    lut[labels[ys, xs]] = np.c_[xs, ys]
    return dist, labels, lut


def line_alignment_error(frame_bgr, H):
    """Median distance (px) from projected markings to the nearest painted-white pixel. Lower = better."""
    mask = white_mask(frame_bgr)
    dist, _, _ = _nearest_white(mask)
    p = project(H, TEMPLATE)
    h, w = mask.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    p = np.int32(p[ok])
    return float(np.median(dist[p[:, 1], p[:, 0]])) if len(p) else np.inf


def _step(prev_gray, gray, H_prev, shape):
    """Camera motion between two consecutive frames, measured on the turf. Returns (M, inlier_ratio)."""
    mask = field_mask(H_prev, shape)
    pts = cv2.goodFeaturesToTrack(prev_gray, 500, 0.01, 6, mask=mask)
    if pts is None or len(pts) < 20:
        return None, 0.0
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(21, 21), maxLevel=3)
    st = st.reshape(-1).astype(bool)
    if st.sum() < 20:
        return None, 0.0
    M, inl = cv2.findHomography(pts[st], nxt[st], cv2.RANSAC, 2.0)
    if M is None:
        return None, 0.0
    return M, float(inl.mean())


def _inside(p, w, h):
    return (p[..., 0] >= 0) & (p[..., 0] < w) & (p[..., 1] >= 0) & (p[..., 1] < h)


def _fit_marking(mask, p0, p1, search=8, step=5, max_run=7, min_pts=6, min_span=50):
    """Fit the painted line nearest the predicted image segment p0 -> p1.

    Walks along the prediction, looks across it for a thin white run, and fits a
    straight line through the hits (dropping outliers such as jerseys and numbers).
    Returns (point, unit_direction) or None.
    """
    h, w = mask.shape
    v = p1 - p0
    length = float(np.linalg.norm(v))
    if not np.isfinite(length) or length < 1:
        return None
    u = v / length
    n = np.array([-u[1], u[0]])
    offs = np.arange(-search, search + 1)
    hits = []
    for s in np.arange(0, length, step):
        c = p0 + u * s
        if not _inside(c, w, h):
            continue
        q = np.round(c + offs[:, None] * n).astype(int)
        ok = _inside(q, w, h)
        white = np.zeros(len(offs), bool)
        white[ok] = mask[q[ok, 1], q[ok, 0]] > 0
        if not white.any():
            continue
        idx = np.flatnonzero(white)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        runs = [r for r in runs if len(r) <= max_run]
        if runs:
            best = min(runs, key=lambda r: abs(offs[r].mean()))
            hits.append(c + offs[best].mean() * n)
    if len(hits) < min_pts:
        return None
    pts = np.array(hits, np.float32)
    for _ in range(2):  # fit, drop points far from the line, refit
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        d = np.abs((pts[:, 0] - x0) * vy - (pts[:, 1] - y0) * vx)
        keep = d < 1.5
        if keep.sum() < min_pts:
            return None
        pts = pts[keep]
    span = np.ptp(pts @ np.array([vx, vy], np.float32))
    if span < min_span:
        return None
    return np.array([x0, y0], float), np.array([vx, vy], float)


def _intersect(a, b):
    (p, u), (q, v) = a, b
    m = np.array([u, -v]).T
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    s, _ = np.linalg.solve(m, q - p)
    return p + s * u


def line_fix(frame_bgr, H_guess, max_move=25.0, min_points=6, max_resid=1.5):
    """Absolute camera fix from the painted lines, given a rough H. Returns H or None.

    Fits each yard line and each hash row near where H_guess predicts it, then uses
    their intersections (exact, known field points) to fit a new H. Rejected if it
    disagrees with H_guess by more than max_move px (a likely mix-up with the next line).
    """
    mask = white_mask(frame_bgr)
    h, w = mask.shape
    yard = {}
    for x in range(10, 111, 5):
        p0, p1 = project(H_guess, [(x, 0), (x, FIELD_W)])
        f = _fit_marking(mask, p0, p1)
        if f is not None:
            yard[x] = f
    rows = {}
    for hy in (HASH_RIGHT, HASH_LEFT, 0.0, FIELD_W):
        p0, p1 = project(H_guess, [(0, hy), (120, hy)])
        f = _fit_marking(mask, p0, p1, step=3, min_pts=5 if hy in (HASH_RIGHT, HASH_LEFT) else 6)
        if f is not None:
            rows[hy] = f
    src, dst = [], []
    for x, fl in yard.items():
        for hy, fr in rows.items():
            p = _intersect(fl, fr)
            if p is not None and _inside(p, w, h):
                src.append((x, hy))
                dst.append(p)
    if len(src) < min_points or len({s[1] for s in src}) < 2:
        return None
    src, dst = np.array(src, float), np.array(dst, float)
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None or reprojection_error(H, src, dst) > max_resid:
        return None
    grid = np.array([(x, y) for x in range(10, 111, 10) for y in (5, 20, 35, 50)], float)
    pg, ph = project(H_guess, grid), project(H, grid)
    vis = _inside(pg, w, h)
    if not vis.any() or np.linalg.norm(pg[vis] - ph[vis], axis=1).max() > max_move:
        return None
    return H


def track_homographies(frames, key_idx, H_key, start=0, end=None, refine=True, min_inliers=0.35):
    """H for every frame in [start, end], following the camera out from key_idx in both directions.

    The camera is followed by frame-to-frame motion on the turf (that chain is never
    fed the corrections, so line snapping can't make it drift). Each frame's output
    then takes the across-the-lines correction from snapping to the painted lines.
    Returns {frame_index: H}. Stops early in a direction at a camera cut.
    """
    end = len(frames) - 1 if end is None else end
    shape = frames[0].shape
    grays = {}

    def gray(i):
        if i not in grays:
            grays[i] = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        return grays[i]

    Hs = {key_idx: H_key}
    for direction in (1, -1):
        H_motion = H_key
        rng = range(key_idx + 1, end + 1) if direction == 1 else range(key_idx - 1, start - 1, -1)
        prev = key_idx
        for i in rng:
            M, ratio = _step(gray(prev), gray(i), H_motion, shape)
            if M is None or ratio < min_inliers:
                break  # camera cut or lost track
            H_motion = M @ H_motion
            if refine:
                fix = line_fix(frames[i], H_motion)
                if fix is not None:
                    H_motion = fix  # absolute fix from the painted lines: drift reset
            Hs[i] = H_motion
            prev = i
    return dict(sorted(Hs.items()))


def circle_polygon(H, x, y, r=1.0, n=28):
    """A circle of radius r yards on the field, projected to the frame (perspective-correct ellipse)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return project(H, np.c_[x + r * np.cos(a), y + r * np.sin(a)])
