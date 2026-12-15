import pandas as pd

from src.render import PlayInfo, Scene, render_frame, timeline, FieldView


def make_scene(key=True):
    track = pd.DataFrame([
        dict(t=t, nfl_id=pid, side=side, player_role=role, player_position=pos, x=x + t, y=y)
        for t in range(6)
        for pid, side, role, pos, x, y in ((1, "offense", "Passer", "QB", 35.0, 26.0),
                                           (2, "defense", "Defensive Coverage", "FS", 50.0, 26.0))
    ])
    preds = pd.DataFrame({"t": [0, 2, 5], "p_cover_3_zone": [0.4, 0.9, 0.95],
                          "p_cover_1_man": [0.6, 0.1, 0.05], "p_man": [0.6, 0.1, 0.05]})
    info = PlayInfo("A defense vs B", "Q1 15:00", "COVER_3_ZONE", 40.0, 50.0)
    k = {"nfl_id": 2, "t": 2, "position": "FS", "name": "Test Player", "tell": "bailed deep"} if key else None
    return Scene(track, preds, info, k)


def test_positions_interpolate_between_frames():
    xs, _ = make_scene().positions(2.5)
    assert abs(xs[1] - 52.5) < 1e-9  # FS: 50 + 2.5


def test_probabilities_interpolate_and_sum_to_one():
    p = make_scene().probs(1.0)
    assert abs(p.sum() - 1) < 1e-9
    # Columns follow COVERAGE_ORDER (Cover 1 Man first); halfway between slices 0 and 2
    assert abs(p[0] - 0.35) < 1e-9 and abs(p[1] - 0.65) < 1e-9


def test_lock_and_freeze():
    s = make_scene()
    assert s.lock_t == 2 and not s.locked(1.9) and s.locked(2.0)
    frames = timeline(s, fps=30, speed=0.5, pre_roll=0, freeze=1.0, end_hold=0)
    ts = [t for t, _ in frames]
    assert max(ts.count(t) for t in set(ts)) >= 30  # one frame held for a second


def test_frame_renders():
    s = make_scene()
    img = render_frame(s, FieldView(s), 3.0, 0, ended=True)
    assert img.size == (1920, 1080)
