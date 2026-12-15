import cv2
import numpy as np
import pytest

import src.video.broadcast as bc
from src.video.camera import FIELD_W
from src.video.players import vivid
from tests.test_render import make_scene


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No roster or headshot downloads in tests."""
    monkeypatch.setattr(bc, "player_details", lambda nfl_id: {"number": "31", "team": "BUF", "name": "Test Player"})
    monkeypatch.setattr(bc, "headshot", lambda nfl_id: None)


def camera():
    """Field -> 1920x1080 pixels: offense (+x) moves toward screen-left, low y at the top."""
    return np.array([[-16.0, 0, 1900], [0, 16.0, 120], [0, 0, 1]])


def test_vivid_brightens_dark_team_colors():
    assert max(vivid("BUF")) > 200                 # navy -> bright royal blue
    r, g, b = vivid("LV")
    assert min(r, g, b) > 150                       # black -> silver secondary


def test_zone_polygons_cover_the_field_width():
    zones = bc.zone_polygons("p_cover_3_zone", 30.0)
    assert len(zones) == 3 and all(lab == "DEEP THIRD" for _, lab in zones)
    assert zones[0][0][:, 1].min() == 0 and abs(zones[-1][0][:, 1].max() - FIELD_W) < 1e-9
    assert zones[0][0][:, 0].min() == 42.0          # starts 12 yards past the line
    assert bc.zone_polygons("p_cover_1_man", 30.0) == []


def test_canvas_reads_upright_on_screen():
    A, size = bc._canvas_axes(camera(), 40, 64, ppy=10)
    p0 = camera() @ A @ [0, 0, 1]
    p1 = camera() @ A @ [100, 0, 1]                  # one step along a line of text
    p2 = camera() @ A @ [0, 100, 1]                  # one step down the text
    assert p1[0] / p1[2] > p0[0] / p0[2]            # text runs left -> right
    assert p2[1] / p2[2] > p0[1] / p0[2]            # and top -> bottom
    assert size == (240, int(FIELD_W * 10))


def test_turf_mask_keeps_lines_but_not_players():
    img = np.zeros((540, 960, 3), np.uint8)
    img[:] = (40, 120, 50)                          # turf (BGR)
    cv2.line(img, (100, 0), (100, 539), (255, 255, 255), 3)   # yard line
    cv2.rectangle(img, (500, 200), (540, 260), (250, 250, 250), -1)  # white jersey
    m = bc.turf_mask(img)
    assert m[300, 300] > 0.95 and m[300, 100] > 0.8 and m[230, 520] < 0.1


def test_ground_paints_only_on_turf():
    g = bc.Ground(100, 100)
    g.shape([(20, 20), (80, 20), (80, 80), (20, 80)], (255, 0, 0), 1.0, fill=True)
    img = np.full((100, 100, 3), 50, np.float32)
    on = g.composite(img, np.ones((100, 100), np.float32))
    off = g.composite(img, np.zeros((100, 100), np.float32))
    assert on[50, 50, 0] < 5 and on[50, 50, 2] > 250  # red, in BGR
    assert np.allclose(off, img)


def test_animation_counters():
    s = make_scene()                                # locks at t = 2, key revealed at t = 2
    plan = [(0, t, False) for t in (0, 1, 2, 2, 3)]
    a = bc.animation_counters(plan, s)
    assert a[1]["since_lock"] is None and a[2]["since_lock"] == 0 and a[4]["since_key"] == 2


def test_broadcast_frame_renders():
    s = make_scene()
    s.info.offense, s.info.defense = "LAC", "BUF"
    s.key.update(p_real=0.81, p_frozen=0.35)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:] = (40, 120, 50)
    anim = {"since_lock": 30, "since_key": 30}
    img = bc.compose_broadcast(frame, camera(), s, 3.0, 40, False, anim)
    assert img.size == (1920, 1080)
    end = bc.compose_broadcast(frame, camera(), s, 6.0, 90, True, anim)
    assert end.size == (1920, 1080)
