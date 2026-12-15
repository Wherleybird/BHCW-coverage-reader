import pandas as pd

from src.explain import PERTURB, _replays, describe_tell


def make_track():
    """Two defenders who both move between t=0 and t=1, plus one receiver."""
    rows = []
    for t in (0, 1):
        for nfl_id, side, x in ((1, "offense", 40.0), (2, "defense", 45.0), (3, "defense", 50.0)):
            rows.append(dict(game_id=1, play_id=7, frame_id=t + 1, t=t, nfl_id=nfl_id, side=side,
                             player_role="Defensive Coverage" if side == "defense" else "Other Route Runner",
                             x=x + 2 * t, y=20.0, s=4.0, a=0.0, dir=90.0, o=90.0, los_x=40.0))
    return pd.DataFrame(rows)


def test_replays_freeze_only_one_defender():
    rep = _replays(make_track())
    assert sorted(rep["k"].unique()) == [0, 1, 2]
    assert set(rep["play_id"]) == {7 * PERTURB + k for k in (0, 1, 2)}
    real = rep[rep["k"] == 0]
    assert (real[real["t"] == 1]["s"] == 4.0).all()  # real play untouched
    for k in (1, 2):
        r = rep[(rep["k"] == k) & (rep["t"] == 1)]
        frozen = r[r["nfl_id"] == r["frozen_id"]].iloc[0]
        others = r[r["nfl_id"] != r["frozen_id"]]
        assert frozen["s"] == 0.0 and frozen["x"] == {1: 45.0, 2: 50.0}[k]  # back at his snap spot
        assert (others["s"] == 4.0).all()


def test_tells():
    base = dict(vel_diff=5.0, rec_dist=8.0, y0=10.0, y=10.0, d_depth=0.0, vx=0.0, v_to_mid=0.0,
                hip_to_qb=90.0, disp=0.0)
    assert describe_tell(base | dict(d_depth=3.0)) == "bailed deep"
    assert describe_tell(base | dict(vx=-4.0)) == "drove downhill"         # heading downhill fast
    assert describe_tell(base | dict(y=13.0, y0=10.0)) == "rotated toward the middle"
    assert describe_tell(base | dict(vel_diff=0.5, rec_dist=1.5)) == "ran stride for stride with his receiver"
    assert describe_tell(base | dict(hip_to_qb=20.0)) == "sat square, reading the QB"
