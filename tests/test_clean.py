import pandas as pd

from src.clean import add_snap_time, filter_pass_plays, normalize_direction


def make_tracking(direction):
    """One play: a player running toward the offense's goal for 3 frames, snap at frame 2."""
    xs = [50, 52, 54] if direction == "right" else [70, 68, 66]
    return pd.DataFrame({
        "gameId": 1, "playId": 1, "nflId": 10.0, "frameId": [1, 2, 3],
        "frameType": ["BEFORE_SNAP", "SNAP", "AFTER_SNAP"], "club": "AAA",
        "playDirection": direction, "x": xs, "y": [10.0, 10.0, 10.0],
        "o": [90.0] * 3, "dir": [90.0] * 3 if direction == "right" else [270.0] * 3,
        "event": [None, "ball_snap", None],
    })


def test_offense_moves_toward_increasing_x():
    for direction in ("left", "right"):
        df = normalize_direction(make_tracking(direction))
        assert df["x"].is_monotonic_increasing, direction


def test_left_plays_flip_angles():
    df = normalize_direction(make_tracking("left"))
    assert (df["dir"] == 90.0).all()


def test_snap_frame_is_t_zero():
    df = add_snap_time(make_tracking("right"))
    assert df.loc[df["frameType"] == "SNAP", "t"].tolist() == [0]
    assert df["t"].tolist() == [-1, 0, 1]


def test_filter_keeps_only_labeled_dropbacks():
    plays = pd.DataFrame({
        "gameId": [1, 1, 1, 1], "playId": [1, 2, 3, 4],
        "pff_manZone": ["Man", "Zone", "Other", "Zone"],
        "pff_passCoverage": ["Cover-1", "Cover-3", "Red Zone", None],
        "isDropback": [True, True, True, True],
    })
    out = filter_pass_plays(plays)
    assert out["playId"].tolist() == [1, 2]
    assert out["is_man"].tolist() == [1, 0]
