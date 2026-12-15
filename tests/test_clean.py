import pandas as pd

from src.clean import add_snap_time, clean_week, filter_pass_plays, normalize_direction


def make_tracking(direction):
    """One play: a defender running toward the offense's goal for 3 frames. Frame 1 is the snap."""
    xs = [50.0, 52.0, 54.0] if direction == "right" else [70.0, 68.0, 66.0]
    return pd.DataFrame({
        "game_id": 1, "play_id": 1, "nfl_id": 10, "frame_id": [1, 2, 3],
        "play_direction": direction, "absolute_yardline_number": 45.0 if direction == "right" else 75.0,
        "player_position": "CB", "player_side": "Defense", "player_role": "Defensive Coverage",
        "x": xs, "y": [10.0] * 3, "s": [1.0] * 3, "a": [0.0] * 3,
        "o": [90.0] * 3, "dir": [90.0] * 3 if direction == "right" else [270.0] * 3,
        "week": 1,
    })


def make_plays():
    return pd.DataFrame({
        "game_id": 1, "play_id": [1, 2, 3, 4], "week": 1, "defensive_team": "KC",
        "team_coverage_man_zone": ["MAN_COVERAGE", "ZONE_COVERAGE", "ZONE_COVERAGE", None],
        "team_coverage_type": ["COVER_1_MAN", "COVER_3_ZONE", "COVER_3_ZONE", None],
        "play_nullified_by_penalty": ["N", "N", "Y", "N"],
    })


def test_offense_moves_toward_increasing_x():
    for direction in ("left", "right"):
        df = normalize_direction(make_tracking(direction))
        assert df["x"].is_monotonic_increasing, direction


def test_left_plays_flip_angles_and_los():
    df = normalize_direction(make_tracking("left"))
    assert (df["dir"] == 90.0).all()
    assert (df["los_x"] == 45.0).all()  # 120 - 75


def test_first_frame_is_t_zero():
    df = add_snap_time(make_tracking("right"))
    assert df["t"].tolist() == [0, 1, 2]


def test_filter_keeps_labeled_plays_not_nullified():
    out = filter_pass_plays(make_plays())
    assert out["play_id"].tolist() == [1, 2]
    assert out["is_man"].tolist() == [1, 0]


def test_coverage_map_applies():
    out = filter_pass_plays(make_plays(), {"COVER_1_MAN": "C1", "COVER_3_ZONE": "C3"})
    assert out["coverage"].tolist() == ["C1", "C3"]


def test_clean_week_end_to_end():
    df = clean_week(make_tracking("left"), filter_pass_plays(make_plays()), max_t=1)
    assert df["t"].tolist() == [0, 1]
    assert (df["side"] == "defense").all()
    assert (df["is_man"] == 1).all()
