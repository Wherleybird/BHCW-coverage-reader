import pandas as pd

from src.features import frame_metrics


def make_play():
    """Snap (t=0) and t=1. A defender runs stride-for-stride with a receiver; a QB sits behind the line."""
    rows = []
    for t in (0, 1):
        rows += [
            # receiver at y=10 running straight downfield (+x, dir=90)
            dict(nfl_id=1, side="offense", player_role="Other Route Runner",
                 x=40.0 + t, y=10.0, s=5.0, dir=90.0, o=90.0),
            # QB 5 yards behind the line in the middle of the field
            dict(nfl_id=2, side="offense", player_role="Passer",
                 x=35.0, y=26.65, s=0.0, dir=0.0, o=90.0),
            # defender 2 yards off the receiver, same speed and direction, hips facing the QB side (270)
            dict(nfl_id=3, side="defense", player_role="Defensive Coverage",
                 x=42.0 + t, y=10.0, s=5.0, dir=90.0, o=270.0),
        ]
        for r in rows[-3:]:
            r.update(game_id=1, play_id=1, frame_id=t + 1, t=t, los_x=40.0)
    return pd.DataFrame(rows)


def test_mirroring_defender_has_zero_velocity_difference():
    fm = frame_metrics(make_play())
    assert len(fm) == 2  # one defender, two frames
    assert (fm["vel_diff"].abs() < 1e-4).all()
    assert (fm["rec_dist"] - 2.0).abs().max() < 1e-4
    assert (fm["cushion"] - 2.0).abs().max() < 1e-4


def test_depth_and_movement_since_snap():
    fm = frame_metrics(make_play()).set_index("t")
    assert fm.loc[0, "depth"] == 2.0
    assert fm.loc[1, "d_depth"] == 1.0
    assert fm.loc[0, "disp"] == 0.0


def test_hips_facing_qb():
    # From the defender (x=42, y=10) the QB (x=35, y=26.65) is at a bearing of about 337 deg
    play = make_play()
    is_def = play["side"] == "defense"
    play.loc[is_def, "o"] = 330.0
    assert (frame_metrics(play)["hip_to_qb"] < 15).all()
    play.loc[is_def, "o"] = 150.0  # turned away from the QB
    assert (frame_metrics(play)["hip_to_qb"] > 165).all()
