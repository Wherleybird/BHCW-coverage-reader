import pandas as pd

from src.predict import lock_in_time, lock_in_times


def make_preds():
    # Play 1: unsure, confident, dips, then confident for good -> locks at t=3
    # Play 2: confident from the start -> locks at t=0
    # Play 3: never confident -> None
    rows = []
    for play, confs in {1: [0.5, 0.9, 0.6, 0.85, 0.9], 2: [0.9] * 5, 3: [0.4] * 5}.items():
        for t, c in zip([0, 1, 2, 3, 4], confs):
            rows.append(dict(game_id=1, play_id=play, t=t, p_cover_3_zone=c, p_cover_1_man=1 - c,
                             p_man=1 - c, p_zone=c))
    return pd.DataFrame(rows)


def test_lock_in_time_single_play():
    p = make_preds()
    assert lock_in_time(p[p.play_id == 1]) == 3
    assert lock_in_time(p[p.play_id == 2]) == 0
    assert lock_in_time(p[p.play_id == 3]) is None


def test_vectorized_matches_single_play():
    p = make_preds()
    many = lock_in_times(p)
    for play in (1, 2, 3):
        single = lock_in_time(p[p.play_id == play])
        got = many.loc[(1, play)]
        assert (pd.isna(got) and single is None) or got == single
