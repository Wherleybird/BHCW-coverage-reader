import pandas as pd

from src.split import split_by_week

CFG = {"train_weeks": list(range(1, 13)), "val_weeks": [13, 14], "test_weeks": [15, 16, 17, 18]}


def test_no_game_in_two_splits():
    # 18 games, one per week, 5 plays each
    plays = pd.DataFrame({
        "game_id": [g for g in range(18) for _ in range(5)],
        "week": [g + 1 for g in range(18) for _ in range(5)],
        "play_id": range(90),
    })
    splits = split_by_week(plays, CFG)
    ids = {name: set(df["game_id"]) for name, df in splits.items()}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert sum(len(df) for df in splits.values()) == len(plays)
