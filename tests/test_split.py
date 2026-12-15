import pandas as pd

from src.split import split_by_week

CFG = {"train_weeks": [1, 2, 3, 4, 5, 6], "val_weeks": [7], "test_weeks": [8, 9]}


def test_no_game_in_two_splits():
    games = pd.DataFrame({"gameId": range(9), "week": range(1, 10)})
    plays = pd.DataFrame({"gameId": [g for g in range(9) for _ in range(5)], "playId": range(45)})
    splits = split_by_week(plays, games, CFG)
    ids = {name: set(df["gameId"]) for name, df in splits.items()}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert sum(len(df) for df in splits.values()) == len(plays)
