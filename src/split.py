"""Split by week (and therefore by game) so no game is in two splits.

Splitting by play would leak: the model would see a team's alignments from the
same game in both train and test, and the accuracy would look better than it is.
"""


def add_week(df, games):
    return df.merge(games[["gameId", "week"]], on="gameId", how="left")


def split_by_week(df, games, cfg):
    """Return {'train': df, 'val': df, 'test': df}. `df` needs a gameId column."""
    if "week" not in df:
        df = add_week(df, games)
    if df["week"].isna().any():
        raise ValueError("Some rows have no week. Check that games.csv covers every gameId.")
    return {
        name: df[df["week"].isin(cfg[f"{name}_weeks"])].reset_index(drop=True)
        for name in ("train", "val", "test")
    }
