"""Split by week (and therefore by game) so no game is in two splits.

Splitting by play would leak: the model would see a team's alignments from the
same game in both train and test, and the accuracy would look better than it is.
"""


def split_by_week(df, cfg):
    """Return {'train': df, 'val': df, 'test': df}. `df` needs a `week` column."""
    if "week" not in df:
        raise ValueError("df needs a `week` column (plays and cleaned tracking both have one).")
    if df["week"].isna().any():
        raise ValueError("Some rows have no week.")
    return {
        name: df[df["week"].isin(cfg[f"{name}_weeks"])].reset_index(drop=True)
        for name in ("train", "val", "test")
    }
