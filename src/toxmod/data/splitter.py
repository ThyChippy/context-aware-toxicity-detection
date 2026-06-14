"""Match-grouped train/val/test split.

Splits utterances with ``GroupShuffleSplit`` keyed on ``match_id`` so no match
appears in more than one split. Splitting on whole matches (not rows) prevents
a model from memorising match-specific players/slang and being tested on the
same match, and keeps future messages of a seen match out of evaluation. The
three-way split is produced by two successive group splits and asserted to
have zero ``match_id`` overlap.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

GROUP_COL = "match_id"
Splits = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


def _group_split(
    df: pd.DataFrame, holdout_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off ``holdout_size`` fraction of *matches* (not rows) from ``df``."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=holdout_size, random_state=seed)
    keep_idx, holdout_idx = next(splitter.split(df, groups=df[GROUP_COL]))
    keep = df.iloc[keep_idx].reset_index(drop=True)
    holdout = df.iloc[holdout_idx].reset_index(drop=True)
    return keep, holdout


def split_by_match(
    df: pd.DataFrame, test_size: float, val_size: float, seed: int
) -> Splits:
    """Produce a match-grouped train/val/test split.

    ``test_size`` and ``val_size`` are fractions of the **whole** dataset (by
    match). The split is done in two stages: first hold out the test matches,
    then carve the validation matches out of the remainder.

    Args:
        df: Normalised utterances (must contain ``match_id``).
        test_size: Fraction of matches to place in the test split.
        val_size: Fraction of matches to place in the validation split.
        seed: Random seed (fixes the split so it is identical across N values).

    Returns:
        ``(train_df, val_df, test_df)``.

    Raises:
        ValueError: if the fractions are invalid or any ``match_id`` appears in
            more than one split.
    """
    if not 0 < test_size < 1 or not 0 < val_size < 1:
        raise ValueError("test_size and val_size must each be in (0, 1).")
    if test_size + val_size >= 1:
        raise ValueError("test_size + val_size must be < 1.")

    train_val, test = _group_split(df, test_size, seed)

    # The remainder is (1 - test_size) of the whole, so rescale the val fraction.
    val_fraction_of_remainder = val_size / (1.0 - test_size)
    train, val = _group_split(train_val, val_fraction_of_remainder, seed)

    _assert_no_match_overlap(train, val, test)
    return train, val, test


def _assert_no_match_overlap(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
) -> None:
    """Raise if any ``match_id`` appears in more than one split."""
    g_train, g_val, g_test = (
        set(train[GROUP_COL]),
        set(val[GROUP_COL]),
        set(test[GROUP_COL]),
    )
    leaked = (g_train & g_val) | (g_train & g_test) | (g_val & g_test)
    if leaked:
        raise ValueError(f"Leakage: {GROUP_COL} in multiple splits: {sorted(leaked)}")
