"""Tests for the match-grouped splitter (``toxmod.data.splitter``).

The central guarantee: zero ``match_id`` overlap across train/val/test, so no
match leaks between splits.
"""

from __future__ import annotations

import pandas as pd
import pytest

from toxmod.data.splitter import split_by_match


def _synthetic(n_matches: int = 50, rows_per_match: int = 8) -> pd.DataFrame:
    """Build a synthetic normalised dataset with ``n_matches`` matches."""
    rows = []
    for m in range(n_matches):
        for s in range(rows_per_match):
            rows.append(
                {
                    "match_id": m,
                    "seq": s * 10,
                    "speaker": f"p{s % 3}",
                    "text": f"msg {m}-{s}",
                    "label": "O",
                    "label_id": 0,
                }
            )
    return pd.DataFrame(rows)


def test_no_match_id_overlap_across_splits() -> None:
    """The defining property: a match appears in at most one split."""
    df = _synthetic()
    train, val, test = split_by_match(df, test_size=0.2, val_size=0.2, seed=42)

    g_train, g_val, g_test = (
        set(train["match_id"]),
        set(val["match_id"]),
        set(test["match_id"]),
    )
    assert g_train.isdisjoint(g_val)
    assert g_train.isdisjoint(g_test)
    assert g_val.isdisjoint(g_test)


def test_splits_cover_all_rows_and_matches() -> None:
    """No row or match is dropped or duplicated by the split."""
    df = _synthetic()
    train, val, test = split_by_match(df, test_size=0.2, val_size=0.2, seed=42)

    assert len(train) + len(val) + len(test) == len(df)
    all_matches = set(train["match_id"]) | set(val["match_id"]) | set(test["match_id"])
    assert all_matches == set(df["match_id"])


def test_rows_of_a_match_stay_together() -> None:
    """Every utterance of a match lands in the same split (grouping intact)."""
    df = _synthetic()
    train, val, test = split_by_match(df, test_size=0.2, val_size=0.2, seed=42)

    for split in (train, val, test):
        counts = split.groupby("match_id").size()
        # Each present match keeps all 8 of its rows.
        assert (counts == 8).all()


def test_split_is_deterministic_for_fixed_seed() -> None:
    """Same seed => identical split (required for the paired N=0 vs N>0 study)."""
    df = _synthetic()
    a = split_by_match(df, test_size=0.2, val_size=0.2, seed=42)
    b = split_by_match(df, test_size=0.2, val_size=0.2, seed=42)
    for da, db in zip(a, b, strict=True):
        assert set(da["match_id"]) == set(db["match_id"])


def test_approximate_split_proportions() -> None:
    """Group fractions should land near the requested sizes."""
    df = _synthetic(n_matches=100)
    train, val, test = split_by_match(df, test_size=0.15, val_size=0.15, seed=42)
    n = df["match_id"].nunique()
    assert abs(test["match_id"].nunique() / n - 0.15) < 0.05
    assert abs(val["match_id"].nunique() / n - 0.15) < 0.05


def test_invalid_fractions_raise() -> None:
    """Fractions that don't leave room for a train split are rejected."""
    df = _synthetic()
    with pytest.raises(ValueError):
        split_by_match(df, test_size=0.6, val_size=0.6, seed=42)
