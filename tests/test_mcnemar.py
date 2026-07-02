"""Tests for McNemar's test (``toxmod.eval.mcnemar``)."""

from __future__ import annotations

import pytest

from toxmod.eval.mcnemar import EXACT_THRESHOLD, mcnemar_test


def test_discordant_counts_are_correct() -> None:
    # item:           0      1      2      3
    base = [True, False, True, False]
    ctx = [True, True, False, False]
    result = mcnemar_test(base, ctx)
    # n01 = baseline wrong & context right -> item 1 only.
    assert result.n01 == 1
    # n10 = baseline right & context wrong -> item 2 only.
    assert result.n10 == 1
    assert result.n_discordant == 2


def test_no_discordant_pairs_is_not_significant() -> None:
    base = [True, False, True]
    result = mcnemar_test(base, base)  # identical -> all concordant
    assert result.n_discordant == 0
    assert result.p_value == 1.0
    assert result.method == "no-discordant-pairs"


def test_small_discordant_count_uses_exact_binomial() -> None:
    # 3 discordant pairs (< EXACT_THRESHOLD): all favour context.
    base = [False, False, False]
    ctx = [True, True, True]
    result = mcnemar_test(base, ctx)
    assert result.n_discordant == 3 < EXACT_THRESHOLD
    assert result.method == "exact-binomial"
    assert result.statistic is None
    # Two-sided exact p for 3/3 = 2 * 0.5**3 = 0.25.
    assert result.p_value == pytest.approx(0.25)


def test_large_lopsided_discordance_uses_chi2_and_is_significant() -> None:
    # 40 discordant pairs, all favouring context -> strongly significant.
    base = [False] * 40 + [True] * 10
    ctx = [True] * 40 + [True] * 10
    result = mcnemar_test(base, ctx)
    assert result.method == "chi2-continuity"
    assert result.n01 == 40 and result.n10 == 0
    # chi2 = (|40-0|-1)^2 / 40 = 39^2/40 = 38.025
    assert result.statistic == pytest.approx(38.025)
    assert result.p_value < 0.001


def test_symmetric_discordance_is_not_significant() -> None:
    base = [False] * 20 + [True] * 20
    ctx = [True] * 20 + [False] * 20  # n01 == n10 == 20
    result = mcnemar_test(base, ctx)
    assert result.n01 == result.n10 == 20
    # Perfectly balanced discordance -> no evidence of a difference.
    assert result.p_value > 0.5


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        mcnemar_test([True, False], [True])
