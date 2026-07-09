"""Tests for the multi-seed aggregation (``toxmod.eval.seeds``).

Only the pure aggregation is unit-tested; the full sweep retrains the model and
is exercised on the GPU, not in CI.
"""

from __future__ import annotations

import statistics

import pytest

from toxmod.eval.seeds import SeedRun, summarise_runs


def test_mean_and_std_across_seeds() -> None:
    runs = [
        SeedRun(seed=42, macro_f1=0.85, implicit_f1=0.73),
        SeedRun(seed=43, macro_f1=0.83, implicit_f1=0.71),
        SeedRun(seed=44, macro_f1=0.84, implicit_f1=0.75),
    ]
    summary = summarise_runs(n=5, runs=runs)

    assert summary.n == 5
    assert summary.seeds == [42, 43, 44]
    assert summary.macro_f1_mean == pytest.approx(statistics.fmean([0.85, 0.83, 0.84]))
    assert summary.macro_f1_std == pytest.approx(statistics.stdev([0.85, 0.83, 0.84]))
    assert summary.implicit_f1_mean == pytest.approx(
        statistics.fmean([0.73, 0.71, 0.75])
    )


def test_single_seed_has_zero_std() -> None:
    summary = summarise_runs(n=0, runs=[SeedRun(42, macro_f1=0.85, implicit_f1=0.73)])
    assert summary.macro_f1_std == 0.0
    assert summary.implicit_f1_std == 0.0
    assert summary.macro_f1_mean == 0.85


def test_summary_is_json_serialisable() -> None:
    summary = summarise_runs(n=5, runs=[SeedRun(42, 0.85, 0.73)])
    d = summary.as_dict()
    assert d["runs"][0]["seed"] == 42
    assert d["macro_f1_mean"] == 0.85
