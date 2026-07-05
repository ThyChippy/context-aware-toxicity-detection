"""Paired comparison of the baseline (N=0) and context-aware (N>0) runs.

Loads both configurations' saved predictions and produces side-by-side
detection metrics, the explicit/implicit breakdown, McNemar's test (overall
and restricted to implicit-gold targets), and a qualitative sample of items
the context model fixed or broke relative to the baseline.

Pairing is positional, not key-based: ``(match_id, seq)`` is not unique in
CONDA (utterances in a match can share a ``chatTime``), so the two prediction
files are aligned row-for-row — valid because the split is seeded and
windowing is deterministic — and the alignment is validated by asserting the
``(match_id, seq, label_id)`` triple matches at every row.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from toxmod.config import Config
from toxmod.data.loader import EXPLICIT_LABEL, ID2LABEL, IMPLICIT_LABEL, LABEL2ID
from toxmod.eval.mcnemar import mcnemar_test
from toxmod.eval.metrics import classification_metrics

# Columns asserted equal when pairing rows; not a unique key (see module docstring).
_KEY_COLUMNS = ["match_id", "seq", "label_id"]
# Fixed/broken examples per category in the qualitative dump.
_ERROR_SAMPLE_SIZE = 25


def load_predictions(config: Config, n: int) -> pd.DataFrame:
    """Load the per-utterance predictions written by ``run_eval.py`` for ``N=n``.

    Args:
        config: Run configuration (locates ``outputs/metrics/n{N}/``).
        n: The configuration's window size.

    Returns:
        A dataframe with ``match_id``, ``seq``, ``label``, ``label_id``, ``pred_id``.

    Raises:
        FileNotFoundError: if that configuration has not been evaluated yet.
    """
    path = config.paths.metrics_for_n(n) / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Predictions not found: {path}. Run run_eval.py for N={n} first."
        )
    return pd.read_csv(path)


def align_predictions(
    baseline: pd.DataFrame, context: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate that two prediction frames are paired row-for-row.

    Both configurations are evaluated on the identical test split, so their
    prediction files must describe the same targets in the same order.

    Args:
        baseline: Predictions for the N=0 configuration.
        context: Predictions for the N>0 configuration.

    Returns:
        The two frames, reindexed to a common ``RangeIndex`` for positional use.

    Raises:
        ValueError: if the frames differ in length or any row's target triple
            disagrees (the pairing would be wrong).
    """
    if len(baseline) != len(context):
        raise ValueError(
            f"Prediction files have different lengths ({len(baseline)} vs "
            f"{len(context)}); they must score the identical test split."
        )
    base = baseline.reset_index(drop=True)
    ctx = context.reset_index(drop=True)
    mismatched = (base[_KEY_COLUMNS] != ctx[_KEY_COLUMNS]).any(axis=1)
    if bool(mismatched.any()):
        first = int(mismatched.idxmax())
        raise ValueError(
            "Prediction files are not aligned row-for-row (target "
            f"{_KEY_COLUMNS} differs at row {first}): "
            f"{base.loc[first, _KEY_COLUMNS].to_dict()} vs "
            f"{ctx.loc[first, _KEY_COLUMNS].to_dict()}."
        )
    return base, ctx


def _config_metrics(preds: pd.DataFrame) -> dict:
    """Per-class + macro metrics for one configuration's paired predictions."""
    return classification_metrics(
        preds["label_id"].astype(int).tolist(),
        preds["pred_id"].astype(int).tolist(),
    )


def _focus(baseline_metrics: dict, context_metrics: dict, label: str) -> dict:
    """One class's P/R/F1 under both configurations, plus the F1 delta."""
    base = baseline_metrics["per_class"][label]
    ctx = context_metrics["per_class"][label]
    return {"baseline": base, "context": ctx, "f1_delta": ctx["f1"] - base["f1"]}


def _qualitative_errors(
    base: pd.DataFrame,
    ctx: pd.DataFrame,
    base_correct: np.ndarray,
    ctx_correct: np.ndarray,
    context_n: int,
    config: Config,
) -> dict:
    """Sample targets the context model fixed and broke vs the baseline.

    Attaches the formatted context window (from the N>0 processed test split)
    so the disagreements can be read in context.

    Args:
        base: Baseline predictions (carries the target ids and baseline pred).
        ctx: Context predictions, aligned row-for-row with ``base``.
        base_correct: Per-row correctness of the baseline (paired with ``base``).
        ctx_correct: Per-row correctness of the context model.
        context_n: The context configuration's window size (locates its windows).
        config: Run configuration (locates the processed test split).
    """
    windows = _load_context_windows(config, context_n, n_rows=len(base))

    def _sample(mask: np.ndarray) -> list[dict]:
        rows = base.loc[mask].head(_ERROR_SAMPLE_SIZE)
        out: list[dict] = []
        for idx, row in rows.iterrows():
            out.append(
                {
                    "match_id": int(row["match_id"]),
                    "seq": int(row["seq"]),
                    "gold": ID2LABEL[int(row["label_id"])],
                    "baseline_pred": ID2LABEL[int(row["pred_id"])],
                    "context_pred": ID2LABEL[int(ctx.loc[idx, "pred_id"])],
                    "window": None if windows is None else windows[idx],
                }
            )
        return out

    return {
        "fixed_by_context": _sample(~base_correct & ctx_correct),
        "broken_by_context": _sample(base_correct & ~ctx_correct),
    }


def _load_context_windows(config: Config, n: int, n_rows: int) -> list[str] | None:
    """Load the formatted window text for the N>0 test split, if present.

    Returns ``None`` when the processed split is absent or its length does not
    match the predictions; the qualitative dump is best-effort.
    """
    test_path = config.paths.processed_for_n(n) / "test.csv"
    if not test_path.exists():
        return None
    text = pd.read_csv(test_path)["text"].astype(str).tolist()
    return text if len(text) == n_rows else None


def compare_configurations(
    config: Config, baseline_n: int = 0, context_n: int | None = None
) -> dict:
    """Compare the baseline (N=0) and context-aware (N>0) configurations.

    Args:
        config: Run configuration (locates the per-N metrics directories and the
            processed test split used for the error-dump windows).
        baseline_n: The context-blind baseline's window size (default 0).
        context_n: The context-aware configuration's window size; defaults to the
            ``window.n`` in ``config``.

    Returns:
        A JSON-serialisable comparison dict (also what ``run_compare.py`` writes).

    Raises:
        ValueError: if ``baseline_n == context_n`` or the two prediction files
            are not aligned row-for-row.
        FileNotFoundError: if either configuration has not been evaluated.
    """
    context_n = config.window.n if context_n is None else context_n
    if baseline_n == context_n:
        raise ValueError(
            f"baseline_n and context_n must differ (both {baseline_n}); "
            "the comparison needs two different window sizes."
        )

    base, ctx = align_predictions(
        load_predictions(config, baseline_n),
        load_predictions(config, context_n),
    )

    base_metrics = _config_metrics(base)
    ctx_metrics = _config_metrics(ctx)

    # Per-item correctness, shared by the McNemar tests and the qualitative dump.
    gold = base["label_id"].astype(int).to_numpy()
    base_correct = base["pred_id"].astype(int).to_numpy() == gold
    ctx_correct = ctx["pred_id"].astype(int).to_numpy() == gold

    overall = mcnemar_test(base_correct, ctx_correct)
    implicit_mask = gold == LABEL2ID[IMPLICIT_LABEL]
    implicit = mcnemar_test(base_correct[implicit_mask], ctx_correct[implicit_mask])

    return {
        "baseline_n": baseline_n,
        "context_n": context_n,
        "n_test": int(len(base)),
        "baseline": base_metrics,
        "context": ctx_metrics,
        "macro_f1_delta": ctx_metrics["macro_f1"] - base_metrics["macro_f1"],
        "explicit_breakdown": _focus(base_metrics, ctx_metrics, EXPLICIT_LABEL),
        "implicit_breakdown": _focus(base_metrics, ctx_metrics, IMPLICIT_LABEL),
        "mcnemar_overall": overall.as_dict(),
        "mcnemar_implicit": implicit.as_dict(),
        "qualitative_errors": _qualitative_errors(
            base, ctx, base_correct, ctx_correct, context_n, config
        ),
    }


def write_comparison(comparison: dict, config: Config) -> Path:
    """Write the comparison dict to ``outputs/metrics/comparison_n{b}_vs_n{c}.json``.

    Returns:
        The path written.
    """
    out_dir = config.paths.metrics_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = (
        out_dir
        / f"comparison_n{comparison['baseline_n']}_vs_n{comparison['context_n']}.json"
    )
    path.write_text(json.dumps(comparison, indent=2))
    return path
