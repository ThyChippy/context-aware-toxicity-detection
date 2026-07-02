"""McNemar's test for paired classifier comparison.

The N=0 and N>0 configurations are scored over the identical held-out targets,
so their per-item correctness is paired and McNemar's test applies. Only the
discordant pairs inform the test: ``n01`` (baseline wrong, context right) and
``n10`` (baseline right, context wrong); concordant pairs say nothing about a
difference. With fewer than :data:`EXACT_THRESHOLD` discordant pairs the
chi-square approximation is unreliable, so an exact two-sided binomial test is
used; otherwise chi-square with Edwards' continuity correction. Mirrors
``statsmodels.stats.contingency_tables.mcnemar`` but needs only ``scipy``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binomtest, chi2

# Below this many discordant pairs, fall back to the exact binomial test.
EXACT_THRESHOLD = 25


@dataclass(frozen=True)
class McNemarResult:
    """Outcome of McNemar's test on two classifiers' per-item correctness.

    Attributes:
        n01: Count where the baseline is wrong and the context model is right.
        n10: Count where the baseline is right and the context model is wrong.
        statistic: The chi-square statistic (``None`` for the exact-binomial path).
        p_value: Two-sided p-value for "the two error rates are equal".
        method: ``"exact-binomial"`` or ``"chi2-continuity"``.
        n_discordant: ``n01 + n10`` (the pairs the test is computed over).
    """

    n01: int
    n10: int
    statistic: float | None
    p_value: float
    method: str
    n_discordant: int

    def as_dict(self) -> dict:
        """Return a JSON-serialisable plain-dict view."""
        return asdict(self)


def mcnemar_test(
    baseline_correct: Sequence[bool], context_correct: Sequence[bool]
) -> McNemarResult:
    """Run McNemar's test on two paired correctness vectors.

    Args:
        baseline_correct: Per-item correctness of the baseline (N=0) model.
        context_correct: Per-item correctness of the context (N>0) model, aligned
            element-for-element with ``baseline_correct`` (same items, same order).

    Returns:
        A :class:`McNemarResult` with the discordant counts, statistic, p-value,
        and which variant was used.

    Raises:
        ValueError: if the two vectors differ in length (they must be paired).
    """
    base = np.asarray(baseline_correct, dtype=bool)
    ctx = np.asarray(context_correct, dtype=bool)
    if base.shape != ctx.shape:
        raise ValueError(
            f"Paired vectors must have equal length; got {base.shape} vs {ctx.shape}."
        )

    n01 = int(np.sum(~base & ctx))  # baseline wrong, context right
    n10 = int(np.sum(base & ~ctx))  # baseline right, context wrong
    n_discordant = n01 + n10

    if n_discordant == 0:
        # The models agree on every item; nothing to test.
        return McNemarResult(
            n01=n01,
            n10=n10,
            statistic=0.0,
            p_value=1.0,
            method="no-discordant-pairs",
            n_discordant=0,
        )

    if n_discordant < EXACT_THRESHOLD:
        p_value = float(binomtest(n01, n_discordant, 0.5).pvalue)
        return McNemarResult(
            n01=n01,
            n10=n10,
            statistic=None,
            p_value=p_value,
            method="exact-binomial",
            n_discordant=n_discordant,
        )

    # Chi-square with Edwards' continuity correction, df = 1.
    statistic = (abs(n01 - n10) - 1) ** 2 / n_discordant
    p_value = float(chi2.sf(statistic, df=1))
    return McNemarResult(
        n01=n01,
        n10=n10,
        statistic=float(statistic),
        p_value=p_value,
        method="chi2-continuity",
        n_discordant=n_discordant,
    )
