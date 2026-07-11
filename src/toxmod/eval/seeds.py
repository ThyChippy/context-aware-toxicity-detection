"""Multi-seed training to separate real differences from seed variance.

A single fine-tune is one noisy sample: runs of identical code and data on
different ``training.seed`` values typically differ by ~0.5-1 macro-F1 point,
so a one-seed N=0 vs N>0 gap can be luck. This retrains the configured ``N``
over several training seeds and reports mean ± std of macro-F1 and
implicit-F1. Only ``training.seed`` is varied; ``split.seed`` is held fixed so
the held-out test set stays identical across seeds. Each seed's model weights
go to a temporary directory and are removed after evaluation — only the
per-seed metrics and the aggregate summary are kept.
"""

from __future__ import annotations

import json
import shutil
import statistics
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from toxmod.config import Config
from toxmod.data.loader import IMPLICIT_LABEL
from toxmod.eval.evaluate import evaluate_run
from toxmod.model.train import train


@dataclass(frozen=True)
class SeedRun:
    """One configuration trained and evaluated at a single training seed."""

    seed: int
    macro_f1: float
    implicit_f1: float


@dataclass(frozen=True)
class SeedSummary:
    """Aggregate of several :class:`SeedRun` for one configuration (one N)."""

    n: int
    seeds: list[int]
    macro_f1_mean: float
    macro_f1_std: float
    implicit_f1_mean: float
    implicit_f1_std: float
    runs: list[SeedRun]

    def as_dict(self) -> dict:
        """Return a JSON-serialisable plain-dict view (runs included)."""
        return asdict(self)


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Sample mean and standard deviation; std is 0.0 for a single value."""
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def summarise_runs(n: int, runs: Sequence[SeedRun]) -> SeedSummary:
    """Aggregate per-seed runs into mean/std of macro-F1 and implicit-F1.

    Args:
        n: The window size the runs were trained at.
        runs: The per-seed results.

    Returns:
        A :class:`SeedSummary`.
    """
    macro_mean, macro_std = _mean_std([r.macro_f1 for r in runs])
    impl_mean, impl_std = _mean_std([r.implicit_f1 for r in runs])
    return SeedSummary(
        n=n,
        seeds=[r.seed for r in runs],
        macro_f1_mean=macro_mean,
        macro_f1_std=macro_std,
        implicit_f1_mean=impl_mean,
        implicit_f1_std=impl_std,
        runs=list(runs),
    )


def run_seed_sweep(config: Config, seeds: Sequence[int]) -> SeedSummary:
    """Retrain + evaluate the configured ``N`` once per training seed.

    Holds the data split fixed (``split.seed`` unchanged) and varies only
    ``training.seed``. Writes the aggregate to
    ``outputs/metrics/seed_variance_n{N}.json`` and each seed's metrics to
    ``outputs/metrics/seeds/seed{seed}/n{N}/``.

    Args:
        config: Run configuration (its ``window.n`` selects the configuration).
        seeds: The training seeds to sweep (at least one).

    Returns:
        The :class:`SeedSummary` across the seeds.

    Raises:
        ValueError: if ``seeds`` is empty.
    """
    if not seeds:
        raise ValueError("seeds must contain at least one training seed.")

    n = config.window.n
    runs: list[SeedRun] = []
    for seed in seeds:
        # Model weights go to a temp dir removed after eval; only metrics are kept.
        tmp_artifacts = Path(tempfile.mkdtemp(prefix=f"toxmod_seed{seed}_n{n}_"))
        seed_config = replace(
            config,
            training=replace(config.training, seed=seed),
            paths=replace(
                config.paths,
                artifacts_dir=tmp_artifacts,
                metrics_dir=config.paths.metrics_dir / "seeds" / f"seed{seed}",
            ),
        )
        try:
            train(seed_config)
            metrics = evaluate_run(seed_config)
        finally:
            shutil.rmtree(tmp_artifacts, ignore_errors=True)
        runs.append(
            SeedRun(
                seed=seed,
                macro_f1=metrics["macro_f1"],
                implicit_f1=metrics["per_class"][IMPLICIT_LABEL]["f1"],
            )
        )

    summary = summarise_runs(n, runs)
    _write_summary(summary, config)
    return summary


def _write_summary(summary: SeedSummary, config: Config) -> None:
    """Write the aggregate to ``outputs/metrics/seed_variance_n{N}.json``."""
    out_dir = config.paths.metrics_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"seed_variance_n{summary.n}.json"
    path.write_text(json.dumps(summary.as_dict(), indent=2))
