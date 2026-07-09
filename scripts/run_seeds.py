"""Train the configured N over several seeds and report mean ± std.

Retrains the configuration in ``config/config.yaml`` over several
``training.seed`` values, prints the mean ± std of macro-F1 and implicit-F1,
and writes ``outputs/metrics/seed_variance_n{N}.json``.

Run once per configuration and compare the two distributions::

    # baseline: set window.n: 0 in config, then
    python scripts/run_seeds.py --seeds 42,43,44,45,46
    # context: set window.n: 5 in config, then
    python scripts/run_seeds.py --seeds 42,43,44,45,46
"""

from __future__ import annotations

import argparse

from toxmod.config import load_config
from toxmod.eval.seeds import run_seed_sweep


def _parse_seeds(text: str) -> list[int]:
    return [int(s) for s in text.split(",") if s.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--seeds",
        default="42,43,44,45,46",
        help="Comma-separated training seeds (default: 42,43,44,45,46).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    seeds = _parse_seeds(args.seeds)
    summary = run_seed_sweep(config, seeds)

    print(f"\nSeed-variance sweep: N={summary.n}, seeds={summary.seeds}\n")
    for run in summary.runs:
        print(
            f"  seed {run.seed}: "
            f"macro_f1={run.macro_f1:.4f} implicit_f1={run.implicit_f1:.4f}"
        )
    print("-" * 48)
    print(f"  macro_f1:    {summary.macro_f1_mean:.4f} ± {summary.macro_f1_std:.4f}")
    print(
        f"  implicit_f1: {summary.implicit_f1_mean:.4f} ± {summary.implicit_f1_std:.4f}"
    )


if __name__ == "__main__":
    main()
