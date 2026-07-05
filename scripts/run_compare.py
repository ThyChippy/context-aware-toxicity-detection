"""Compare the baseline (N=0) and context-aware (N>0) runs.

Loads the two configurations' saved predictions, prints side-by-side metrics,
the explicit/implicit breakdown, and McNemar's test, and writes
``outputs/metrics/comparison_n{b}_vs_n{c}.json``. Requires ``run_eval.py`` to
have been run for both configurations first. Run::

    python scripts/run_compare.py                       # N=0 vs config window.n
    python scripts/run_compare.py --baseline 0 --context 5
"""

from __future__ import annotations

import argparse

from toxmod.config import load_config
from toxmod.eval.compare import compare_configurations, write_comparison


def _fmt_class(metrics: dict, label: str) -> str:
    m = metrics["per_class"][label]
    return f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--baseline", type=int, default=0, help="Context-blind baseline N (default 0)."
    )
    parser.add_argument(
        "--context",
        type=int,
        default=None,
        help="Context-aware N (default: config window.n).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    comparison = compare_configurations(config, args.baseline, args.context)
    path = write_comparison(comparison, config)

    b, c = comparison["baseline_n"], comparison["context_n"]
    base, ctx = comparison["baseline"], comparison["context"]
    print(f"\nPaired comparison over {comparison['n_test']} test targets\n")
    print(f"{'metric':<16}{'N=' + str(b):>12}{'N=' + str(c):>12}{'delta':>12}")
    print("-" * 52)
    print(
        f"{'macro_f1':<16}{base['macro_f1']:>12.4f}{ctx['macro_f1']:>12.4f}"
        f"{comparison['macro_f1_delta']:>+12.4f}"
    )
    print(
        f"{'accuracy':<16}{base['accuracy']:>12.4f}{ctx['accuracy']:>12.4f}"
        f"{ctx['accuracy'] - base['accuracy']:>+12.4f}"
    )
    for label in base["labels"]:
        bf = base["per_class"][label]["f1"]
        cf = ctx["per_class"][label]["f1"]
        print(f"{'f1[' + label + ']':<16}{bf:>12.4f}{cf:>12.4f}{cf - bf:>+12.4f}")

    print("\nExplicit (E) toxicity:")
    print(f"  N={b}: {_fmt_class(base, 'E')}")
    print(f"  N={c}: {_fmt_class(ctx, 'E')}")
    print(f"  F1 delta: {comparison['explicit_breakdown']['f1_delta']:+.4f}")

    print("\nImplicit (I) toxicity:")
    print(f"  N={b}: {_fmt_class(base, 'I')}")
    print(f"  N={c}: {_fmt_class(ctx, 'I')}")
    print(f"  F1 delta: {comparison['implicit_breakdown']['f1_delta']:+.4f}")

    for title, key in (
        ("McNemar (overall)", "mcnemar_overall"),
        ("McNemar (implicit-gold targets)", "mcnemar_implicit"),
    ):
        r = comparison[key]
        stat = "n/a" if r["statistic"] is None else f"{r['statistic']:.4f}"
        print(
            f"\n{title}: n01(base✗,ctx✓)={r['n01']} n10(base✓,ctx✗)={r['n10']} "
            f"stat={stat} p={r['p_value']:.4g} [{r['method']}]"
        )

    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
