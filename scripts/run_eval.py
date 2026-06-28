"""Evaluate a trained configuration.

Evaluates the artifact for the configured ``N`` on its held-out test split and
writes ``metrics.json`` + ``predictions.csv`` to ``outputs/metrics/n{N}/``. Run::

    python scripts/run_eval.py            # uses config/config.yaml
    python scripts/run_eval.py --config other.yaml
"""

from __future__ import annotations

import argparse

from toxmod.config import load_config
from toxmod.eval.evaluate import evaluate_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = evaluate_run(config)
    print(
        f"N={config.window.n}  "
        f"macro_f1={metrics['macro_f1']:.4f}  accuracy={metrics['accuracy']:.4f}"
    )
    for name, m in metrics["per_class"].items():
        print(f"  {name}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")


if __name__ == "__main__":
    main()
