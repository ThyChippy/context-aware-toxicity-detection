"""Train one configuration from ``config/config.yaml``.

Trains the model for the context size ``N`` set in config and saves the best
artifact to ``artifacts/n{N}/``. Switch between the baseline and context-aware
runs by editing ``window.n`` (and regenerating the windows with
``prepare_data.py``). Run::

    python scripts/run_training.py            # uses config/config.yaml
    python scripts/run_training.py --config other.yaml
"""

from __future__ import annotations

import argparse

from toxmod.config import load_config
from toxmod.model.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    artifact_dir = train(config)
    print(f"Saved model artifact (N={config.window.n}) to {artifact_dir}")


if __name__ == "__main__":
    main()
