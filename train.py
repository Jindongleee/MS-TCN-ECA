"""
train.py -- MS-TCN-ECA training entry point (5-fold CV, multi-seed)

Reproduces the results reported in the README (CASE dataset, 5-fold CV, 3-seed mean).
Uses trainer.run_multi_seed. DATA_DIR points at the output of preprocess_case.py.

Usage:
  python train.py                              # default (seeds=[42,123,2024], target=both)
  python train.py --target valence
  python train.py --seeds 42,123,2024
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trainer import run_multi_seed, DEFAULT_CONFIG
from model import TCN


BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULT_DIR  = os.path.join(BASE_DIR, "results")


def make_factory(config):
    def factory():
        return TCN(
            num_classes=config["num_classes"],
            drop_path_rate=config["drop_path"],
        )
    return factory


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["valence", "arousal", "both"], default="both")
    p.add_argument("--seeds", type=str, default=None,
                   help="Comma-separated seeds (e.g. '42,123,2024'). Defaults to DEFAULT_CONFIG.")
    args = p.parse_args()

    config = dict(DEFAULT_CONFIG)
    if args.seeds:
        config["seeds"] = [int(s) for s in args.seeds.split(",")]

    factory = make_factory(config)

    if args.target in ("valence", "both"):
        run_multi_seed(factory, "valence", DATA_DIR, RESULT_DIR, config,
                       tag="ms_tcn_eca")
    if args.target in ("arousal", "both"):
        run_multi_seed(factory, "arousal", DATA_DIR, RESULT_DIR, config,
                       tag="ms_tcn_eca")
