"""
train_loso.py -- LOSO-CV (Leave-One-Subject-Out) entry point

Evaluates subject-generalization: for each subject, train on everyone else and
test on the held-out subject. Uses trainer.run_loso_multi_seed.

--drop_path X : override Stochastic Depth strength. e.g. --drop_path 0 -> SD off.

NOTE: LOSO has one fold per subject, so it takes much longer than 5-fold CV.
      A single seed is usually enough; pass --seeds explicitly for multi-seed runs.

Usage:
  python train_loso.py                                       # data/, 1 seed
  python train_loso.py --drop_path 0                         # SD-off model, LOSO
  python train_loso.py --target valence
  python train_loso.py --seeds 42,123
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trainer import run_loso_multi_seed, DEFAULT_CONFIG
from model import TCN


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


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
    p.add_argument("--data_dir", type=str, default="data",
                   help="Data directory relative to this file (default: data)")
    p.add_argument("--target", choices=["valence", "arousal", "both"], default="both")
    p.add_argument("--seeds", type=str, default="42",
                   help="Comma-separated seeds (default: '42'; LOSO has ~30 folds, multi-seed is expensive)")
    p.add_argument("--drop_path", type=float, default=None,
                   help="Override SD strength (e.g. 0 = SD-off model for LOSO)")
    args = p.parse_args()

    data_dir = os.path.join(BASE_DIR, args.data_dir)

    config = dict(DEFAULT_CONFIG)
    config["seeds"] = [int(s) for s in args.seeds.split(",")]

    suffix = ""
    if args.drop_path is not None:
        config["drop_path"] = args.drop_path
        suffix = f"_sd{int(round(args.drop_path * 100)):02d}"

    out_dir = os.path.join(BASE_DIR, f"results_loso{suffix}")

    factory = make_factory(config)
    tag = f"ms_tcn_eca_loso{suffix}"

    print(f"DATA: {data_dir}")
    print(f"OUT:  {out_dir}")

    if args.target in ("valence", "both"):
        run_loso_multi_seed(factory, "valence", data_dir, out_dir, config, tag=tag)
    if args.target in ("arousal", "both"):
        run_loso_multi_seed(factory, "arousal", data_dir, out_dir, config, tag=tag)
