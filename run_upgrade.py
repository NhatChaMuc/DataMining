"""Run from the repository root: python run_upgrade.py --help."""
import argparse
from pathlib import Path

from src.upgrade_data import prepare
from src.upgrade_train import run


def main():
    parser = argparse.ArgumentParser(description="Bosch defect detection upgrade")
    parser.add_argument("stage", choices=["prepare", "train", "all"], nargs="?", default="all")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--prepared", type=Path, default=Path("data/processed/upgrade_v1"))
    parser.add_argument("--output", type=Path, default=Path("results/upgrade_v1"))
    parser.add_argument("--chunksize", type=int, default=10000)
    parser.add_argument("--normal-fraction", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-date", action="store_true")
    parser.add_argument("--no-categorical", action="store_true")
    parser.add_argument("--batch-context", action="store_true",
                        help="Offline-only: use unlabeled full-batch ID/time gaps")
    parser.add_argument("--include-id", action="store_true", help="Allow raw ID as a predictive feature")
    parser.add_argument("--models", nargs="+", choices=["lgbm","xgb","cat","hist"], default=["lgbm"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--estimators", type=int, default=1500)
    parser.add_argument("--target-precision", type=float, default=.55)
    parser.add_argument("--target-recall", type=float, default=.45)
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        print(prepare(args.raw, args.prepared, args.chunksize, args.seed,
                      args.normal_fraction, not args.no_date, not args.no_categorical,
                      args.batch_context, args.include_id))
    if args.stage in ("train", "all"):
        run(args.prepared, args.output, args.models, args.seed, args.threads,
            args.estimators, args.target_precision, args.target_recall)


if __name__ == "__main__":
    main()
