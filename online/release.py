"""Rebuild the selected single-decision model and optional validation studies."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
from sklearn.metrics import roc_auc_score

from .calibration import trailing_rank
from .compare_streams import experiment
from .decision import evaluate_once, make_policy, select_threshold
from .eda import inspect_sensors
from .engineer import richer_matrix
from .extra import DIAG, extra_sensors
from .extract import scan_numeric, scan_times
from .features import add_history, build_features, inputs
from .frontier import frontier
from .stream import create_stream
from .train import target


def compare_ranks(work, source, destination):
    events, group, _, clocks = inputs(work)
    valid = group == 1
    t = clocks["exit"][valid]
    y = target(work, events["Id"].to_numpy(), valid)
    scores = pd.read_parquet(work / source)
    stats = []
    for model in scores:
        for blocks in (0, 10, 30):
            z = scores[model].values
            if blocks:
                z = trailing_rank(z, t, blocks)
            cut, rows = select_threshold(y, z, t)
            stats.append(dict(model=model, blocks=blocks, th=cut, auc=roc_auc_score(y,z),
                              p=rows[0]["precision_equal_prior"], r=rows[0]["recall"],
                              worst=min(r["precision_equal_prior"] for r in rows),
                              stable_target=rows[0]["joint_feasible"], **frontier(y,z)))
    pd.DataFrame(stats).to_csv(DIAG / destination, index=False)


def run(raw, refit=False, study_all=False):
    if not __debug__:
        raise RuntimeError("Keep the time and data checks enabled")
    files = ["train_numeric", "train_date", "test_date"]
    if study_all:
        files.append("train_categorical")
    for name in files:
        if not (raw / f"{name}.csv.zip").is_file():
            raise FileNotFoundError(raw / f"{name}.csv.zip")
    cache = Path("data/processed")
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache, prefix="release-") as tmp:
        work = Path(tmp)
        scan_times(raw, work)
        scan_times(raw, work, external=True)
        scan_numeric(raw, work)
        build_features(work, stages=("exit",))
        add_history(work, stages=("exit",))
        extra_sensors(raw, work)
        if refit or study_all:
            inspect_sensors(work)
            richer_matrix(work)
        if study_all:
            from .codes import read_codes
            from .study import study
            from .variants import fit_additional
            read_codes(raw, work)
            study(work)
            fit_additional(work)
            compare_ranks(work, "validation_all.parquet", "rank_calibration.csv")
        create_stream(work)
        if refit or study_all:
            experiment(work)
            compare_ranks(work, "external_validation.parquet", "external_calibration.csv")
            make_policy(work)
        richer_matrix(work, include_test=True)
        evaluate_once(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(os.environ.get("BOSCH_RAW", "data/raw")))
    parser.add_argument("--refit", action="store_true", help="Refit the selected feature recipe")
    parser.add_argument("--study-all", action="store_true", help="Also retrain the development ablations")
    args = parser.parse_args()
    run(args.raw, args.refit, args.study_all)
