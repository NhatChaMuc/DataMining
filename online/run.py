"""Run from the repository root with python -m online.run --raw data/raw."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

from .audit import audit
from .evaluate import evaluate
from .extract import scan_numeric, scan_times
from .features import add_history, build_features
from .train import fit


def run(raw):
    if not __debug__:
        raise RuntimeError("Run without -O so that leakage checks remain enabled")
    for filename in ("train_date.csv.zip", "train_numeric.csv.zip"):
        if not (raw / filename).is_file():
            raise FileNotFoundError(raw / filename)
    cache = Path("data/processed")
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache, prefix="online-") as tmp:
        work = Path(tmp)
        scan_times(raw, work)
        scan_numeric(raw, work)
        build_features(work)
        add_history(work)
        fit(work)
        audit(work)
        evaluate(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(os.getenv("BOSCH_RAW", "data/raw")))
    run(parser.parse_args().raw)
