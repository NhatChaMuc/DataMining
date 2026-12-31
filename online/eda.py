"""Sensor screening and feature profiles. No test labels are opened."""
import gc
import numpy as np
import pandas as pd
import polars as pl

from .extra import DIAG
from .features import inputs
from .train import WORK, target
from .extract import station


def sensor_profile(x, y, val):
    """Bins fitted on observed train readings only. Include missing as its own bin."""
    present = np.isfinite(x)
    obs = x[present]
    if len(obs) < 500 or len(np.unique(obs)) < 2:
        return None
    edges = np.unique(np.quantile(obs, [.01, .05, .2, .4, .6, .8, .95, .99]))
    def encode(a):
        return np.where(np.isfinite(a), 1 + np.searchsorted(edges, a), 0)
    group = encode(x)
    width = len(edges) + 2
    n = np.bincount(group, minlength=width)
    k = np.bincount(group[y == 1], minlength=width)
    # Score variation among observed measurements, separate from route membership.
    rate = k[1:].sum() / len(obs)
    residual = (k[1:] - n[1:] * rate) / np.sqrt((n[1:] + 100) * rate + 1)
    score = np.max(np.abs(residual))
    a = (n + .5) / (len(x) + .5 * width)
    b = (np.bincount(encode(val), minlength=width) + .5) / (len(val) + .5 * width)
    return dict(train_seen=len(obs), train_missing=float(1-present.mean()),
                validation_missing=float(1-np.isfinite(val).mean()),
                p01=edges[0], p99=edges[-1], train_rate=rate,
                train_signal=float(score), psi=float(((b-a)*np.log(b/a)).sum()))


def inspect_sensors(work=WORK, report=DIAG):
    report.mkdir(parents=True, exist_ok=True)
    events, group, cuts, clocks = inputs(work)
    ids = events["Id"].to_numpy()
    tr, va = group == 0, group == 1
    train_labels = target(work, ids, tr)
    rows = []
    for source in ["exit", "extra"]:
        paths = sorted(work.glob(f"{source}_*.parquet"))
        names = [c for c in pl.read_parquet_schema(paths[0]) if c.startswith("L")]
        # Read in column groups to bound RAM. Never rank on validation outcomes.
        for lo in range(0, len(names), 64):
            block = names[lo:lo+64]
            raw = pl.read_parquet(paths, columns=["Id", *block])
            assert np.array_equal(raw["Id"].to_numpy(), ids)
            for c in block:
                x = raw[c].to_numpy()
                result = sensor_profile(x[tr], train_labels, x[va])
                if result:
                    rows.append(dict(name=c, station=station(c), source=source, **result))
            del raw
            gc.collect()
            print(source, lo+len(block), flush=True)
    table = pd.DataFrame(rows).sort_values(["train_signal", "name"], ascending=[False, True])
    table.to_csv(report / "sensor_profiles.csv", index=False)
    by_station = table.groupby("station").agg(
        measured=("name","size"), median_missing=("train_missing","median"),
        median_psi=("psi","median"), max_psi=("psi","max"), peak_signal=("train_signal","max"))
    by_station.to_csv(report / "stations.csv")
    print("sensors", len(table), "psi>=.25", sum(table.psi >= .25), flush=True)


if __name__ == "__main__":
    inspect_sensors()
