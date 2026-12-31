"""Build richer input blocks at the single end-of-cycle checkpoint."""
import gc

import numpy as np
import pandas as pd
import polars as pl

from .decision import exit_spec
from .extra import DIAG
from .features import inputs, event_times
from .train import WORK


def prior_z(x, finish, window):
    """Normalize against nonmissing readings in [finish - window, finish)."""
    valid = np.isfinite(x)
    ticks = finish[valid]
    def sums(weights=None):
        bins = np.bincount(ticks, weights=weights, minlength=int(finish.max()) + 1)
        prefix = np.r_[0., np.cumsum(bins)]
        return prefix[finish] - prefix[np.maximum(0, finish-window)]
    n = sums()
    values = x[valid].astype("float64")
    m = sums(values) / np.maximum(n, 1)
    var = sums(values*values) / np.maximum(n, 1) - m*m
    ok = valid & (n >= 30) & (var > 1e-10)
    return np.where(ok, np.clip((x-m)/np.sqrt(np.maximum(var, 1e-10)), -12, 12), np.nan).astype("float32")


def earlier_count(group, finish):
    """Number of completed products in the same group, excluding time ties."""
    present = np.isfinite(group)
    stride = int(finish.max())+1
    base = np.where(present, group, 0).astype(np.int64) * stride
    keys = np.sort((base+finish)[present])
    n = np.searchsorted(keys, base+finish) - np.searchsorted(keys, base)
    return np.where(present, n, np.nan).astype("float32")


def richer_matrix(work=WORK, report=DIAG, include_test=False):
    events, groups, _, _ = inputs(work)
    # During development, only fit and validation rows are requested.
    keep = groups >= 0 if include_test else (groups == 0) | (groups == 1)
    ids = events["Id"].to_numpy()
    panel = events.filter(keep)
    start, end, _ = event_times(panel)
    finish = end.astype("int64")
    table = pd.read_csv(report/"sensor_profiles.csv")
    # All ranks and limits were estimated from train only.
    raw = exit_spec()["columns"]
    sensors = table[table.source == "exit"].name.head(45).tolist()
    additional = []
    for s in (24, 25):
        additional.extend(table[table.station == s].name.head(18).tolist())
    parts = []
    for source, cols in [("exit", list(dict.fromkeys(raw+sensors))), ("extra", additional)]:
        files = sorted(work.glob(f"{source}_*.parquet"))
        data = pl.read_parquet(files, columns=["Id", *cols])
        assert np.array_equal(data["Id"].to_numpy(), ids)
        parts.append(data.filter(keep).drop("Id"))
        del data
    frame = pl.concat(parts, how="horizontal")
    del parts
    gc.collect()
    data = {}
    for s in (0, 12, 24, 25, 26, 29, 30, 32, 33, 34, 35, 36, 37, 38, 41, 51):
        at = panel[f"first{s}"].to_numpy()
        last = panel[f"last{s}"].to_numpy()
        data[f"elapsed_to_{s}"] = at-start
        data[f"prior_same_{s}"] = earlier_count(at, finish)
        if s in (24,25):
            data[f"span_{s}"] = last-at
            data[f"count_{s}"] = panel[f"count{s}"].to_numpy()
    data["prior_same_start"] = earlier_count(start, finish)
    for s, t in [(29,32), (29,37), (30,37), (32,33), (32,37), (33,37),
                 (35,37), (36,37), (37,38), (39,51)]:
        data[f"transit_{s}_{t}"] = panel[f"first{t}"].to_numpy()-panel[f"last{s}"].to_numpy()
    for w in [60,240,1440]:
        for s in [32,33,38,24]:
            if f"past_s{s}_5" in frame and f"past_s{s}_{w}" in frame:
                data[f"shift_{s}_{w}"] = (frame[f"past_s{s}_5"].to_numpy() -
                                           frame[f"past_s{s}_{w}"].to_numpy())
    data["speed"] = frame["past_exits_60"].to_numpy() / (1 + frame["past_exits_1440"].to_numpy())
    fields = table.set_index("name")
    for name in ["elapsed", "age_30", "gap_30_33", "gap_34_37", *sensors[:18]]:
        data["recent_"+name] = prior_z(frame[name].to_numpy(), finish, 1440)
    for label, names in [("core", sensors), ("early", additional)]:
        observed = np.zeros(len(frame), dtype="float32")
        outside = observed.copy()
        distance = observed.copy()
        for name in names:
            a, b = fields.loc[name, ["p01", "p99"]]
            v = frame[name].to_numpy()
            observed += np.isfinite(v)
            outside += (v<a) | (v>b)
            if b > a:
                distance += np.nan_to_num(np.abs((v-a)/(b-a)-.5), nan=0).clip(0, 8)
        data[label+"_present"] = observed
        data[label+"_tails"] = outside
        data[label+"_distance"] = distance/np.maximum(observed, 1)
    engineered = pl.DataFrame({c: x.astype("float32") for c, x in data.items() if
                                np.isfinite(x[groups[keep] == 0]).any()})
    print("additional causal inputs", len(engineered.columns), flush=True)
    frame = pl.concat([frame, engineered], how="horizontal")
    frame.insert_column(0, panel["Id"])
    frame.write_parquet(work / ("expanded_all.parquet" if include_test else "expanded.parquet"))
    print("feature shape", frame.shape, flush=True)


if __name__ == "__main__":
    richer_matrix()
