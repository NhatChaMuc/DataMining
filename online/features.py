"""Causal, per-product snapshots. All internal times are integer Bosch ticks."""
import numpy as np
import polars as pl

STAGES = ("line", "exit")
# S24/S25 have several timestamps per product. There is no verified mapping
# from a measurement to an individual event at these two stations.
LINE_STATIONS = (*range(31), 39, 40, 41)
NO_SENSOR_MAP = (24, 25)


def event_times(events):
    first = events.select([f"first{s}" for s in range(52)]).to_numpy()
    last = events.select([f"last{s}" for s in range(52)]).to_numpy()
    return (np.fmin.reduce(first, axis=1), np.fmax.reduce(last, axis=1),
            np.fmin(first[:, 30], first[:, 41]))


def partition(start, finish):
    # Only the marginal distribution of start times is used to set cutoffs.
    a, b = np.nanquantile(start, [.60, .80]).astype(int)
    group = np.full(len(start), -1, dtype=np.int8)
    group[finish < a] = 0
    group[(start >= a) & (finish < b)] = 1
    group[start >= b] = 2
    for left, right in [(0, 1), (1, 2)]:
        assert np.max(finish[group == left]) < np.min(start[group == right])
    assert not np.any((group >= 0) & (~np.isfinite(start) | ~np.isfinite(finish)))
    return group, [int(a), int(b)]


def snapshot(events, sensors, stage):
    """Convert one or more products to features. Never consult another row.

    line: after collecting the tick containing the first S30 or S41 reading.
    exit: after the item's own end-of-cycle signal, before knowing Response.
    An input with no trigger must not receive a prediction.
    """
    if stage not in STAGES:
        raise ValueError(stage)
    if not np.array_equal(events["Id"].to_numpy(), sensors["Id"].to_numpy()):
        raise ValueError("IDs do not match")
    stations = LINE_STATIONS if stage == "line" else tuple(range(52))
    first = {s: events[f"first{s}"].to_numpy() for s in stations}
    if stage == "line":
        now = np.fmin(first[30], first[41])
    else:
        now = np.fmax.reduce([events[f"last{s}"].to_numpy() for s in stations])
    age = {s: np.where(t <= now, now - t, np.nan) for s, t in first.items()}
    x = {f"age_{s}": v for s, v in age.items()}
    x["elapsed"] = np.fmax.reduce(list(age.values()))
    x["stations_seen"] = np.isfinite(list(age.values())).sum(axis=0)
    for s, t in [(0, 8), (12, 20), (24, 29), (25, 29), (29, 30), (39, 41),
                 (30, 32), (30, 33), (33, 34), (34, 35), (34, 36), (34, 37), (41, 51)]:
        if s in age and t in age:
            x[f"gap_{s}_{t}"] = age[s] - age[t]
    for s in stations:
        if s in NO_SENSOR_MAP:
            continue
        columns = [c for c in sensors.columns if c.startswith("L") and f"_S{s}_F" in c]
        if not columns:
            continue
        visible = np.isfinite(age[s])
        values = sensors.select(columns).to_numpy()
        values = np.where(visible[:, None], values, np.nan)
        x[f"readings_{s}"] = np.isfinite(values).sum(axis=1)
        for j, col in enumerate(columns):
            x[col] = values[:, j]
    return pl.DataFrame({c: np.asarray(v, dtype=np.float32) for c, v in x.items()})


def inputs(work):
    events = pl.read_parquet(work / "events.parquet")
    start, finish, line = event_times(events)
    group, cuts = partition(start, finish)
    clocks = {"line": line, "exit": finish}
    for s in range(52):
        if s not in NO_SENSOR_MAP:
            if (events[f"first{s}"] < events[f"last{s}"]).any():
                raise ValueError(f"Ambiguous sensor time at S{s}")
    # Fail closed on data where the proposed advance warning is not earlier.
    assert np.all(line[np.isfinite(line)] < finish[np.isfinite(line)])
    return events, group, cuts, clocks


def build_features(work, stages=STAGES):
    events, _, _, _ = inputs(work)
    offset = 0
    for i, path in enumerate(sorted(work.glob("sensors_*.parquet"))):
        sensors = pl.read_parquet(path)
        chunk = events.slice(offset, len(sensors))
        offset += len(sensors)
        for stage in stages:
            frame = snapshot(chunk, sensors, stage)
            frame.insert_column(0, sensors["Id"])
            frame.write_parquet(work / f"{stage}_{i:04d}.parquet")
        if i % 30 == 0:
            print("features", i, flush=True)
    assert offset == len(events)


def throughput(events, query):
    """Anonymous counters of products that already exited strictly before query.

    At a live checkpoint these are counters over the completed-products log.
    Windows are half-open [query - w, query). Same-tick exits are excluded.
    """
    start, finish, _ = event_times(events)
    ok = np.isfinite(finish)
    f = finish[ok].astype("int64")
    q = np.where(np.isfinite(query), query, 0).astype("int64")
    if not len(f):
        length = 1
    else:
        length = int(f.max()) + 1
    if (f < 0).any() or (q < 0).any():
        raise ValueError("Nonnegative event times required")
    vals = {"exits": np.ones(len(f)), "elapsed": finish[ok] - start[ok]}
    for s in (24, 29, 32, 33, 37, 38, 41):
        vals[f"s{s}"] = np.isfinite(events[f"first{s}"].to_numpy()[ok])
    blocks = {}
    for key, value in vals.items():
        prefix = np.r_[0., np.cumsum(np.bincount(f, weights=value, minlength=length))]
        for w in (5, 60, 240, 1440):
            count = prefix[np.minimum(q, length)] - prefix[np.clip(q - w, 0, length)]
            if key != "exits":
                count = count / np.maximum(1, blocks[f"past_exits_{w}"])
            blocks[f"past_{key}_{w}"] = count.astype("float32")
    return pl.DataFrame(blocks)


def add_history(work, stages=STAGES):
    events, _, _, clocks = inputs(work)
    for stage in stages:
        hist = throughput(events, clocks[stage])
        offset = 0
        for path in sorted(work.glob(f"{stage}_*.parquet")):
            frame = pl.read_parquet(path)
            assert np.array_equal(frame["Id"], events["Id"].slice(offset, len(frame)))
            frame.with_columns(hist.slice(offset, len(frame))).write_parquet(path)
            offset += len(frame)
        assert offset == len(events)
