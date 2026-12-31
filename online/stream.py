"""Event-time features for a single decision at the end of a production cycle.

A start signal must carry an immutable product ID and arrive at its recorded
timestamp. If the plant backfills starts, only the completed-log control applies.
"""
import numpy as np
import polars as pl

from .features import event_times, inputs
from .train import WORK


def log_for(events):
    start, end, _ = event_times(events)
    return pl.DataFrame({"Id": events["Id"], "start": start, "end": end})


def prior_events(log, query, mode):
    """Vectorized replay. An unseen ID and an ID with a future event look identical."""
    if mode not in ("counts", "completed", "starts"):
        raise ValueError(mode)
    now = query["end"].to_numpy()
    start = query["start"].to_numpy()
    if not np.isfinite(now).all():
        raise ValueError("An explicit end-of-cycle timestamp is required")
    # Before the first event, no ID exists in the stream. No look-ahead
    # to the other product's end, duration, station list or outcome.
    key = "end" if mode == "completed" else "start"
    known = log.select("Id", "start", *(["end"] if mode == "completed" else []))
    known = known.filter(pl.col(key).is_finite()).sort("Id")
    ids = known["Id"].to_numpy()
    ts = known[key].to_numpy()
    starts = known["start"].to_numpy()
    observed = np.sort(ts)
    point = np.searchsorted(observed, now, side="left")
    result = {}
    for w in (5, 60, 240, 1440):
        result[f"log_prior_{w}"] = point - np.searchsorted(observed, now - w, side="left")
    if mode != "counts":
        for shift, name in [(1, "plus"), (-1, "minus")]:
            partner = query["Id"].to_numpy() + shift
            pos = np.searchsorted(ids, partner)
            address = np.minimum(pos, max(len(ids)-1, 0))
            hit = np.zeros(len(query), dtype=bool)
            if len(ids):
                visible = (ids[address] == partner) & (ts[address] < now)
                hit[visible] = starts[address[visible]] == start[visible]
            result[f"observed_co_start_{name}"] = hit
    return pl.DataFrame({k: v.astype("float32") for k, v in result.items()})


def create_stream(work=WORK):
    events, group, _, _ = inputs(work)
    own = log_for(events)
    extra = log_for(pl.read_parquet(work / "external.parquet"))
    assert own["Id"].n_unique() == len(own) and extra["Id"].n_unique() == len(extra)
    assert not own["Id"].is_in(extra["Id"].implode()).any()
    pool = pl.concat([own, extra])
    query = own.filter(group >= 0)
    for name, source, mode in [("no_external", own, "starts"),
                              ("traffic", pool, "counts"),
                              ("completed", pool, "completed"),
                              ("live_start", pool, "starts")]:
        data = prior_events(source, query, mode)
        data.insert_column(0, query["Id"])
        data.write_parquet(work / f"log_{name}.parquet")
        print(name, data.shape, flush=True)


def replay(work=WORK):
    """Check every start lookup with an independent chronological sweep."""
    events, group, _, _ = inputs(work)
    own = log_for(events)
    extra = log_for(pl.read_parquet(work/"external.parquet"))
    query = own.filter(group >= 0)
    log = pl.concat([own, extra]).select("Id", "start").filter(pl.col("start").is_finite())
    log = log.sort("start")
    ids = log["Id"].to_numpy()
    starts = log["start"].to_numpy()
    finish = query["end"].to_numpy()
    q_start = query["start"].to_numpy()
    key = query["Id"].to_numpy()
    table = pl.read_parquet(work / "log_live_start.parquet")
    assert table["Id"].equals(query["Id"])
    # Only earlier arrivals are registered. Same-tick events are still invisible.
    seen = np.full(int(max(ids.max(), key.max()))+3, -1, dtype="int32")
    assert ids.min() >= 0 and starts.min() >= 0
    order = np.argsort(finish, kind="stable")
    cuts_at = np.r_[0, np.flatnonzero(np.diff(finish[order]))+1, len(order)]
    ticks = finish[order[cuts_at[:-1]]]
    stop = np.searchsorted(starts, ticks, side="left")
    cursor = 0
    expected = np.zeros((2, len(order)), dtype=bool)
    for begin, end, next_cursor in zip(cuts_at, cuts_at[1:], stop):
        seen[ids[cursor:next_cursor]] = starts[cursor:next_cursor]
        cursor = next_cursor
        ix = order[begin:end]
        expected[0, ix] = seen[key[ix]+1] == q_start[ix]
        expected[1, ix] = seen[key[ix]-1] == q_start[ix]
    assert np.array_equal(expected[0], table["observed_co_start_plus"].to_numpy())
    assert np.array_equal(expected[1], table["observed_co_start_minus"].to_numpy())
    for w in (5, 60, 240, 1440):
        counts = stop - np.searchsorted(starts, ticks-w, side="left")
        assert np.array_equal(np.repeat(counts, np.diff(cuts_at)),
                              table[f"log_prior_{w}"].to_numpy()[order])
    return dict(arrival_only=True, rows_replayed=len(order), distinct_exit_ticks=len(ticks),
                external_records=len(extra), strict_prior_matches=True)


if __name__ == "__main__":
    create_stream()
