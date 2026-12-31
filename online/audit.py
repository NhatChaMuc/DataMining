"""Falsification checks on the actual event data, without accessing outcomes."""
import json

import numpy as np
import polars as pl

from .extract import station
from .features import inputs, snapshot, throughput
from .train import MODELS, REPORT, WORK, save


def audit(work=WORK, report=REPORT, models=MODELS):
    events, group, cuts, clocks = inputs(work)
    protocol = json.loads((models / "protocol.json").read_text(encoding="utf8"))
    assert protocol["start_boundaries"] == cuts
    spec = protocol["stages"]["line"]
    fields = [c for c in spec["columns"] if not c.startswith("past_")]
    checked = 0
    offset = 0
    for i, path in enumerate(sorted(work.glob("sensors_*.parquet"))):
        sensors = pl.read_parquet(path)
        chunk = events.slice(offset, len(sensors))
        now = clocks["line"][offset:offset+len(chunk)]
        ok = np.isfinite(now)
        offset += len(chunk)
        # Replay the tick. Remove *all* later station events and readings.
        recorded = {s: chunk[f"first{s}"].to_numpy() <= now for s in range(52)}
        visible = {"Id": chunk["Id"]}
        for s, mask in recorded.items():
            c = f"first{s}"
            visible[c] = np.where(mask, chunk[c].to_numpy(), np.nan)
        readings = {"Id": sensors["Id"]}
        for col in sensors.columns[1:]:
            readings[col] = np.where(recorded[station(col)], sensors[col].to_numpy(), np.nan)
        replay = snapshot(pl.DataFrame(visible), pl.DataFrame(readings), "line")
        stored = pl.read_parquet(work / f"line_{i:04d}.parquet", columns=fields)
        assert np.array_equal(stored.to_numpy()[ok], replay.select(fields).to_numpy()[ok],
                              equal_nan=True)
        checked += int(ok.sum())
    assert checked == int(np.isfinite(clocks["line"]).sum())
    # Removing same-tick or later exits must not affect throughput counters.
    end = clocks["exit"]
    for tick in [*cuts, int(np.nanmedian(end))]:
        q = np.array([tick])
        earlier = events.filter(end < tick)
        assert throughput(events, q).equals(throughput(earlier, q))
    assert (clocks["line"][np.isfinite(clocks["line"])] <
            end[np.isfinite(clocks["line"])]).all()
    for stage, settings in protocol["stages"].items():
        for col in settings["columns"]:
            assert col.startswith(("age_", "readings_", "gap_", "past_", "L")) or col in (
                "elapsed", "stations_seen")
            if col.startswith("L"):
                assert station(col) not in (24, 25)
    counts = dict(rows=len(events), advance_predictions=checked,
                  no_line_trigger=len(events)-checked,
                  no_timestamp=int(np.isnan(end).sum()),
                  purged_boundary_crossings=int(((group < 0) & np.isfinite(end)).sum()),
                  later_events_removed_identical_features=True,
                  strict_history_checks=3, time_disjoint=True)
    save(counts, report / "audit.json")
    print("Audit", counts, flush=True)


if __name__ == "__main__":
    audit()
