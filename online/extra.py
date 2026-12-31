"""Development-only experiments for predicting defects at the end of a cycle."""
from pathlib import Path
import os

import numpy as np
import polars as pl

from .extract import blocks, station
from .features import event_times, inputs
from .train import WORK, REPORT

DIAG = REPORT / "development_audit"


def extra_sensors(raw, work=WORK):
    """S24 and S25 measurements can be considered after their last event only."""
    events, _, _, clocks = inputs(work)
    offset = 0
    for i, frame in enumerate(blocks(raw, "numeric")):
        chunk = events.slice(offset, len(frame))
        assert (frame["Id"] == chunk["Id"]).all()
        end = clocks["exit"][offset:offset+len(frame)]
        offset += len(frame)
        out = {"Id": frame["Id"]}
        for s in (24, 25):
            before = chunk[f"last{s}"].to_numpy() < end
            cols = [c for c in frame.columns if f"_S{s}_F" in c]
            arr = frame.select(cols).to_numpy()
            arr = np.where(before[:, None], arr, np.nan)
            for j, name in enumerate(cols):
                out[name] = arr[:, j]
        pl.DataFrame(out).write_parquet(work / f"extra_{i:04d}.parquet")
        if i % 40 == 0:
            print("extra", i, flush=True)
    assert offset == len(events)


if __name__ == "__main__":
    extra_sensors(Path(os.environ.get("BOSCH_RAW", "data/raw")))
