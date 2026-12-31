"""Stream Bosch input archives. Optional test_date contains timestamps only."""
import os
os.environ.setdefault("POLARS_MAX_THREADS", "4")
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl


def blocks(raw, table, size=8192, external=False):
    if external and table != "date":
        raise ValueError("Only unlabeled station times are allowed")
    name = ("test_" if external else "train_") + table + ".csv"
    with ZipFile(Path(raw) / (name + ".zip")) as archive, archive.open(name) as stream:
        header = stream.readline().decode().strip().split(",")
        assert header[0] == "Id" and len(set(header)) == len(header)
        schema = {c: pl.Int32 if c == "Id" else pl.Float32 for c in header}
        while buf := b"".join(islice(stream, size)):
            yield pl.read_csv(buf, schema=schema, has_header=False)


def station(column):
    return int(column.split("_")[1][1:])


def scan_times(raw, work, external=False):
    """Each tick is 0.01 Bosch units. Exclude labels from the event stream."""
    work.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, df in enumerate(blocks(raw, "date", external=external)):
        if not i:
            groups = [[c for c in df.columns[1:] if station(c) == s] for s in range(52)]
            assert all(groups) and "Response" not in df
        out = {"Id": df["Id"]}
        for s, cols in enumerate(groups):
            t = np.rint(df.select(cols).to_numpy() * 100)
            out[f"first{s}"] = np.fmin.reduce(t, axis=1)
            out[f"last{s}"] = np.fmax.reduce(t, axis=1)
            out[f"count{s}"] = np.isfinite(t).sum(axis=1).astype("uint16")
        parts.append(pl.DataFrame(out))
        if i % 30 == 0:
            print("date", i, flush=True)
    clock = pl.concat(parts)
    assert clock["Id"].n_unique() == len(clock)
    clock.write_parquet(work / ("external.parquet" if external else "events.parquet"))
    print("date rows", len(clock), flush=True)


def scan_numeric(raw, work):
    """Keep numeric sensors separate from the response. No time mapping for S24/25."""
    ids = pl.read_parquet(work / "events.parquet", columns=["Id"])["Id"]
    labels = []
    offset = 0
    for i, df in enumerate(blocks(raw, "numeric")):
        assert (df["Id"] == ids.slice(offset, len(df))).all()
        offset += len(df)
        if not i:
            cols = [c for c in df.columns if "_F" in c and station(c) not in (24, 25)]
            assert "Id" not in cols and "Response" not in cols
        assert df["Response"].is_in([0., 1.]).all() and not df["Response"].null_count()
        labels.append(df.select("Id", pl.col("Response").cast(pl.Int8)))
        df.select(["Id", *cols]).write_parquet(work / f"sensors_{i:04d}.parquet")
        if i % 30 == 0:
            print("numeric", i, flush=True)
    assert offset == len(ids)
    pl.concat(labels).write_parquet(work / "labels.parquet")
    print("numeric rows", offset, flush=True)
