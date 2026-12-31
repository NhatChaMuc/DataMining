"""Summarise categorical records from earlier stations without target encoding."""
import os
from pathlib import Path
from itertools import islice
from zipfile import ZipFile

import numpy as np
import polars as pl

from .extract import station
from .features import inputs
from .train import WORK


def read_codes(raw, work=WORK, include_test=False):
    events, groups, _, clocks = inputs(work)
    keep = groups >= 0 if include_test else (groups == 0) | (groups == 1)
    parts = []
    offset = 0
    filename = "train_categorical.csv"
    with ZipFile(raw / (filename+".zip")) as archive, archive.open(filename) as f:
        header = f.readline().decode().strip().split(",")
        # Only sensors upstream of the inspection/terminal stations.
        stations = (9, 10, 11, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30)
        mapping = {s: np.array([j for j,c in enumerate(header) if j and station(c) == s])
                   for s in stations}
        while buf := b"".join(islice(f, 12000)):
            # Treat codes T<number> as tokens, not continuous measurements.
            df = pl.read_csv(buf.replace(b"T", b""), has_header=False,
                             schema={c: pl.Int32 for c in header})
            n = len(df)
            mask = keep[offset:offset+n]
            source = events.slice(offset, n)
            assert (df["Id"] == source["Id"]).all()
            end = clocks["exit"][offset:offset+n][mask]
            offset += n
            if not mask.any():
                continue
            out = {"Id": df["Id"].filter(mask)}
            for s, idx in mapping.items():
                x = df.select([header[j] for j in idx]).to_numpy()[mask]
                before = source[f"last{s}"].to_numpy()[mask] < end
                total = np.isfinite(x).sum(axis=1)
                for name, value in [("n",total), ("nondefault",np.sum(np.isfinite(x) & (x != 1), axis=1)),
                                    ("repeated",np.sum(x[:,1:] == x[:,:-1], axis=1))]:
                    out[f"cat_{s}_{name}"] = np.where(before, value, np.nan).astype("float32")
            parts.append(pl.DataFrame(out))
            if len(parts)%20==0:
                print("categorical", offset, flush=True)
    assert offset == len(events)
    result = pl.concat(parts)
    assert (result["Id"] == events["Id"].filter(keep)).all()
    result.write_parquet(work / ("code_all.parquet" if include_test else "code_counts.parquet"))


if __name__ == "__main__":
    read_codes(Path(os.environ.get("BOSCH_RAW","data/raw")))
