"""Chunked, ID-aligned feature preparation for Bosch numeric/date/categorical."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

STATION = re.compile(r"^(L\d+_S\d+)_")


def hash_ids(ids, seed):
    return np.fromiter((int.from_bytes(hashlib.blake2b(
        f"{seed}:{int(i)}".encode("ascii"), digest_size=8).digest(), "little")
        for i in ids), dtype=np.uint64, count=len(ids))


def split_ids(ids, y, seed=42, normal_fraction=.5):
    """Reproduce original 20% test; select two disjoint 10% holdouts from rest."""
    if not 0 < normal_fraction <= 1:
        raise ValueError("normal_fraction must be in (0,1]")
    ids, y = np.asarray(ids), np.asarray(y)
    if not np.isin(y, [0, 1]).all() or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected unique IDs and binary labels")
    hashes = hash_ids(ids, seed)
    secondary = hash_ids(ids, seed+1)
    split = np.full(len(ids), "unused", dtype="U11")
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        if len(idx) < 20:
            raise ValueError("Need at least 20 examples of each class")
        ordered = idx[np.argsort(hashes[idx], kind="stable")]
        n_test = round(len(idx)*.2)
        split[ordered[:n_test]] = "test"
        pool = ordered[n_test:]
        pool = pool[np.argsort(secondary[pool], kind="stable")]
        n_hold = max(1, round(len(pool)*.1))
        split[pool[:n_hold]] = "validation"
        split[pool[n_hold:2*n_hold]] = "calibration"
        fit = pool[2*n_hold:]
        if label == 0:
            fit = fit[:max(1, round(len(fit)*normal_fraction))]
        split[fit] = "train"
    return split


def groups(columns):
    out = {}
    for c in columns:
        match = STATION.match(c)
        if match:
            out.setdefault(match.group(1), []).append(c)
    return out


def row_features(numeric, date=None, category=None, include_id=False):
    sensors = numeric.drop(columns=["Id", "Response"]).astype("float32")
    extra = {"NUM_count": sensors.count(axis=1)}
    if include_id:
        extra["ID_value"] = numeric["Id"]
    for station, cols in groups(sensors.columns).items():
        v = sensors[cols]
        count = v.count(axis=1)
        extra[f"N_{station}_count"] = count
        extra[f"N_{station}_visited"] = count.gt(0)
        extra[f"N_{station}_mean"] = v.mean(axis=1)
        extra[f"N_{station}_std"] = v.std(axis=1)
        extra[f"N_{station}_min"] = v.min(axis=1)
        extra[f"N_{station}_max"] = v.max(axis=1)
    start = pd.Series(np.nan, index=numeric.index, dtype="float32")
    end = start.copy()
    if date is not None:
        d = date.drop(columns="Id")
        start, end = d.min(axis=1), d.max(axis=1)
        extra.update(D_start=start, D_end=end, D_duration=end-start,
                     D_count=d.count(axis=1))
        lines = {}
        for station, cols in groups(d.columns).items():
            lines.setdefault(station.split("_")[0], []).extend(cols)
            v = d[cols]
            lo, hi = v.min(axis=1), v.max(axis=1)
            extra[f"D_{station}_start"] = lo
            extra[f"D_{station}_offset"] = lo-start
            extra[f"D_{station}_duration"] = hi-lo
            extra[f"D_{station}_count"] = v.count(axis=1)
        for line, cols in lines.items():
            v = d[cols]
            lo, hi = v.min(axis=1), v.max(axis=1)
            extra[f"D_{line}_start_offset"] = lo-start
            extra[f"D_{line}_duration"] = hi-lo
    if category is not None:
        c = category.drop(columns="Id")
        extra["C_count"] = c.count(axis=1)
        for station, cols in groups(c.columns).items():
            v = c[cols]
            count = v.count(axis=1)
            extra[f"C_{station}_count"] = count
            # Stable per-row signature, independent of chunk and labels.
            sig = pd.util.hash_pandas_object(v, index=False).to_numpy() % 1048573
            extra[f"C_{station}_signature"] = np.where(count > 0, sig, np.nan)
    frame = pd.concat([numeric[["Id", "Response"]], sensors,
                       pd.DataFrame(extra, index=numeric.index).astype("float32")], axis=1)
    return frame, start.to_numpy(), end.to_numpy()


def batch_context(ids, start, end):
    """Offline-only covariate context: gaps in ID and chronological order.
    No labels used. Requires all products in the inspection batch."""
    ctx = pd.DataFrame({"Id": ids})
    series = pd.Series(start)
    ctx["B_same_start_count"] = series.map(series.value_counts()).astype("float32")
    for name, keys in [("id", ids), ("time", start)]:
        valid = np.flatnonzero(pd.notna(keys))
        order = valid[np.lexsort((ids[valid], keys[valid]))]
        for field, values in [("id", ids), ("start", start), ("end", end)]:
            sorted_values = np.asarray(values[order], dtype=np.float64)
            for direction, gap in [("prev", np.r_[np.nan, np.diff(sorted_values)] if len(order) else []),
                                   ("next", np.r_[np.diff(sorted_values), np.nan] if len(order) else [])]:
                result = np.full(len(ids), np.nan, dtype="float32")
                result[order] = gap
                ctx[f"B_{name}_{field}_{direction}"] = result
    return ctx


def _reader(path, chunksize, categorical=False):
    dtype = "string" if categorical else np.float32
    return pd.read_csv(path, chunksize=chunksize, dtype=dtype)


def prepare(raw, output, chunksize=10000, seed=42, normal_fraction=.5,
            use_date=True, use_cat=True, context=False, include_id=False):
    raw, output = Path(raw), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists() or any(output.glob("*/*.parquet")):
        raise FileExistsError(f"Use a new output directory: {output}")
    numeric_path = raw/"train_numeric.csv"
    date_path, cat_path = raw/"train_date.csv", raw/"train_categorical.csv"
    sources = {"numeric": numeric_path, "date": date_path if use_date and date_path.exists() else None,
               "categorical": cat_path if use_cat and cat_path.exists() else None}
    header = pd.read_csv(numeric_path, usecols=["Id", "Response"],
                         dtype={"Id": "int64", "Response": "int8"})
    ids, y = header.Id.to_numpy(), header.Response.to_numpy()
    assignment = split_ids(ids, y, seed, normal_fraction)
    date_reader = _reader(sources["date"], chunksize) if sources["date"] else None
    cat_reader = _reader(sources["categorical"], chunksize, True) if sources["categorical"] else None
    numeric_reader = _reader(numeric_path, chunksize)
    starts, ends, pos = [], [], 0
    try:
        for i, numeric in enumerate(numeric_reader):
            numeric = numeric.reset_index(drop=True)
            numeric["Id"] = numeric.Id.astype("int64")
            numeric["Response"] = numeric.Response.astype("int8")
            size = len(numeric)
            if not np.array_equal(numeric.Id, ids[pos:pos+size]) or not np.array_equal(numeric.Response, y[pos:pos+size]):
                raise ValueError("Numeric file changed during preparation")
            aligned = []
            for reader in (date_reader, cat_reader):
                if reader is None:
                    aligned.append(None)
                    continue
                other = next(reader, None)
                if other is None:
                    raise ValueError("Auxiliary CSV ended early")
                other = other.reset_index(drop=True)
                if not np.array_equal(other.Id.astype("int64"), numeric.Id):
                    raise ValueError("CSV rows/IDs not aligned; sort all source files by Id first")
                aligned.append(other)
            frame, start, end = row_features(numeric, *aligned, include_id=include_id)
            if context:
                starts.append(start)
                ends.append(end)
            subset = assignment[pos:pos+size]
            for split in ("train", "validation", "calibration", "test"):
                part = frame.loc[subset == split]
                if len(part):
                    folder = output/split
                    folder.mkdir(exist_ok=True)
                    part.to_parquet(folder/f"part_{i:05d}.parquet", index=False)
            pos += size
            print(f"Prepared {pos:,}/{len(ids):,} products", flush=True)
        if pos != len(ids) or any(reader is not None and next(reader, None) is not None for reader in (date_reader, cat_reader)):
            raise ValueError("Input CSV lengths differ")
    finally:
        for reader in (numeric_reader, date_reader, cat_reader):
            if reader is not None:
                reader.close()
    if context:
        batch_context(ids, np.concatenate(starts), np.concatenate(ends)).to_parquet(
            output/"context.parquet", index=False)
    manifest = {"sources": {k: str(v) if v else None for k,v in sources.items()},
                "seed": seed, "normal_fraction": normal_fraction, "batch_context": context,
                "include_id": include_id, "splits": {
                    s: {"rows": int((assignment == s).sum()),
                        "defects": int(y[assignment == s].sum())}
                    for s in np.unique(assignment)}}
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
