import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


_STATION_PATTERN = re.compile(r"^(L\d+_S\d+)_F\d+$")


def iter_numeric_csv(
    path: str | Path,
    chunksize: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Read the large numeric CSV in chunks and downcast sensor columns."""
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")

    reader = pd.read_csv(path, chunksize=chunksize, dtype=np.float32)
    for chunk in reader:
        if "Id" not in chunk.columns or "Response" not in chunk.columns:
            raise KeyError("train_numeric.csv must contain Id and Response columns")
        chunk["Id"] = chunk["Id"].astype(np.int64)
        chunk["Response"] = chunk["Response"].astype(np.int8)
        yield chunk


def save_chunks_to_parquet(
    source: str | Path,
    output_dir: str | Path,
    chunksize: int = 100_000,
) -> list[Path]:
    """Write each input chunk as a Parquet file for later reuse."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    for index, chunk in enumerate(iter_numeric_csv(source, chunksize)):
        path = output_dir / f"chunk_{index:05d}.parquet"
        chunk.to_parquet(path, index=False)
        paths.append(path)

    return paths


def stratified_split(
    frame: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split while preserving the original defect ratio."""
    if "Response" not in frame.columns:
        raise KeyError("Response column is required")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    labels = frame["Response"].to_numpy()
    rng = np.random.default_rng(random_state)
    test_mask = np.zeros(len(frame), dtype=bool)
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        test_count = int(round(len(positions) * test_size))
        test_mask[rng.choice(positions, size=test_count, replace=False)] = True

    return frame.loc[~test_mask].copy(), frame.loc[test_mask].copy()


def summarize_numeric_csv(
    path: str | Path,
    chunksize: int = 100_000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Compute missingness and class statistics without loading the full CSV."""
    missing_counts = None
    response_counts: Counter[int] = Counter()
    row_count = 0
    duplicate_id_count = 0
    seen_ids: set[int] = set()
    columns = None

    for chunk in iter_numeric_csv(path, chunksize):
        row_count += len(chunk)
        response_counts.update(chunk["Response"].to_numpy().tolist())
        if columns is None:
            columns = chunk.columns.tolist()
            missing_counts = np.zeros(len(columns), dtype=np.int64)
        chunk_missing = chunk.isna().sum().to_numpy(dtype=np.int64)
        missing_counts += chunk_missing

        chunk_ids = chunk["Id"].to_numpy().tolist()
        previous_unique_count = len(seen_ids)
        seen_ids.update(chunk_ids)
        duplicate_id_count += len(chunk_ids) - (len(seen_ids) - previous_unique_count)

    if columns is None or missing_counts is None:
        raise ValueError("CSV is empty")

    missing_report = pd.DataFrame(
        {
            "column": columns,
            "missing_count": missing_counts,
            "missing_fraction": missing_counts / row_count,
        }
    )
    missing_report["station"] = missing_report["column"].map(_station_name)

    station_rows = []
    for station, station_frame in missing_report[
        missing_report["station"].notna()
    ].groupby("station", sort=True):
        station_rows.append(
            {
                "station": station,
                "feature_count": len(station_frame),
                "missing_count": int(station_frame["missing_count"].sum()),
                "missing_fraction": float(
                    station_frame["missing_count"].sum()
                    / (len(station_frame) * row_count)
                ),
                "mean_column_missing_fraction": float(
                    station_frame["missing_fraction"].mean()
                ),
            }
        )
    station_report = pd.DataFrame(station_rows)

    summary = {
        "row_count": row_count,
        "column_count": len(columns),
        "unique_id_count": len(seen_ids),
        "duplicate_id_count": duplicate_id_count,
        "response_counts": {
            str(label): int(count) for label, count in sorted(response_counts.items())
        },
        "response_fractions": {
            str(label): float(count / row_count)
            for label, count in sorted(response_counts.items())
        },
    }
    return missing_report, station_report, summary


def write_eda_reports(
    path: str | Path,
    output_dir: str | Path,
    chunksize: int = 100_000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run EDA and write column, station and summary reports."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    missing_report, station_report, summary = summarize_numeric_csv(path, chunksize)

    missing_report.to_csv(output_dir / "eda_missing.csv", index=False)
    station_report.to_csv(output_dir / "eda_station.csv", index=False)
    (output_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return missing_report, station_report, summary


def prepare_stratified_split(
    source: str | Path,
    train_dir: str | Path,
    test_dir: str | Path,
    test_size: float = 0.20,
    train_normal_fraction: float = 0.10,
    random_state: int = 42,
    chunksize: int = 100_000,
) -> dict[str, object]:
    """Create exact class-stratified Train/Test Parquet chunks in two passes."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if not 0 <= train_normal_fraction <= 1:
        raise ValueError("train_normal_fraction must be between 0 and 1")

    source = Path(source)
    train_dir = Path(train_dir)
    test_dir = Path(test_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    for directory in (train_dir, test_dir):
        for old_chunk in directory.glob("chunk_*.parquet"):
            old_chunk.unlink()

    hash_arrays = []
    label_arrays = []
    row_count = 0
    for chunk in iter_numeric_csv(source, chunksize):
        row_count += len(chunk)
        hash_arrays.append(_hash_ids(chunk["Id"].to_numpy(), random_state))
        label_arrays.append(chunk["Response"].to_numpy(copy=True))

    hashes = np.concatenate(hash_arrays)
    labels = np.concatenate(label_arrays)
    test_thresholds = {}
    test_counts = {}
    train_normal_threshold = np.uint64(0)
    train_normal_count = 0
    target_train_counts = {}
    for label in np.unique(labels):
        class_hashes = hashes[labels == label]
        test_count = int(round(len(class_hashes) * test_size))
        test_counts[int(label)] = test_count
        if test_count:
            test_thresholds[int(label)] = np.partition(
                class_hashes,
                test_count - 1,
            )[test_count - 1]
        else:
            test_thresholds[int(label)] = np.uint64(0)

        train_pool = class_hashes[
            class_hashes > test_thresholds[int(label)]
        ]
        if int(label) == 0:
            train_normal_count = int(
                round(len(train_pool) * train_normal_fraction)
            )
            target_train_counts[0] = train_normal_count
            if train_normal_count:
                train_normal_threshold = np.partition(
                    train_pool,
                    train_normal_count - 1,
                )[train_normal_count - 1]
        else:
            target_train_counts[int(label)] = len(train_pool)

    train_counts: Counter[int] = Counter()
    test_counts_actual: Counter[int] = Counter()
    train_paths = []
    test_paths = []
    for chunk_index, chunk in enumerate(iter_numeric_csv(source, chunksize)):
        chunk_hashes = _hash_ids(chunk["Id"].to_numpy(), random_state)
        test_mask = np.fromiter(
            (
                test_counts[int(label)] > 0
                and chunk_hashes[position] <= test_thresholds[int(label)]
                for position, label in enumerate(chunk["Response"].to_numpy())
            ),
            dtype=bool,
            count=len(chunk),
        )
        train_mask = np.fromiter(
            (
                not test_mask[position]
                and (
                    int(label) == 1
                    or (
                        train_normal_count > 0
                        and chunk_hashes[position] <= train_normal_threshold
                    )
                )
                for position, label in enumerate(chunk["Response"].to_numpy())
            ),
            dtype=bool,
            count=len(chunk),
        )
        train_chunk = chunk.loc[train_mask]
        test_chunk = chunk.loc[test_mask]
        train_counts.update(train_chunk["Response"].to_numpy().tolist())
        test_counts_actual.update(test_chunk["Response"].to_numpy().tolist())

        if len(train_chunk):
            train_path = train_dir / f"chunk_{chunk_index:05d}.parquet"
            train_chunk.to_parquet(train_path, index=False)
            train_paths.append(train_path)
        if len(test_chunk):
            test_path = test_dir / f"chunk_{chunk_index:05d}.parquet"
            test_chunk.to_parquet(test_path, index=False)
            test_paths.append(test_path)

    target_test_counts = {
        int(label): int(count) for label, count in test_counts.items()
    }
    actual_test_counts = {
        int(label): int(count) for label, count in test_counts_actual.items()
    }
    if actual_test_counts != target_test_counts:
        raise RuntimeError(
            f"Test split count mismatch: target={target_test_counts}, "
            f"actual={actual_test_counts}"
        )

    actual_train_counts = {
        int(label): int(count) for label, count in train_counts.items()
    }
    if actual_train_counts != target_train_counts:
        raise RuntimeError(
            f"Train sample count mismatch: target={target_train_counts}, "
            f"actual={actual_train_counts}"
        )

    summary = {
        "source": str(source),
        "random_state": random_state,
        "test_size": test_size,
        "train_normal_fraction": train_normal_fraction,
        "row_count": row_count,
        "train_row_count": sum(train_counts.values()),
        "test_row_count": sum(test_counts_actual.values()),
        "train_response_counts": {
            str(label): int(count) for label, count in sorted(train_counts.items())
        },
        "test_response_counts": {
            str(label): int(count) for label, count in sorted(test_counts_actual.items())
        },
        "target_test_counts": {
            str(label): int(count) for label, count in sorted(test_counts.items())
        },
        "target_train_counts": {
            str(label): int(count)
            for label, count in sorted(target_train_counts.items())
        },
    }
    (train_dir.parent / "split_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def _station_name(column: str) -> str | None:
    match = _STATION_PATTERN.match(column)
    return match.group(1) if match else None


def _hash_ids(ids: np.ndarray, seed: int) -> np.ndarray:
    """Create deterministic, uniformly distributed 64-bit hashes for IDs."""
    return np.fromiter(
        (
            int.from_bytes(
                hashlib.blake2b(
                    f"{seed}:{int(id_value)}".encode("ascii"),
                    digest_size=8,
                ).digest(),
                "little",
            )
            for id_value in ids
        ),
        dtype=np.uint64,
        count=len(ids),
    )

