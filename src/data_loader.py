from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def iter_numeric_csv(
    path: str | Path,
    chunksize: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Read the large numeric CSV in chunks and downcast sensor columns."""
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")

    reader = pd.read_csv(
        path,
        chunksize=chunksize,
        dtype={"Id": "int64", "Response": "int8"},
    )
    for chunk in reader:
        sensor_columns = chunk.select_dtypes(include=np.number).columns
        sensor_columns = sensor_columns.difference(["Id", "Response"])
        chunk[sensor_columns] = chunk[sensor_columns].astype(np.float32)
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

    train_index, test_index = train_test_split(
        frame.index,
        test_size=test_size,
        stratify=frame["Response"],
        random_state=random_state,
    )
    return frame.loc[train_index].copy(), frame.loc[test_index].copy()

