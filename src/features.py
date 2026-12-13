import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


_FEATURE_PATTERN = re.compile(r"^(L\d+_S\d+)_F\d+$")
_NON_FEATURE_COLUMNS = {"Id", "Response"}


def station_name(column: str) -> str | None:
    """Return the station name encoded in a Bosch feature column."""
    match = _FEATURE_PATTERN.match(column)
    return match.group(1) if match else None


def station_columns(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Group feature columns by station."""
    grouped: dict[str, list[str]] = {}
    for column in frame.columns:
        name = station_name(column)
        if name:
            grouped.setdefault(name, []).append(column)
    return grouped


def drop_sparse_columns(
    frame: pd.DataFrame,
    max_missing_fraction: float = 0.95,
) -> pd.DataFrame:
    """Drop feature columns with missingness above the configured limit."""
    if not 0 <= max_missing_fraction <= 1:
        raise ValueError("max_missing_fraction must be between 0 and 1")

    feature_columns = [
        column for column in frame.columns if column not in _NON_FEATURE_COLUMNS
    ]
    keep = frame[feature_columns].isna().mean() <= max_missing_fraction
    return frame[
        [column for column in frame.columns if column in _NON_FEATURE_COLUMNS or keep[column]]
    ].copy()


def routing_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create one binary feature per station indicating whether it was visited."""
    features = {}
    for station, columns in station_columns(frame).items():
        features[f"ROUTE_{station}"] = (
            frame[columns].notna().any(axis=1).astype(np.int8)
        )
    return pd.DataFrame(features, index=frame.index)


def station_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    """Create mean, standard deviation, minimum and maximum per station."""
    features = {}
    for station, columns in station_columns(frame).items():
        values = frame[columns]
        features[f"STAT_{station}_mean"] = values.mean(axis=1)
        features[f"STAT_{station}_std"] = values.std(axis=1)
        features[f"STAT_{station}_min"] = values.min(axis=1)
        features[f"STAT_{station}_max"] = values.max(axis=1)
    return pd.DataFrame(features, index=frame.index)


@dataclass
class FeatureBuilder:
    """Fit feature selection on training data and apply it consistently."""

    max_missing_fraction: float = 0.95
    include_routing: bool = True
    include_station_stats: bool = True
    feature_columns_: list[str] | None = None

    def fit(self, frame: pd.DataFrame) -> "FeatureBuilder":
        if not 0 <= self.max_missing_fraction <= 1:
            raise ValueError("max_missing_fraction must be between 0 and 1")

        candidates = [
            column for column in frame.columns if column not in _NON_FEATURE_COLUMNS
        ]
        missing = frame[candidates].isna().mean()
        self.feature_columns_ = [
            column for column in candidates if missing[column] <= self.max_missing_fraction
        ]
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.feature_columns_ is None:
            raise RuntimeError("FeatureBuilder must be fitted before transform")

        missing = [column for column in self.feature_columns_ if column not in frame.columns]
        if missing:
            raise KeyError(f"Missing fitted feature columns: {missing[:5]}")

        selected = frame[self.feature_columns_]
        parts = [selected]
        if self.include_routing:
            parts.append(routing_features(selected))
        if self.include_station_stats:
            parts.append(station_statistics(selected))
        return pd.concat(parts, axis=1)

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)

