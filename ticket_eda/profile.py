"""Task A - data profile: shape, dtypes, missingness, unique values and stats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def _round(value: Any, digits: int = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


@dataclass(frozen=True)
class ColumnProfile:
    """A compact profile of one column."""

    name: str
    dtype: str
    non_null: int
    missing: int
    missing_pct: float
    unique: int
    top_value: str | None = None
    top_count: int = 0
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    minimum: float | None = None
    q1: float | None = None
    q3: float | None = None
    maximum: float | None = None
    is_constant: bool = False

    @property
    def is_numeric(self) -> bool:
        return _looks_numeric(self.dtype)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "non_null": self.non_null,
            "missing": self.missing,
            "missing_pct": self.missing_pct,
            "unique": self.unique,
            "top_value": self.top_value,
            "top_count": self.top_count,
            "mean": self.mean,
            "median": self.median,
            "std": self.std,
            "minimum": self.minimum,
            "q1": self.q1,
            "q3": self.q3,
            "maximum": self.maximum,
            "is_constant": self.is_constant,
        }


def _looks_numeric(dtype: str) -> bool:
    """Best-effort dtype check used by JSON-friendly column profiles."""

    lowered = dtype.lower()
    return any(token in lowered for token in ("int", "float", "double", "decimal"))


@dataclass(frozen=True)
class DataProfile:
    """The complete Task A profile for a frame."""

    rows: int
    columns: tuple[str, ...]
    column_profiles: dict[str, ColumnProfile]
    duplicate_rows: int
    duplicate_ticket_ids: int
    missing_cells: int
    memory_bytes: int
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    constant_columns: tuple[str, ...]
    high_cardinality_columns: tuple[str, ...]

    def missingness(self) -> pd.DataFrame:
        """Return one row per column with counts and percentages."""

        records = [
            {
                "column": profile.name,
                "dtype": profile.dtype,
                "non_null": profile.non_null,
                "missing": profile.missing,
                "missing_pct": profile.missing_pct,
            }
            for profile in self.column_profiles.values()
        ]
        return pd.DataFrame(
            records,
            columns=["column", "dtype", "non_null", "missing", "missing_pct"],
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "rows": self.rows,
            "columns": list(self.columns),
            "column_profiles": {
                name: profile.to_dict()
                for name, profile in self.column_profiles.items()
            },
            "duplicate_rows": self.duplicate_rows,
            "duplicate_ticket_ids": self.duplicate_ticket_ids,
            "missing_cells": self.missing_cells,
            "memory_bytes": self.memory_bytes,
            "numeric_columns": list(self.numeric_columns),
            "categorical_columns": list(self.categorical_columns),
            "constant_columns": list(self.constant_columns),
            "high_cardinality_columns": list(self.high_cardinality_columns),
        }


def _numeric_summary(series: pd.Series) -> dict[str, float | None]:
    values = series.dropna()
    if values.empty:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "minimum": None,
            "q1": None,
            "q3": None,
            "maximum": None,
        }
    return {
        "mean": _round(values.mean()),
        "median": _round(values.median()),
        "std": _round(values.std()),
        "minimum": _round(values.min()),
        "q1": _round(values.quantile(0.25)),
        "q3": _round(values.quantile(0.75)),
        "maximum": _round(values.max()),
    }


def _top_value(series: pd.Series) -> tuple[str | None, int]:
    values = series.dropna()
    if values.empty:
        return None, 0
    counts = values.value_counts(dropna=True)
    return str(counts.index[0]), int(counts.iloc[0])


def profile_data(frame: pd.DataFrame) -> DataProfile:
    """Build the Task A data profile for ``frame``.

    The frame is not modified.  Numeric statistics are only produced for true
    numeric dtypes; identifiers and text columns get counts and a top value.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")

    rows = int(len(frame))
    profiles: dict[str, ColumnProfile] = {}
    missing_cells = 0

    for name in frame.columns:
        series = frame[name]
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        missing_cells += missing
        unique = int(series.nunique(dropna=True))
        top_value, top_count = _top_value(series)

        numeric = is_numeric_dtype(series) and not is_bool_dtype(series)
        stats = _numeric_summary(series) if numeric else {}

        profiles[str(name)] = ColumnProfile(
            name=str(name),
            dtype=str(series.dtype),
            non_null=non_null,
            missing=missing,
            missing_pct=round(100 * missing / rows, 2) if rows else 0.0,
            unique=unique,
            top_value=top_value,
            top_count=top_count,
            mean=stats.get("mean"),
            median=stats.get("median"),
            std=stats.get("std"),
            minimum=stats.get("minimum"),
            q1=stats.get("q1"),
            q3=stats.get("q3"),
            maximum=stats.get("maximum"),
            is_constant=rows > 0 and unique <= 1,
        )

    numeric_columns = tuple(
        str(name)
        for name in frame.columns
        if is_numeric_dtype(frame[name]) and not is_bool_dtype(frame[name])
    )
    categorical_columns = tuple(
        str(name) for name in frame.columns if str(name) not in numeric_columns
    )

    duplicate_rows = int(frame.duplicated().sum()) if rows else 0
    duplicate_ticket_ids = 0
    if "ticket_id" in frame.columns:
        ids = frame["ticket_id"].dropna()
        duplicate_ticket_ids = int(ids.duplicated().sum())

    constant_columns = tuple(
        name for name, profile in profiles.items() if profile.is_constant
    )
    high_cardinality_columns = tuple(
        name
        for name, profile in profiles.items()
        if rows > 0 and profile.unique == profile.non_null == rows
    )

    return DataProfile(
        rows=rows,
        columns=tuple(str(c) for c in frame.columns),
        column_profiles=profiles,
        duplicate_rows=duplicate_rows,
        duplicate_ticket_ids=duplicate_ticket_ids,
        missing_cells=missing_cells,
        memory_bytes=int(frame.memory_usage(deep=True).sum()),
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        constant_columns=constant_columns,
        high_cardinality_columns=high_cardinality_columns,
    )


def numeric_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a tidy table of numeric-column summary statistics."""

    records: list[dict[str, object]] = []
    for name in frame.columns:
        series = frame[name]
        if not (is_numeric_dtype(series) and not is_bool_dtype(series)):
            continue
        stats = _numeric_summary(series)
        records.append(
            {
                "column": str(name),
                "count": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "mean": stats["mean"],
                "median": stats["median"],
                "std": stats["std"],
                "min": stats["minimum"],
                "q1": stats["q1"],
                "q3": stats["q3"],
                "max": stats["maximum"],
            }
        )
    return pd.DataFrame(
        records,
        columns=["column", "count", "missing", "mean", "median", "std", "min", "q1", "q3", "max"],
    )


def categorical_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return counts, uniqueness and top values for non-numeric columns."""

    records: list[dict[str, object]] = []
    for name in frame.columns:
        series = frame[name]
        if is_numeric_dtype(series) and not is_bool_dtype(series):
            continue
        top_value, top_count = _top_value(series)
        non_null = int(series.notna().sum())
        records.append(
            {
                "column": str(name),
                "non_null": non_null,
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
                "top_value": top_value,
                "top_count": top_count,
                "top_share": round(top_count / non_null, 4) if non_null else 0.0,
            }
        )
    return pd.DataFrame(
        records,
        columns=["column", "non_null", "missing", "unique", "top_value", "top_count", "top_share"],
    )
