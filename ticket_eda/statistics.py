"""Numerical summaries and outlier checks used by the charts and findings.

Every number produced here is descriptive.  Nothing in this module makes a
causal claim or fills a missing value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .schema import FINAL_STATUSES, OPEN_STATUSES


def _round(value: Any, digits: int = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def _summary(series: pd.Series) -> dict[str, float | int | None]:
    values = series.dropna()
    count = int(values.size)
    if not count:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "q1": None,
            "q3": None,
            "max": None,
        }
    return {
        "count": count,
        "mean": _round(values.mean()),
        "median": _round(values.median()),
        "std": _round(values.std()),
        "min": _round(values.min()),
        "q1": _round(values.quantile(0.25)),
        "q3": _round(values.quantile(0.75)),
        "max": _round(values.max()),
    }


def _counts(series: pd.Series) -> dict[str, int]:
    counts = series.dropna().value_counts().sort_index()
    # Sorted keys keep reports reproducible regardless of row order.
    return {_count_key(key): int(value) for key, value in counts.items()}


def _count_key(value: Any) -> str:
    """Render integral floats as ``4`` rather than ``4.0``."""

    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


@dataclass(frozen=True)
class OutlierReport:
    """The result of applying one outlier rule to one numeric column."""

    column: str
    method: str
    count: int
    indices: tuple[int, ...]
    values: tuple[float, ...]
    lower_bound: float | None
    upper_bound: float | None
    note: str

    def to_dict(self) -> dict[str, object]:
        return {
            "column": self.column,
            "method": self.method,
            "count": self.count,
            "indices": list(self.indices),
            "values": list(self.values),
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "note": self.note,
        }


def detect_outliers(
    frame: pd.DataFrame,
    column: str = "resolution_hours",
    method: str = "iqr",
    threshold: float = 1.5,
) -> OutlierReport:
    """Flag values outside IQR fences or beyond a z-score threshold.

    The rule is descriptive, not a data-error verdict.  With fewer than four
    observations no value is flagged because quartiles are not informative.
    """

    if method not in {"iqr", "zscore"}:
        raise ValueError("method must be 'iqr' or 'zscore'")
    if threshold <= 0:
        raise ValueError("threshold must be a positive number")

    if column not in frame.columns:
        return OutlierReport(
            column=column,
            method=method,
            count=0,
            indices=(),
            values=(),
            lower_bound=None,
            upper_bound=None,
            note=f"column {column!r} is not present",
        )

    values = pd.to_numeric(frame[column], errors="coerce").dropna().astype("float64")
    if values.size < 4:
        return OutlierReport(
            column=column,
            method=method,
            count=0,
            indices=(),
            values=(),
            lower_bound=None,
            upper_bound=None,
            note=f"fewer than 4 observations (n={values.size}); outlier rule not applied",
        )

    if method == "iqr":
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        mask = (values < lower) | (values > upper)
        note = (
            f"IQR fences with k={threshold:g}: lower={_round(lower)}, "
            f"upper={_round(upper)}; n={values.size} observations"
        )
    else:
        mean = float(values.mean())
        std = float(values.std())
        if not np.isfinite(std) or std == 0:
            lower = upper = None
            mask = pd.Series(False, index=values.index)
            note = f"standard deviation is zero; z-score rule not applied (n={values.size})"
        else:
            lower = mean - threshold * std
            upper = mean + threshold * std
            mask = ((values - mean) / std).abs() > threshold
            note = (
                f"z-score threshold={threshold:g}: lower={_round(lower)}, "
                f"upper={_round(upper)}; n={values.size} observations"
            )

    flagged = values[mask]
    return OutlierReport(
        column=column,
        method=method,
        count=int(flagged.size),
        indices=tuple(int(index) for index in flagged.index),
        values=tuple(float(value) for value in flagged.tolist()),
        lower_bound=_round(lower),
        upper_bound=_round(upper),
        note=note,
    )


@dataclass(frozen=True)
class DatasetStatistics:
    """All descriptive statistics needed by the findings and charts."""

    total_tickets: int
    resolved_tickets: int
    unresolved_tickets: int
    status_missing: int
    status_counts: dict[str, int]
    priority_counts: dict[str, int]
    category_counts: dict[str, int]
    resolution_count: int
    resolution_mean: float | None
    resolution_median: float | None
    resolution_std: float | None
    resolution_min: float | None
    resolution_q1: float | None
    resolution_q3: float | None
    resolution_max: float | None
    rating_count: int
    rating_mean: float | None
    rating_median: float | None
    rating_std: float | None
    rating_min: float | None
    rating_max: float | None
    rating_counts: dict[str, int]
    mean_resolution_by_category: dict[str, float | None]
    median_resolution_by_category: dict[str, float | None]
    resolution_count_by_category: dict[str, int]
    missing_rates: dict[str, float]
    correlations: dict[str, dict[str, float | None]]
    paired_rating_resolution_count: int
    outliers: tuple[OutlierReport, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_tickets": self.total_tickets,
            "resolved_tickets": self.resolved_tickets,
            "unresolved_tickets": self.unresolved_tickets,
            "status_missing": self.status_missing,
            "status_counts": dict(self.status_counts),
            "priority_counts": dict(self.priority_counts),
            "category_counts": dict(self.category_counts),
            "resolution": {
                "count": self.resolution_count,
                "mean": self.resolution_mean,
                "median": self.resolution_median,
                "std": self.resolution_std,
                "min": self.resolution_min,
                "q1": self.resolution_q1,
                "q3": self.resolution_q3,
                "max": self.resolution_max,
            },
            "rating": {
                "count": self.rating_count,
                "mean": self.rating_mean,
                "median": self.rating_median,
                "std": self.rating_std,
                "min": self.rating_min,
                "max": self.rating_max,
                "counts": dict(self.rating_counts),
            },
            "mean_resolution_by_category": dict(self.mean_resolution_by_category),
            "median_resolution_by_category": dict(self.median_resolution_by_category),
            "resolution_count_by_category": dict(self.resolution_count_by_category),
            "missing_rates": dict(self.missing_rates),
            "correlations": {
                row: dict(columns) for row, columns in self.correlations.items()
            },
            "paired_rating_resolution_count": self.paired_rating_resolution_count,
            "outliers": [report.to_dict() for report in self.outliers],
        }


def compute_statistics(frame: pd.DataFrame) -> DatasetStatistics:
    """Compute descriptive statistics from an already-cleaned frame."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")

    total = int(len(frame))

    status = frame["status"] if "status" in frame.columns else pd.Series(dtype="object")
    resolved = int(status.isin(FINAL_STATUSES).sum())
    unresolved = int(status.isin(OPEN_STATUSES).sum())
    status_missing = int(total - status.notna().sum())

    resolution = (
        frame["resolution_hours"].astype("float64")
        if "resolution_hours" in frame.columns
        else pd.Series(dtype="float64")
    )
    resolution_stats = _summary(resolution)

    rating = (
        frame["customer_rating"].astype("float64")
        if "customer_rating" in frame.columns
        else pd.Series(dtype="float64")
    )
    rating_stats = _summary(rating)

    category_means: dict[str, float | None] = {}
    category_medians: dict[str, float | None] = {}
    category_counts: dict[str, int] = {}
    if "category" in frame.columns and "resolution_hours" in frame.columns:
        grouped = frame.dropna(subset=["category", "resolution_hours"]).groupby("category")
        means = grouped["resolution_hours"].mean().sort_index()
        medians = grouped["resolution_hours"].median().sort_index()
        counts = grouped["resolution_hours"].count().sort_index()
        category_means = {str(k): _round(v) for k, v in means.items()}
        category_medians = {str(k): _round(v) for k, v in medians.items()}
        category_counts = {str(k): int(v) for k, v in counts.items()}

    numeric = frame.select_dtypes(include="number")
    # resolution_time_hours is the raw source of resolution_hours; keeping both
    # would add a perfect 1.00 correlation that carries no new information.
    if "resolution_hours" in numeric.columns and "resolution_time_hours" in numeric.columns:
        numeric = numeric.drop(columns=["resolution_time_hours"])
    numeric = numeric.loc[:, numeric.notna().any()]
    correlations: dict[str, dict[str, float | None]] = {}
    if numeric.shape[1] >= 2:
        corr = numeric.corr(numeric_only=True)
        for row in corr.index:
            correlations[str(row)] = {
                str(column): _round(corr.loc[row, column])
                for column in corr.columns
            }

    paired = 0
    if {"resolution_hours", "customer_rating"}.issubset(frame.columns):
        paired = int(
            frame[["resolution_hours", "customer_rating"]].dropna().shape[0]
        )

    outliers: tuple[OutlierReport, ...] = ()
    if "resolution_hours" in frame.columns:
        outliers = (detect_outliers(frame, "resolution_hours"),)

    missing_rates = {
        str(column): round(float(frame[column].isna().mean()), 4) if total else 0.0
        for column in frame.columns
    }

    return DatasetStatistics(
        total_tickets=total,
        resolved_tickets=resolved,
        unresolved_tickets=unresolved,
        status_missing=status_missing,
        status_counts=_counts(status),
        priority_counts=_counts(frame["priority"]) if "priority" in frame.columns else {},
        category_counts=_counts(frame["category"]) if "category" in frame.columns else {},
        resolution_count=int(resolution_stats["count"]),
        resolution_mean=resolution_stats["mean"],
        resolution_median=resolution_stats["median"],
        resolution_std=resolution_stats["std"],
        resolution_min=resolution_stats["min"],
        resolution_q1=resolution_stats["q1"],
        resolution_q3=resolution_stats["q3"],
        resolution_max=resolution_stats["max"],
        rating_count=int(rating_stats["count"]),
        rating_mean=rating_stats["mean"],
        rating_median=rating_stats["median"],
        rating_std=rating_stats["std"],
        rating_min=rating_stats["min"],
        rating_max=rating_stats["max"],
        rating_counts=_counts(frame["customer_rating"])
        if "customer_rating" in frame.columns
        else {},
        mean_resolution_by_category=category_means,
        median_resolution_by_category=category_medians,
        resolution_count_by_category=category_counts,
        missing_rates=missing_rates,
        correlations=correlations,
        paired_rating_resolution_count=paired,
        outliers=outliers,
    )
