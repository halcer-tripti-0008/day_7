"""Documented cleaning rules for exploratory analysis.

Principles
----------
1. **Never mutate the caller's frame.**  Every function starts with a copy.
2. **Never impute silently.**  Invalid values become missing (``NaN`` /
   ``NaT``) and are counted in a :class:`DataQualityReport`.
3. **Keep raw and processed data distinct.**  :func:`clean_tickets` returns a
   new frame and leaves the original untouched.
4. **Derived values are labelled.**  ``resolution_hours`` is either the
   recorded ``resolution_time_hours`` or, when absent, the difference between
   ``resolved_at`` and ``created_at``.  The rule is recorded in the docs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .schema import VALID_PRIORITIES, VALID_STATUSES

TEXT_COLUMNS: tuple[str, ...] = (
    "ticket_id",
    "category",
    "priority",
    "status",
    "description",
    "customer",
    "subject",
)

# Which text columns get which canonical casing.
LOWERCASE_FIELDS = ("priority", "status")
TITLE_CASE_FIELDS = ("category",)


@dataclass(frozen=True)
class QualityIssue:
    """One column-level data quality problem found while cleaning."""

    column: str
    issue: str
    count: int
    examples: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "column": self.column,
            "issue": self.issue,
            "count": self.count,
            "examples": list(self.examples),
        }


@dataclass(frozen=True)
class DataQualityReport:
    """Everything a reader needs to know about values that changed meaning."""

    rows: int
    rejected_rows: int = 0
    duplicate_rows: int = 0
    duplicate_ticket_ids: int = 0
    issues: tuple[QualityIssue, ...] = ()

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    @property
    def affected_values(self) -> int:
        return sum(issue.count for issue in self.issues)

    def to_dict(self) -> dict[str, object]:
        return {
            "rows": self.rows,
            "rejected_rows": self.rejected_rows,
            "duplicate_rows": self.duplicate_rows,
            "duplicate_ticket_ids": self.duplicate_ticket_ids,
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True)
class CleanResult:
    """A cleaned frame and the report explaining every changed value."""

    frame: pd.DataFrame
    quality: DataQualityReport

    @property
    def rows(self) -> int:
        return len(self.frame)


def _clean_text(series: pd.Series) -> pd.Series:
    """Trim, collapse internal whitespace, and turn blank strings into NA."""

    text = series.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    return text.replace("", pd.NA)


def _examples(series: pd.Series, mask: pd.Series, limit: int = 3) -> tuple[str, ...]:
    """Return up to ``limit`` distinct printed values selected by ``mask``."""

    values = series[mask.fillna(False)].dropna().astype(str).unique()
    return tuple(str(value) for value in values[:limit])


def _numeric(series: pd.Series) -> pd.Series:
    """Convert to float64, mapping non-numeric text to NaN."""

    converted = pd.to_numeric(series, errors="coerce")
    return converted.astype("float64")


def _append_issue(
    issues: list[QualityIssue],
    column: str,
    issue: str,
    count: int,
    examples: Iterable[str] = (),
) -> None:
    if count:
        issues.append(
            QualityIssue(
                column=column,
                issue=issue,
                count=int(count),
                examples=tuple(examples),
            )
        )


def _clean_enum(
    series: pd.Series,
    column: str,
    allowed: tuple[str, ...],
    issues: list[QualityIssue],
) -> pd.Series:
    """Normalise an enum-like text column and replace unknown values with NA."""

    canonical = (
        _clean_text(series)
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    known = canonical.isin(allowed)
    unknown = canonical.notna() & ~known
    _append_issue(
        issues,
        column,
        f"invalid value (allowed: {', '.join(allowed)})",
        int(unknown.sum()),
        _examples(canonical, unknown),
    )
    return canonical.where(known, pd.NA)


def _clean_hours(
    series: pd.Series, column: str, issues: list[QualityIssue]
) -> pd.Series:
    """Convert a duration to finite, non-negative float64 hours."""

    numeric = _numeric(series)
    non_numeric = series.notna() & numeric.isna()
    _append_issue(
        issues, column, "not a number", int(non_numeric.sum()),
        _examples(series, non_numeric),
    )

    negative = numeric.notna() & (numeric < 0)
    _append_issue(
        issues, column, "negative duration", int(negative.sum()),
        _examples(series, negative),
    )

    non_finite = numeric.notna() & ~np.isfinite(numeric)
    _append_issue(
        issues, column, "non-finite value", int(non_finite.sum()),
        _examples(series, non_finite),
    )

    bad = numeric.isna() | negative | non_finite
    # ``numeric.isna()`` includes values that were blank in the source, but
    # those are missing, not invalid, so the issue counts above only use the
    # value masks.  The result itself is NaN for every unusable value.
    return numeric.mask(bad)


def _clean_rating(series: pd.Series, issues: list[QualityIssue]) -> pd.Series:
    """Convert a 1-5 integer rating; everything else becomes missing."""

    numeric = _numeric(series)
    non_numeric = series.notna() & numeric.isna()
    _append_issue(
        issues, "customer_rating", "not a number", int(non_numeric.sum()),
        _examples(series, non_numeric),
    )

    non_integer = numeric.notna() & (numeric % 1 != 0)
    _append_issue(
        issues, "customer_rating", "not an integer", int(non_integer.sum()),
        _examples(series, non_integer),
    )

    out_of_range = numeric.notna() & ~non_integer & ~numeric.between(1, 5)
    _append_issue(
        issues, "customer_rating", "outside the 1-5 range", int(out_of_range.sum()),
        _examples(series, out_of_range),
    )

    bad = numeric.isna() | non_integer | out_of_range
    return numeric.mask(bad).round().astype("Int64")


def _clean_datetime(
    series: pd.Series, column: str, issues: list[QualityIssue]
) -> pd.Series:
    """Parse timestamps to UTC; unparseable values become NaT."""

    # ISO-8601 is the documented contract.  ``utc=True`` makes aware and
    # naive inputs comparable and avoids TypeError on subtraction.  A
    # DD/MM/YYYY value is rejected rather than guessed, because guessing could
    # silently swap day and month.
    parsed = pd.to_datetime(series, errors="coerce", format="ISO8601", utc=True)
    invalid = series.notna() & parsed.isna()
    _append_issue(
        issues, column, "invalid timestamp", int(invalid.sum()),
        _examples(series, invalid),
    )
    return parsed


def clean_tickets(
    frame: pd.DataFrame, rejected_rows: int = 0
) -> CleanResult:
    """Return a cleaned copy of ``frame`` and a quality report.

    The function never mutates ``frame``.  Rows are never removed here: a row
    with a missing value is still a ticket and its missingness may itself be
    informative.  Structurally malformed rows are excluded at the loader
    boundary and only their count is carried into the report.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")

    raw = frame.copy(deep=True)
    cleaned = frame.copy(deep=True)
    issues: list[QualityIssue] = []

    duplicate_rows = int(raw.duplicated().sum()) if len(raw) else 0

    for column in TEXT_COLUMNS:
        if column in cleaned.columns:
            text = _clean_text(cleaned[column])
            if column in TITLE_CASE_FIELDS:
                text = text.str.title()
            else:
                text = text
            cleaned[column] = text

    for column in LOWERCASE_FIELDS:
        if column in cleaned.columns:
            allowed = VALID_PRIORITIES if column == "priority" else VALID_STATUSES
            cleaned[column] = _clean_enum(cleaned[column], column, allowed, issues)

    if "ticket_id" in cleaned.columns:
        blank_ids = raw["ticket_id"].isna() | (
            raw["ticket_id"].astype("string").str.strip() == ""
        )
        _append_issue(
            issues, "ticket_id", "blank identifier", int(blank_ids.fillna(False).sum())
        )

    if "resolution_time_hours" in cleaned.columns:
        cleaned["resolution_time_hours"] = _clean_hours(
            _clean_text(raw["resolution_time_hours"]), "resolution_time_hours", issues
        )

    if "customer_rating" in cleaned.columns:
        cleaned["customer_rating"] = _clean_rating(
            _clean_text(raw["customer_rating"]), issues
        )

    for column in ("created_at", "resolved_at"):
        if column in cleaned.columns:
            cleaned[column] = _clean_datetime(
                _clean_text(raw[column]), column, issues
            )

    stated = pd.Series(np.nan, index=cleaned.index, dtype="float64")
    if "resolution_time_hours" in cleaned.columns:
        stated = cleaned["resolution_time_hours"].astype("float64")
    elif "resolution_hours" in cleaned.columns:
        stated = _clean_hours(raw["resolution_hours"], "resolution_hours", issues)

    derived = pd.Series(np.nan, index=cleaned.index, dtype="float64")
    if {"created_at", "resolved_at"}.issubset(cleaned.columns):
        delta = (
            cleaned["resolved_at"] - cleaned["created_at"]
        ) / pd.Timedelta(hours=1)
        delta = delta.astype("float64")
        negative = delta.notna() & (delta < 0)
        _append_issue(
            issues,
            "resolved_at",
            "resolved before created",
            int(negative.sum()),
        )
        derived = delta.mask(negative)

    cleaned["resolution_hours"] = stated.where(stated.notna(), derived)

    duplicate_ticket_ids = 0
    if "ticket_id" in cleaned.columns:
        ids = cleaned["ticket_id"].dropna()
        duplicate_ticket_ids = int(ids.duplicated().sum())

    quality = DataQualityReport(
        rows=len(cleaned),
        rejected_rows=int(rejected_rows),
        duplicate_rows=duplicate_rows,
        duplicate_ticket_ids=duplicate_ticket_ids,
        issues=tuple(issues),
    )
    return CleanResult(frame=cleaned, quality=quality)
