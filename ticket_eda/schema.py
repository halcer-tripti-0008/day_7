"""Supported CSV contracts and the values that are considered valid.

The Day 01 file and the Day 02 file share most column names.  The schema is
detected from the header instead of being configured by the caller, so the
same command can analyse both datasets.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .exceptions import SchemaError

# Canonical values used by the rest of the analysis.
VALID_PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "urgent")
VALID_STATUSES: tuple[str, ...] = ("open", "in_progress", "resolved", "closed")
FINAL_STATUSES: frozenset[str] = frozenset({"resolved", "closed"})
OPEN_STATUSES: frozenset[str] = frozenset({"open", "in_progress"})

# Minimal columns required for an analysis to be meaningful.  Other known
# columns are optional so a reduced export can still be explored.
REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "day01": ("ticket_id", "category", "priority", "status"),
    "day02": ("ticket_id", "priority", "status", "created_at"),
    "generic": ("ticket_id", "priority", "status"),
}

# Column aliases are deliberately not guessed: silently accepting a renamed
# column could analyse the wrong field.  The canonical names are documented.
DAY01_COLUMNS: tuple[str, ...] = (
    "ticket_id",
    "category",
    "priority",
    "description",
    "resolution_time_hours",
    "customer_rating",
    "status",
)
DAY02_COLUMNS: tuple[str, ...] = (
    "ticket_id",
    "customer",
    "subject",
    "category",
    "priority",
    "status",
    "created_at",
    "resolved_at",
)


def detect_schema(columns: Iterable[str]) -> str:
    """Return the schema name implied by a normalised header.

    ``day02`` is chosen when a ``created_at`` column exists, because that file
    can compute resolution time from timestamps.  ``day01`` is chosen for the
    seven-column contract.  A reduced table with at least the three core
    columns falls back to ``generic``.
    """

    cols = {str(c) for c in columns}
    if "created_at" in cols:
        return "day02"
    if "category" in cols and "resolution_time_hours" in cols:
        return "day01"
    if "category" in cols:
        return "day01"
    if {"ticket_id", "priority", "status"}.issubset(cols):
        return "generic"
    return "generic"


def required_columns(schema: str) -> tuple[str, ...]:
    """Return the required columns for ``schema``."""

    try:
        return REQUIRED_COLUMNS[schema]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(f"unknown schema: {schema!r}") from exc


def missing_columns(columns: Iterable[str], schema: str) -> tuple[str, ...]:
    """Return required columns that are absent from ``columns``."""

    present = {str(c) for c in columns}
    return tuple(c for c in required_columns(schema) if c not in present)


def validate_header(columns: Sequence[str], schema: str, source: str = "<data>") -> None:
    """Raise :class:`SchemaError` if a required column is missing."""

    missing = missing_columns(columns, schema)
    if missing:
        raise SchemaError(
            f"{source}: missing required column(s) for {schema} schema: "
            + ", ".join(missing),
            missing=missing,
        )
