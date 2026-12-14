"""CSV loading: one file -> a raw :class:`pandas.DataFrame` plus rejected rows.

Responsibility boundary
-----------------------
This module only guarantees the *shape* of the table:

* one header row, normalised to lower case with ``_`` separators;
* every data row has exactly as many fields as the header;
* blank lines and a UTF-8 BOM are ignored;
* structurally bad records are returned, never silently shifted.

It does **not** convert numbers, parse dates, or decide that a value is
invalid.  That is :mod:`ticket_eda.cleaning`.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .exceptions import MalformedCsvError
from .schema import detect_schema, validate_header


@dataclass(frozen=True)
class RejectedRow:
    """A physical data row that could not be mapped onto the header."""

    line_number: int
    reason: str
    raw: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "line_number": self.line_number,
            "reason": self.reason,
            "raw": self.raw,
        }


@dataclass(frozen=True)
class LoadResult:
    """The raw table (all values as text) and everything that was excluded."""

    frame: pd.DataFrame
    schema: str
    columns: tuple[str, ...]
    rejected: tuple[RejectedRow, ...]
    source: Path
    line_numbers: tuple[int, ...] = ()

    @property
    def rows_loaded(self) -> int:
        """Number of data rows that had the correct number of fields."""

        return len(self.frame)

    @property
    def rows_rejected(self) -> int:
        """Number of structurally malformed data rows."""

        return len(self.rejected)

    @property
    def rows_read(self) -> int:
        """Every non-blank data row, accepted or rejected."""

        return self.rows_loaded + self.rows_rejected

    def to_dict(self) -> dict[str, object]:
        return {
            "source": str(self.source),
            "schema": self.schema,
            "columns": list(self.columns),
            "rows_loaded": self.rows_loaded,
            "rows_rejected": self.rows_rejected,
            "rejected": [row.to_dict() for row in self.rejected],
        }


def normalise_header(header: Iterable[str], source: str = "<data>") -> list[str]:
    """Normalise and validate a raw header row.

    Names are trimmed, lower-cased and internal whitespace is collapsed to an
    underscore (``" Ticket_ID "`` -> ``"ticket_id"``).  Empty and duplicate
    names are rejected because either would make a column ambiguous.
    """

    names: list[str] = []
    positions: dict[str, list[int]] = {}
    for position, raw_name in enumerate(header, start=1):
        name = " ".join(str(raw_name).strip().split()).lower().replace(" ", "_")
        if not name:
            raise MalformedCsvError(
                f"{source}: empty column name at position {position}"
            )
        names.append(name)
        positions.setdefault(name, []).append(position)

    duplicates = {name: where for name, where in positions.items() if len(where) > 1}
    if duplicates:
        details = ", ".join(
            f"'{name}' at columns {', '.join(str(p) for p in where)}"
            for name, where in sorted(duplicates.items())
        )
        raise MalformedCsvError(f"{source}: duplicate column name: {details}")

    return names


def _read_rows(path: Path) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """Read the file into a normalised header and numbered data rows."""

    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:  # pragma: no cover - rare, but explicit
        raise MalformedCsvError(f"{path.name}: file is not valid UTF-8 text") from exc

    if not text.strip():
        raise MalformedCsvError(f"{path.name}: empty CSV file")

    reader = csv.reader(io.StringIO(text), strict=True)
    raw_header: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []

    try:
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue
            if raw_header is None:
                raw_header = row
            else:
                rows.append((reader.line_num, row))
    except csv.Error as exc:
        raise MalformedCsvError(
            f"{path.name}: not valid CSV (check quotes): {exc}"
        ) from exc

    if raw_header is None:  # pragma: no cover - covered by the empty check
        raise MalformedCsvError(f"{path.name}: empty CSV file")

    return normalise_header(raw_header, path.name), rows


def read_tickets(path: str | Path) -> LoadResult:
    """Read ``path`` without converting any values.

    Raises
    ------
    FileNotFoundError
        When the file does not exist.
    MalformedCsvError
        For an empty file, broken quoting, an empty/duplicate header name, or
        a header that is not a rectangular CSV table.
    SchemaError
        When the normalised header lacks a required column.
    """

    source = Path(path)
    header, rows = _read_rows(source)
    schema = detect_schema(header)
    validate_header(header, schema, source.name)

    width = len(header)
    records: list[list[str]] = []
    line_numbers: list[int] = []
    rejected: list[RejectedRow] = []

    for line_number, row in rows:
        if len(row) != width:
            rejected.append(
                RejectedRow(
                    line_number=line_number,
                    reason=f"expected {width} fields, found {len(row)}",
                    raw=",".join(row),
                )
            )
            continue
        records.append(row)
        line_numbers.append(line_number)

    frame = pd.DataFrame(records, columns=header, dtype=object)
    return LoadResult(
        frame=frame,
        schema=schema,
        columns=tuple(header),
        rejected=tuple(rejected),
        source=source,
        line_numbers=tuple(line_numbers),
    )


# The name used by earlier days in the programme.  Kept as an alias so code
# that already speaks "load_tickets" can adopt Day 07 without edits.
load_tickets = read_tickets
