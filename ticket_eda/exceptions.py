"""Errors raised by the ticket EDA package.

Every expected data problem has a named exception so the CLI can print a
short message instead of a traceback. All of them also inherit from
``ValueError`` (except the base class) so callers may treat bad input as a
value error if they prefer.
"""

from __future__ import annotations


class EdaError(Exception):
    """Base class for every expected error in this package."""


class MalformedCsvError(EdaError, ValueError):
    """The file cannot be read as a rectangular CSV table."""


class SchemaError(MalformedCsvError):
    """The header is readable but does not satisfy a supported schema."""

    def __init__(self, message: str, missing: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.missing = tuple(missing)


class EmptyDatasetError(EdaError, ValueError):
    """No usable ticket rows remain after structural checks."""
