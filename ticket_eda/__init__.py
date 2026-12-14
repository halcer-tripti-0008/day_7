"""Ticket EDA - Day 07 data visualisation and exploratory analysis.

Public API
----------
``load_tickets``   read a CSV into a raw frame, reporting rejected rows
``clean_tickets``  apply documented cleaning rules without imputation
``profile_data``   Task A profile: shape, dtypes, missingness, uniques, stats
``TicketPlotter``  Task B charts, each with title, labels and a caveat caption
``generate_findings`` Task C observations backed by evidence and caveats
``run_eda``        Task D end-to-end reproducible report
"""

from __future__ import annotations

from ._version import __version__
from .cleaning import CleanResult, DataQualityReport, QualityIssue, clean_tickets
from .exceptions import (
    EdaError,
    EmptyDatasetError,
    MalformedCsvError,
    SchemaError,
)
from .findings import Finding, generate_findings
from .loader import LoadResult, RejectedRow, load_tickets, read_tickets
from .plotting import PlotResult, TicketPlotter, close_all, save_all, save_plot
from .profile import (
    ColumnProfile,
    DataProfile,
    categorical_summary,
    numeric_summary,
    profile_data,
)
from .report import EDAReport, run_eda
from .statistics import DatasetStatistics, OutlierReport, compute_statistics, detect_outliers

__all__ = [
    "__version__",
    "EdaError",
    "MalformedCsvError",
    "SchemaError",
    "EmptyDatasetError",
    "load_tickets",
    "read_tickets",
    "LoadResult",
    "RejectedRow",
    "clean_tickets",
    "CleanResult",
    "DataQualityReport",
    "QualityIssue",
    "profile_data",
    "DataProfile",
    "ColumnProfile",
    "numeric_summary",
    "categorical_summary",
    "compute_statistics",
    "DatasetStatistics",
    "detect_outliers",
    "OutlierReport",
    "TicketPlotter",
    "PlotResult",
    "save_plot",
    "save_all",
    "close_all",
    "generate_findings",
    "Finding",
    "run_eda",
    "EDAReport",
]
