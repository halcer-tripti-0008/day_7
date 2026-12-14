"""Command line entry point for the ticket EDA report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ._version import __version__
from .exceptions import EdaError
from .report import run_eda

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "data" / "day01_tickets.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ticket-eda",
        description=(
            "Create a reproducible exploratory data analysis report for a ticket CSV. "
            "Supports the Day 01 seven-column file and the Day 02 timestamped file."
        ),
    )
    parser.add_argument(
        "data",
        nargs="?",
        type=Path,
        default=DEFAULT_DATA,
        help=f"ticket CSV file (default: {DEFAULT_DATA})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"directory for report.md, JSON and figures (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="write the Markdown/JSON report without PNG figures",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="only print errors",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ticket-eda {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report = run_eda(
            args.data,
            output_dir=args.out,
            include_figures=not args.no_figures,
        )
    except FileNotFoundError:
        print(f"error: file not found: {args.data}", file=sys.stderr)
        return 1
    except EdaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(
            f"Analysed {report.analysed_rows} ticket(s) from {args.data} "
            f"(schema: {report.schema})."
        )
        print(
            f"Rows loaded: {report.loaded_rows}; rejected: {report.rejected_rows}; "
            f"findings: {len(report.findings)}; figures: {len(report.plots)}."
        )
        print(f"Report written to {args.out / 'report.md'}.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
