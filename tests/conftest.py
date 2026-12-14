"""Shared fixtures for the Day 07 EDA test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ticket_eda import (  # noqa: E402
    TicketPlotter,
    clean_tickets,
    compute_statistics,
    load_tickets,
    profile_data,
)


@pytest.fixture(autouse=True)
def close_figures():
    """Keep the test process free of the 20-figure warning."""

    yield
    plt.close("all")


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def day01_path() -> Path:
    return ROOT / "data" / "day01_tickets.csv"


@pytest.fixture(scope="session")
def day02_path() -> Path:
    return ROOT / "data" / "tickets.csv"


@pytest.fixture
def loaded(day01_path: Path):
    return load_tickets(day01_path)


@pytest.fixture
def cleaned(loaded):
    return clean_tickets(loaded.frame, rejected_rows=len(loaded.rejected))


@pytest.fixture
def frame(cleaned) -> pd.DataFrame:
    return cleaned.frame


@pytest.fixture
def profile(frame: pd.DataFrame):
    return profile_data(frame)


@pytest.fixture
def stats(frame: pd.DataFrame):
    return compute_statistics(frame)


@pytest.fixture
def plots(frame: pd.DataFrame):
    plotter = TicketPlotter(frame)
    results = plotter.plot_all()
    yield results
    for result in results:
        plt.close(result.figure)


@pytest.fixture
def write_csv(tmp_path: Path):
    """Return a helper that writes CSV text and returns the path."""

    def _write(text: str, name: str = "tickets.csv") -> Path:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    return _write


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """A small raw frame with cleanable problems, independent of the samples."""

    return pd.DataFrame(
        {
            "ticket_id": ["A", "B", "C", "D", "E"],
            "category": ["billing", "BILLING", " technical ", "Account", "Billing"],
            "priority": ["High", "LOW", " medium ", "critical", "urgent"],
            "status": ["Resolved", "open", "closed", "resolved", "resolved"],
            "resolution_time_hours": ["5.5", "", "12", "2", "-1"],
            "customer_rating": ["4", "3", "", "9", "5"],
        }
    )
