"""CLI behaviour: clear exit codes, no tracebacks, real files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


def run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def test_help_exits_zero(project_root) -> None:
    result = run(["-m", "ticket_eda", "--help"], project_root)
    assert result.returncode == 0
    assert "ticket CSV file" in result.stdout
    assert "Traceback" not in result.stderr


def test_cli_writes_outputs(project_root, day01_path, tmp_path) -> None:
    result = run(
        ["-m", "ticket_eda", str(day01_path), "--out", str(tmp_path)],
        project_root,
    )
    assert result.returncode == 0, result.stderr
    assert "Analysed 8 ticket(s)" in result.stdout
    assert "schema: day01" in result.stdout
    assert "rejected: 1" in result.stdout
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "figures" / "category_counts.png").exists()


def test_main_py_wrapper_works(project_root, day01_path, tmp_path) -> None:
    result = run(
        ["main.py", str(day01_path), "--out", str(tmp_path)],
        project_root,
    )
    assert result.returncode == 0, result.stderr
    assert "Analysed 8 ticket(s)" in result.stdout


def test_cli_quiet_mode(project_root, day01_path, tmp_path) -> None:
    result = run(
        ["-m", "ticket_eda", str(day01_path), "--out", str(tmp_path), "--quiet"],
        project_root,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == ""
    assert (tmp_path / "report.md").exists()


def test_cli_no_figures(project_root, day01_path, tmp_path) -> None:
    result = run(
        ["-m", "ticket_eda", str(day01_path), "--out", str(tmp_path), "--no-figures"],
        project_root,
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "figures").exists()
    assert "figures: 8" in result.stdout


def test_missing_file_is_a_clean_error(project_root, tmp_path) -> None:
    result = run(
        ["-m", "ticket_eda", str(tmp_path / "nope.csv"), "--out", str(tmp_path / "out")],
        project_root,
    )
    assert result.returncode == 1
    assert "file not found" in result.stderr
    assert "Traceback" not in result.stderr


def test_duplicate_header_is_a_clean_error(project_root, write_csv, tmp_path) -> None:
    path = write_csv("ticket_id,status, status\nT1,open,closed\n", name="broken.csv")
    result = run(
        ["-m", "ticket_eda", str(path), "--out", str(tmp_path / "out")],
        project_root,
    )
    assert result.returncode == 1
    assert "duplicate column name" in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_column_is_a_clean_error(project_root, write_csv, tmp_path) -> None:
    path = write_csv("ticket_id,priority\nT1,low\n", name="missing.csv")
    result = run(
        ["-m", "ticket_eda", str(path), "--out", str(tmp_path / "out")],
        project_root,
    )
    assert result.returncode == 1
    assert "missing required column" in result.stderr
    assert "Traceback" not in result.stderr


def test_version_flag(project_root) -> None:
    result = run(["-m", "ticket_eda", "--version"], project_root)
    assert result.returncode == 0
    assert "ticket-eda 0.1.0" in result.stdout
