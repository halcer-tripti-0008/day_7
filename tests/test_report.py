"""Task D: end-to-end report, deterministic output and documented limitations."""

from __future__ import annotations

import json

import pytest

from ticket_eda import EmptyDatasetError, EDAReport, run_eda


def test_in_memory_report_contract(day01_path) -> None:
    report = run_eda(day01_path)
    assert isinstance(report, EDAReport)
    assert report.schema == "day01"
    assert report.loaded_rows == 9
    assert report.analysed_rows == 8
    assert report.rejected_rows == 1
    assert len(report.findings) >= 5
    assert len(report.plots) >= 4
    assert report.profile.rows == 8
    assert report.statistics.total_tickets == 8


def test_report_dict_is_json_serialisable(day01_path) -> None:
    payload = run_eda(day01_path).to_dict()
    encoded = json.dumps(payload)
    assert payload["rows"] == {"loaded": 9, "analysed": 8, "rejected": 1}
    assert payload["schema"] == "day01"
    assert len(payload["findings"]) >= 5
    assert '"total_tickets": 8' in encoded


def test_markdown_contains_every_required_section(day01_path) -> None:
    text = run_eda(day01_path).to_markdown()
    for heading in (
        "# Exploratory Data Analysis: Support Tickets",
        "## Scope",
        "## Data profile",
        "## Numeric summary",
        "## Findings",
        "## Figures",
        "## Data quality",
        "## Limitations",
        "## Reproduce",
    ):
        assert heading in text
    assert "Correlation is not causation" in text
    assert "python -m ticket_eda" in text


def test_markdown_lists_every_finding_and_figure(day01_path) -> None:
    report = run_eda(day01_path)
    text = report.to_markdown()
    for number, finding in enumerate(report.findings, start=1):
        assert f"### {number}. {finding.title}" in text
    for plot in report.plots:
        assert f"![{plot.name}](figures/{plot.name}.png)" in text
        assert plot.caption in text


def test_save_writes_all_artifacts(day01_path, tmp_path) -> None:
    report = run_eda(day01_path, output_dir=tmp_path)
    expected = {
        "report.md",
        "report.json",
        "profile.json",
        "statistics.json",
        "findings.json",
    }
    assert expected.issubset({path.name for path in tmp_path.iterdir()})
    figures = list((tmp_path / "figures").glob("*.png"))
    assert len(figures) == len(report.plots)
    assert all(path.stat().st_size > 1000 for path in figures)
    for name in ("report.json", "profile.json", "statistics.json", "findings.json"):
        json.loads((tmp_path / name).read_text(encoding="utf-8"))
    assert (tmp_path / "report.md").read_text(encoding="utf-8").startswith(
        "# Exploratory Data Analysis"
    )


def test_save_returns_paths(day01_path, tmp_path) -> None:
    report = run_eda(day01_path)
    paths = report.save(tmp_path)
    assert set(paths) == {
        "report",
        "report_json",
        "profile",
        "statistics",
        "findings",
    }
    for path in paths.values():
        assert path.exists()
        assert path.parent == tmp_path


def test_analysis_is_deterministic(day01_path) -> None:
    first = run_eda(day01_path).to_dict()
    second = run_eda(day01_path).to_dict()
    assert first == second


def test_two_runs_produce_identical_files(day01_path, tmp_path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    run_eda(day01_path, output_dir=first_dir)
    run_eda(day01_path, output_dir=second_dir)
    for name in ("report.md", "report.json", "profile.json", "statistics.json", "findings.json"):
        assert (first_dir / name).read_bytes() == (second_dir / name).read_bytes()
    first_figures = sorted((first_dir / "figures").glob("*.png"))
    second_figures = sorted((second_dir / "figures").glob("*.png"))
    assert [p.name for p in first_figures] == [p.name for p in second_figures]


def test_rerun_overwrites_the_same_outputs(day01_path, tmp_path) -> None:
    report = run_eda(day01_path, output_dir=tmp_path)
    before = (tmp_path / "report.json").read_bytes()
    report.save(tmp_path)
    assert (tmp_path / "report.json").read_bytes() == before


def test_no_figures_mode(day01_path, tmp_path) -> None:
    report = run_eda(day01_path, output_dir=tmp_path, include_figures=False)
    assert not (tmp_path / "figures").exists()
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "![category_counts]" not in text
    assert "## Figures" in text
    assert report.to_markdown(include_figures=False) == text


def test_limitations_cover_the_acceptance_criteria(day01_path) -> None:
    limitations = " ".join(run_eda(day01_path).limitations())
    assert "Sample size" in limitations
    assert "not imputed" in limitations
    assert "malformed" in limitations
    assert "snapshot" in limitations
    assert "Correlation is not causation" in limitations
    assert "may not represent" in limitations


def test_empty_data_file_raises(write_csv) -> None:
    path = write_csv("ticket_id,category,priority,status\n")
    with pytest.raises(EmptyDatasetError, match="no usable ticket rows"):
        run_eda(path)


def test_all_rows_rejected_raises(write_csv) -> None:
    path = write_csv(
        "ticket_id,category,priority,status\n"
        "T1,Billing,low,open,EXTRA\n"
        "T2,Billing,low,open,EXTRA\n"
    )
    with pytest.raises(EmptyDatasetError):
        run_eda(path)


def test_day02_end_to_end(day02_path) -> None:
    report = run_eda(day02_path)
    assert report.schema == "day02"
    assert report.analysed_rows == 11
    assert report.statistics.resolution_count == 4
    assert len(report.findings) >= 5
    text = report.to_markdown()
    assert "customer_rating" in text
    assert "No ticket has a valid customer rating" in " ".join(
        finding.statement for finding in report.findings
    )


def test_report_source_is_recorded(day01_path) -> None:
    report = run_eda(day01_path)
    assert report.source == day01_path
    assert str(day01_path) in report.to_dict()["source"]
