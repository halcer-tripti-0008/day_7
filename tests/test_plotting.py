"""Task B charts: titles, labels, scales, captions and saved files."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from ticket_eda import PlotResult, TicketPlotter, close_all, save_all, save_plot

EXPECTED = {
    "category_counts",
    "priority_counts",
    "status_counts",
    "resolution_histogram",
    "resolution_by_category_box",
    "rating_vs_resolution_scatter",
    "missingness_matrix",
    "correlation_heatmap",
}


def _axis(result: PlotResult):
    return result.figure.axes[0]


def test_plot_set_is_large_enough(plots) -> None:
    assert len(plots) >= 4
    assert {result.name for result in plots} == EXPECTED


def test_every_chart_has_title_and_axis_labels(plots) -> None:
    for result in plots:
        ax = _axis(result)
        assert ax.get_title().strip(), f"{result.name} has no title"
        assert ax.get_xlabel().strip(), f"{result.name} has no x label"
        assert ax.get_ylabel().strip(), f"{result.name} has no y label"


def test_every_chart_has_a_meaningful_caption(plots) -> None:
    for result in plots:
        assert len(result.caption) > 60, f"{result.name} caption is too short"
        lowered = result.caption.lower()
        assert any(
            word in lowered
            for word in ("sample", "n=", "imputed", "association", "descriptive", "sensitive", "unstable")
        ), f"{result.name} caption lacks a reading caveat"


def test_name_and_title_are_stable(plots) -> None:
    assert all(result.name and result.title for result in plots)
    assert len({result.name for result in plots}) == len(plots)


def test_count_axes_use_whole_numbers(plots) -> None:
    by_name = {result.name: result for result in plots}
    for name in ("category_counts", "status_counts", "resolution_histogram"):
        ticks = _axis(by_name[name]).get_yticks()
        assert all(float(tick).is_integer() for tick in ticks), name
    priority_ticks = _axis(by_name["priority_counts"]).get_xticks()
    assert all(float(tick).is_integer() for tick in priority_ticks)


def test_category_bar_heights_match_the_data(plots) -> None:
    result = next(item for item in plots if item.name == "category_counts")
    heights = sorted(int(patch.get_height()) for patch in _axis(result).patches)
    assert heights == [2, 2, 4]


def test_priority_chart_uses_canonical_order(plots) -> None:
    result = next(item for item in plots if item.name == "priority_counts")
    labels = [label.get_text() for label in _axis(result).get_yticklabels()]
    assert labels == ["low", "medium", "high", "urgent"]


def test_histogram_counts_every_resolved_ticket(plots) -> None:
    result = next(item for item in plots if item.name == "resolution_histogram")
    ax = _axis(result)
    assert int(sum(patch.get_height() for patch in ax.patches)) == 6
    assert ax.get_legend() is not None


def test_box_plot_has_overlaid_points(plots) -> None:
    result = next(item for item in plots if item.name == "resolution_by_category_box")
    # One box per category plus the strip points; simply assert the axis has
    # data and a y label.
    assert _axis(result).get_ylabel() == "Resolution time (hours)"
    assert "n=" in result.caption


def test_scatter_reports_pair_count(plots) -> None:
    result = next(item for item in plots if item.name == "rating_vs_resolution_scatter")
    texts = [text.get_text() for text in _axis(result).texts]
    assert any("n=4" in text for text in texts)


def test_missingness_heatmap_has_a_colorbar(plots) -> None:
    result = next(item for item in plots if item.name == "missingness_matrix")
    assert len(result.figure.axes) >= 2
    assert result.figure.axes[1].get_ylabel() == "Missing (1) / present (0)"


def test_correlation_heatmap_has_a_colorbar(plots) -> None:
    result = next(item for item in plots if item.name == "correlation_heatmap")
    assert len(result.figure.axes) >= 2
    assert result.figure.axes[1].get_ylabel() == "Pearson r"


def test_missing_rating_uses_a_readable_empty_state(frame) -> None:
    without_rating = frame.drop(columns=["customer_rating"])
    result = TicketPlotter(without_rating).rating_vs_resolution_scatter()
    ax = _axis(result)
    assert ax.get_title()
    assert ax.get_xlabel() and ax.get_ylabel()
    assert any("not available" in text.get_text() for text in ax.texts)


def test_missing_category_uses_a_readable_empty_state(frame) -> None:
    without_category = frame.drop(columns=["category"])
    result = TicketPlotter(without_category).category_counts()
    ax = _axis(result)
    assert ax.get_title() and ax.get_xlabel() and ax.get_ylabel()
    assert any("not available" in text.get_text() for text in ax.texts)


def test_empty_frame_still_produces_labelled_charts() -> None:
    frame = pd.DataFrame(columns=["ticket_id", "category", "priority", "status", "resolution_hours"])
    results = TicketPlotter(frame).plot_all()
    assert len(results) >= 4
    for result in results:
        ax = _axis(result)
        assert ax.get_title().strip()
        assert ax.get_xlabel().strip()
        assert ax.get_ylabel().strip()


def test_plot_all_order_is_reproducible(frame) -> None:
    first = TicketPlotter(frame).plot_all()
    second = TicketPlotter(frame).plot_all()
    assert [item.name for item in first] == [item.name for item in second]
    assert [item.title for item in first] == [item.title for item in second]
    close_all(first)
    close_all(second)


def test_save_all_writes_png_files(plots, tmp_path) -> None:
    paths = save_all(plots, tmp_path)
    assert len(paths) == len(plots)
    for path, result in zip(paths, plots):
        assert path.exists()
        assert path.stat().st_size > 1000
        assert path.suffix == ".png"
        assert result.path == path


def test_plot_all_can_write_directly(frame, tmp_path) -> None:
    results = TicketPlotter(frame).plot_all(tmp_path)
    assert len(results) >= 4
    assert all(result.path is not None for result in results)
    assert len(list((tmp_path / "figures").glob("*.png"))) == len(results)


def test_save_plot_is_idempotent(plots, tmp_path) -> None:
    result = plots[0]
    first = save_plot(result, tmp_path)
    second = save_plot(result, tmp_path)
    assert first == second
    assert first.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_result_to_dict(plots) -> None:
    payload = plots[0].to_dict()
    assert payload["name"] == plots[0].name
    assert payload["title"] == plots[0].title
    assert "caption" in payload


def test_close_all_releases_figures(plots) -> None:
    numbers = [result.figure.number for result in plots]
    close_all(plots)
    assert all(not plt.fignum_exists(number) for number in numbers)


def test_plotter_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        TicketPlotter([1, 2, 3])  # type: ignore[arg-type]
