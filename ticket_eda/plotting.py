"""Task B - readable charts with titles, axis labels and honest captions.

Design choices
--------------
* A chart is a :class:`PlotResult` carrying the figure, title, caption and
  (once saved) a path.  Tests can inspect the figure without a display.
* The matplotlib backend is forced to ``Agg`` so the same code runs on a
  headless CI machine, in WSL, and on Windows.
* Count axes use integer locators: a ticket count is never plotted with
  fractional ticks.
* Every caption states the sample size and one reading caveat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from .schema import VALID_PRIORITIES, VALID_STATUSES  # noqa: E402

BLUE = "#4C72B0"
RED = "#C44E52"
GREEN = "#55A868"
GREY = "#6B7280"


@dataclass
class PlotResult:
    """A rendered chart plus the words that explain how to read it."""

    name: str
    title: str
    caption: str
    figure: Figure
    path: Path | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "title": self.title,
            "caption": self.caption,
            # Store a location-independent path so two runs into different
            # output directories produce byte-identical JSON.
            "path": f"figures/{Path(self.path).name}" if self.path else None,
        }


def _new_figure(figsize: tuple[float, float] = (8, 5)) -> tuple[Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    return fig, ax


def _finish(
    figure: Figure,
    ax: plt.Axes,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    integer_x: bool = False,
    integer_y: bool = False,
    legend: bool = False,
) -> None:
    """Apply the readability rules that every chart must satisfy."""

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if integer_x:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if integer_y:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=9)


def _fallback(ax: plt.Axes, message: str) -> None:
    """Draw a readable empty state instead of an axis with no labels."""

    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        color=GREY,
        wrap=True,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _caption(parts: str) -> str:
    return parts


class TicketPlotter:
    """Create the Day 07 chart set from a cleaned ticket frame."""

    def __init__(self, frame: pd.DataFrame) -> None:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        self.frame = frame

    # ------------------------------------------------------------------ counts
    def category_counts(self) -> PlotResult:
        """Bar chart: tickets per category, ordered by count."""

        figure, ax = _new_figure()
        title = "Ticket count by category"
        if "category" not in self.frame.columns:
            _fallback(ax, "Category is not available in this dataset.")
            _finish(figure, ax, title=title, xlabel="Category", ylabel="Number of tickets", integer_y=True)
            return PlotResult(
                "category_counts",
                title,
                _caption("No category column is available, so no category comparison is made."),
                figure,
            )

        data = self.frame["category"].dropna().astype(str)
        counts = data.value_counts()
        if counts.empty:
            _fallback(ax, "No category values are recorded.")
        else:
            order = counts.index.tolist()
            sns.countplot(data=self.frame, x="category", order=order, color=BLUE, ax=ax)
            ax.tick_params(axis="x", rotation=20)
            for patch, value in zip(ax.patches, counts.reindex(order).fillna(0).astype(int)):
                ax.annotate(
                    str(value),
                    (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        n = int(counts.sum())
        top = counts.index[0] if not counts.empty else "n/a"
        top_count = int(counts.iloc[0]) if not counts.empty else 0
        caption = (
            f"Bar chart of ticket counts per category (n={n} tickets with a category). "
            f"The largest bar is {top} with {top_count} tickets. At this sample size "
            "a one-ticket difference should not be read as a real ranking."
        )
        _finish(figure, ax, title=title, xlabel="Category", ylabel="Number of tickets", integer_y=True)
        return PlotResult("category_counts", title, caption, figure)

    def priority_counts(self) -> PlotResult:
        """Horizontal bar chart: tickets per priority."""

        figure, ax = _new_figure()
        title = "Ticket count by priority"
        if "priority" not in self.frame.columns:
            _fallback(ax, "Priority is not available in this dataset.")
            _finish(figure, ax, title=title, xlabel="Number of tickets", ylabel="Priority", integer_x=True)
            return PlotResult(
                "priority_counts",
                title,
                _caption("No priority column is available, so no priority comparison is made."),
                figure,
            )

        data = self.frame["priority"].dropna().astype(str)
        counts = data.value_counts()
        order = [value for value in VALID_PRIORITIES if value in counts.index]
        counts = counts.reindex(order).dropna()
        if counts.empty:
            _fallback(ax, "No valid priority values are recorded.")
            caption = "No valid priority values are available after cleaning."
        else:
            positions = np.arange(len(counts))
            ax.barh(positions, counts.to_numpy(), color=BLUE)
            ax.set_yticks(positions, counts.index.tolist())
            ax.invert_yaxis()
            for y, value in zip(positions, counts.to_numpy()):
                ax.annotate(
                    str(int(value)),
                    (value, y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                )
            total = int(counts.sum())
            low_medium = int(counts.get("low", 0) + counts.get("medium", 0))
            caption = (
                f"Bar chart of ticket counts per recorded priority (n={total} tickets "
                f"with a valid priority). Low or medium priority accounts for "
                f"{low_medium} of {total}. Priority is a label applied by staff, not an "
                "independent measure of business impact."
            )
        _finish(
            figure,
            ax,
            title=title,
            xlabel="Number of tickets",
            ylabel="Priority",
            integer_x=True,
        )
        return PlotResult("priority_counts", title, caption, figure)

    def status_counts(self) -> PlotResult:
        """Bar chart: tickets per status."""

        figure, ax = _new_figure()
        title = "Ticket count by status"
        if "status" not in self.frame.columns:
            _fallback(ax, "Status is not available in this dataset.")
            _finish(figure, ax, title=title, xlabel="Status", ylabel="Number of tickets", integer_y=True)
            return PlotResult(
                "status_counts",
                title,
                _caption("No status column is available, so no status comparison is made."),
                figure,
            )

        data = self.frame["status"].dropna().astype(str)
        counts = data.value_counts()
        order = [value for value in VALID_STATUSES if value in counts.index]
        counts = counts.reindex(order).dropna()
        if counts.empty:
            _fallback(ax, "No valid status values are recorded.")
            caption = "No valid status values are available after cleaning."
        else:
            sns.countplot(data=self.frame, x="status", order=counts.index.tolist(), color=BLUE, ax=ax)
            ax.tick_params(axis="x", rotation=15)
            for patch, value in zip(ax.patches, counts.to_numpy()):
                ax.annotate(
                    str(int(value)),
                    (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            final = int(counts.get("resolved", 0) + counts.get("closed", 0))
            caption = (
                f"Bar chart of ticket counts per status (n={int(counts.sum())} tickets "
                f"with a valid status). {final} tickets are resolved or closed. "
                "This is a snapshot, not a trend over time."
            )
        _finish(figure, ax, title=title, xlabel="Status", ylabel="Number of tickets", integer_y=True)
        return PlotResult("status_counts", title, caption, figure)

    # ------------------------------------------------------------- distributions
    def resolution_histogram(self) -> PlotResult:
        """Histogram of resolution time with the median marked."""

        figure, ax = _new_figure()
        title = "Distribution of resolution time"
        xlabel = "Resolution time (hours)"
        ylabel = "Number of tickets"

        values = (
            self.frame["resolution_hours"].dropna().astype("float64")
            if "resolution_hours" in self.frame.columns
            else pd.Series(dtype="float64")
        )
        if values.empty:
            _fallback(ax, "No resolution times are available.")
            caption = "No resolution times are available, so the distribution cannot be shown."
        else:
            n = int(values.size)
            bins = max(5, min(20, int(np.ceil(np.sqrt(n))) + 3))
            ax.hist(values, bins=bins, color=BLUE, edgecolor="white", rwidth=0.9)
            median = float(values.median())
            ax.axvline(
                median,
                color=RED,
                linestyle="--",
                linewidth=2,
                label=f"Median {median:.1f} h",
            )
            maximum = float(values.max())
            ax.annotate(
                f"max {maximum:.1f} h",
                (maximum, ax.get_ylim()[1] * 0.92),
                ha="right",
                va="top",
                fontsize=9,
                color=GREY,
            )
            caption = (
                f"Histogram of resolution time for n={n} tickets with a value; the "
                f"dashed line is the median ({median:.2f} h) and the longest value is "
                f"{maximum:.2f} h. The distribution is right-skewed, so the mean is "
                "sensitive to a few long tickets and the linear hours scale compresses "
                "short resolutions."
            )

        _finish(
            figure,
            ax,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            integer_y=True,
            legend=True,
        )
        return PlotResult("resolution_histogram", title, caption, figure)

    def resolution_by_category_box(self) -> PlotResult:
        """Box plot plus points: resolution time by category."""

        figure, ax = _new_figure()
        title = "Resolution time by category"
        xlabel = "Category"
        ylabel = "Resolution time (hours)"

        if not {"category", "resolution_hours"}.issubset(self.frame.columns):
            _fallback(ax, "Category or resolution time is not available.")
            caption = "The category-by-resolution view needs both a category and a resolution time."
        else:
            data = self.frame[["category", "resolution_hours"]].dropna()
            if data.empty:
                _fallback(ax, "No category has a recorded resolution time.")
                caption = "No category group has a recorded resolution time."
            else:
                order = data["category"].value_counts().index.tolist()
                sns.boxplot(
                    data=data,
                    x="category",
                    y="resolution_hours",
                    order=order,
                    color="#8DA0CB",
                    width=0.5,
                    fliersize=4,
                    ax=ax,
                )
                # jitter=0 keeps the image reproducible run to run.
                sns.stripplot(
                    data=data,
                    x="category",
                    y="resolution_hours",
                    order=order,
                    color="#222222",
                    size=4,
                    jitter=0,
                    alpha=0.65,
                    ax=ax,
                )
                ax.tick_params(axis="x", rotation=15)
                sizes = data.groupby("category")["resolution_hours"].count().to_dict()
                size_text = ", ".join(
                    f"{name}={int(sizes[name])}" for name in order
                )
                caption = (
                    f"Box plot with every ticket overlaid (n={len(data)} resolved "
                    f"tickets). Group sizes: {size_text}. With one to four values per "
                    "group the box is only a rough visual summary; points are shown so "
                    "no one reads a box as a precise distribution."
                )

        _finish(
            figure,
            ax,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            integer_y=False,
        )
        return PlotResult("resolution_by_category_box", title, caption, figure)

    def rating_vs_resolution_scatter(self) -> PlotResult:
        """Scatter plot: rating against resolution time, with no causal reading."""

        figure, ax = _new_figure()
        title = "Customer rating vs resolution time (association)"
        xlabel = "Resolution time (hours)"
        ylabel = "Customer rating (1-5)"

        if not {"customer_rating", "resolution_hours"}.issubset(self.frame.columns):
            _fallback(ax, "Rating or resolution time is not available.")
            caption = "The rating-versus-resolution view needs both fields."
        else:
            data = self.frame[["resolution_hours", "customer_rating"]].dropna()
            if data.empty:
                _fallback(ax, "No ticket has both a rating and a resolution time.")
                caption = "No ticket has both a rating and a resolution time."
            else:
                ax.scatter(
                    data["resolution_hours"],
                    data["customer_rating"],
                    color=BLUE,
                    edgecolor="white",
                    s=45,
                    alpha=0.9,
                )
                n = len(data)
                if n >= 3:
                    corr = float(
                        data["resolution_hours"].corr(data["customer_rating"])
                    )
                    ax.text(
                        0.98,
                        0.98,
                        f"n={n}; Pearson r={corr:.2f}",
                        transform=ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=9,
                        color=GREY,
                    )
                else:
                    ax.text(
                        0.98,
                        0.98,
                        f"n={n} (too few for a correlation)",
                        transform=ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=9,
                        color=GREY,
                    )
                caption = (
                    f"Scatter plot of the {len(data)} tickets that have both a rating "
                    "and a resolution time. Each dot is one ticket. A visible pattern "
                    "is an association in this sample only; it is not evidence that "
                    "changing resolution time would change a customer's rating."
                )

        _finish(
            figure,
            ax,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            integer_y=True,
        )
        return PlotResult("rating_vs_resolution_scatter", title, caption, figure)

    # --------------------------------------------------------------- data quality
    def missingness_matrix(self) -> PlotResult:
        """Heatmap of present/missing cells by row and column."""

        figure, ax = _new_figure((8, 5.5))
        title = "Missing value map by ticket and column"
        xlabel = "Column"
        ylabel = "Ticket row (dataset order)"

        if self.frame.empty or self.frame.shape[1] == 0:
            _fallback(ax, "There are no rows or columns to display.")
            caption = "The frame is empty, so there is no missingness pattern to show."
        else:
            matrix = self.frame.isna().astype(int)
            sns.heatmap(
                matrix,
                ax=ax,
                cmap="Blues",
                vmin=0,
                vmax=1,
                linewidths=0.3,
                linecolor="white",
                cbar_kws={"label": "Missing (1) / present (0)"},
                xticklabels=[str(column) for column in self.frame.columns],
                yticklabels=list(range(1, len(self.frame) + 1))
                if len(self.frame) <= 25
                else False,
            )
            ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
            total_missing = int(matrix.to_numpy().sum())
            cells = int(matrix.size)
            caption = (
                f"Missingness map for {len(self.frame)} rows and {self.frame.shape[1]} "
                f"columns: {total_missing} of {cells} cells are missing. Dark cells "
                "are missing values; they are retained and not imputed. A blank "
                "resolution field can reflect an open ticket rather than a recording "
                "error, so missingness may contain workflow information."
            )

        _finish(figure, ax, title=title, xlabel=xlabel, ylabel=ylabel)
        return PlotResult("missingness_matrix", title, caption, figure)

    def correlation_heatmap(self) -> PlotResult:
        """Pearson correlation heatmap for the numeric fields."""

        figure, ax = _new_figure((7, 5.5))
        title = "Correlation between numeric fields"
        xlabel = "Numeric field"
        ylabel = "Numeric field"

        numeric = self.frame.select_dtypes(include="number")
        if "resolution_time_hours" in numeric.columns and "resolution_hours" in numeric.columns:
            numeric = numeric.drop(columns=["resolution_time_hours"])
        numeric = numeric.loc[:, numeric.notna().any()]

        if numeric.shape[1] < 2:
            _fallback(ax, "Fewer than two numeric fields have values.")
            caption = (
                "A correlation view needs at least two numeric fields with values; "
                "this dataset does not provide them."
            )
        else:
            corr = numeric.corr(numeric_only=True)
            sns.heatmap(
                corr,
                ax=ax,
                annot=True,
                fmt=".2f",
                cmap="vlag",
                vmin=-1,
                vmax=1,
                center=0,
                square=True,
                cbar_kws={"label": "Pearson r"},
            )
            pairs = sum(
                1
                for i in range(len(corr.columns))
                for j in range(i + 1, len(corr.columns))
                if pd.notna(corr.iloc[i, j])
            )
            pair_word = "pair" if pairs == 1 else "pairs"
            caption = (
                f"Pearson correlation for pairwise-complete observations across "
                f"{numeric.shape[1]} numeric fields ({pairs} field {pair_word}). Values "
                "near +1 or -1 indicate a linear association; with few complete "
                "pairs the estimate is unstable, and association is not evidence "
                "that changing one field would change another."
            )

        _finish(figure, ax, title=title, xlabel=xlabel, ylabel=ylabel)
        return PlotResult("correlation_heatmap", title, caption, figure)

    # -------------------------------------------------------------------- batch
    def plot_all(self, output_dir: str | Path | None = None) -> tuple[PlotResult, ...]:
        """Return the default chart set in a fixed, reproducible order.

        When ``output_dir`` is given, every chart is also written under
        ``output_dir/figures``.  Passing no directory keeps the whole analysis
        in memory, which is what the unit tests use.
        """

        results: list[PlotResult] = []
        if "category" in self.frame.columns:
            results.append(self.category_counts())
        if "priority" in self.frame.columns:
            results.append(self.priority_counts())
        if "status" in self.frame.columns:
            results.append(self.status_counts())

        results.append(self.resolution_histogram())

        if {"category", "resolution_hours"}.issubset(self.frame.columns):
            results.append(self.resolution_by_category_box())
        if {"customer_rating", "resolution_hours"}.issubset(self.frame.columns):
            results.append(self.rating_vs_resolution_scatter())

        results.append(self.missingness_matrix())
        results.append(self.correlation_heatmap())
        if output_dir is not None:
            save_all(tuple(results), output_dir)
        return tuple(results)


def save_plot(result: PlotResult, output_dir: str | Path) -> Path:
    """Save one chart under ``output_dir/figures`` and remember its path."""

    directory = Path(output_dir) / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{result.name}.png"
    result.figure.savefig(path, dpi=150, bbox_inches="tight")
    result.path = path
    return path


def save_all(results: tuple[PlotResult, ...], output_dir: str | Path) -> tuple[Path, ...]:
    """Save every chart and return the written paths."""

    return tuple(save_plot(result, output_dir) for result in results)


def close_all(results: tuple[PlotResult, ...]) -> None:
    """Release figure memory once a caller no longer needs the images."""

    for result in results:
        plt.close(result.figure)
