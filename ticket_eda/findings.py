"""Task C - evidence-backed observations with explicit caveats.

Rules followed by every finding
-------------------------------
* It names the statistic or chart it comes from.
* It states a sample size when one is relevant.
* It describes co-occurrence, never a causal mechanism.
* It carries a caveat about the data or the reading.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cleaning import DataQualityReport
from .profile import DataProfile
from .statistics import DatasetStatistics

BANNED_CAUSAL_PHRASES: tuple[str, ...] = (
    "because",
    "caused by",
    "causes",
    "causing",
    "leads to",
    "led to",
    "due to",
    "drives",
    "results in",
    "proves",
    "proven",
    "therefore",
)


def _pct(part: float, whole: float) -> str:
    if not whole:
        return "0%"
    return f"{100 * part / whole:.0f}%"


def _hours(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f} h"


def _number(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


@dataclass(frozen=True)
class Finding:
    """One observation, its evidence, a chart reference and a caveat."""

    title: str
    statement: str
    evidence: str
    chart: str | None
    caveat: str

    def to_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "statement": self.statement,
            "evidence": self.evidence,
            "chart": self.chart,
            "caveat": self.caveat,
        }

    def to_markdown(self, number: int | None = None) -> str:
        heading = f"{number}. " if number is not None else ""
        chart = f"`{self.chart}`" if self.chart else "none"
        return (
            f"### {heading}{self.title}\n\n"
            f"**Observation.** {self.statement}\n\n"
            f"**Evidence.** {self.evidence}\n\n"
            f"**Chart.** {chart}\n\n"
            f"**Caveat.** {self.caveat}\n"
        )


def _category_finding(stats: DatasetStatistics) -> Finding:
    if not stats.category_counts:
        return Finding(
            "Category is unavailable",
            "No ticket in the analysed frame has a recorded category, so category comparisons are not possible.",
            f"category_counts is empty across {stats.total_tickets} tickets.",
            "missingness_matrix",
            "A missing category column is a limitation of this export, not evidence that categories are irrelevant.",
        )

    items = sorted(stats.category_counts.items(), key=lambda item: (-item[1], item[0]))
    top_name, top_count = items[0]
    total = sum(stats.category_counts.values())
    statement = (
        f"{top_name} is the largest category with {top_count} of {total} categorised "
        f"tickets ({_pct(top_count, total)})."
    )
    if len(items) > 1:
        second_name, second_count = items[1]
        statement += (
            f" {second_name} is next with {second_count} tickets "
            f"({_pct(second_count, total)})."
        )
    evidence = (
        "Category counts: "
        + ", ".join(f"{name}={count}" for name, count in items)
        + f" (n={total} tickets with a category)."
    )
    return Finding(
        "Ticket volume is concentrated in a few categories",
        statement,
        evidence,
        "category_counts",
        "The sample is small; a one-ticket difference is within ordinary sampling variation and the dataset may not represent all time periods.",
    )


def _priority_finding(stats: DatasetStatistics) -> Finding:
    total = sum(stats.priority_counts.values())
    if not total:
        return Finding(
            "Priority is unavailable",
            "No ticket has a valid priority value, so the priority mix cannot be described.",
            f"priority_counts is empty across {stats.total_tickets} tickets.",
            "missingness_matrix",
            "Invalid priority values were treated as missing rather than imputed.",
        )

    low_medium = stats.priority_counts.get("low", 0) + stats.priority_counts.get("medium", 0)
    urgent = stats.priority_counts.get("urgent", 0)
    statement = (
        f"Low or medium priority accounts for {low_medium} of {total} tickets with a "
        f"valid priority ({_pct(low_medium, total)}); {urgent} "
        f"{'is' if urgent == 1 else 'are'} urgent ({_pct(urgent, total)})."
    )
    evidence = (
        "Priority counts: "
        + ", ".join(
            f"{name}={stats.priority_counts[name]}"
            for name in ("low", "medium", "high", "urgent")
            if name in stats.priority_counts
        )
        + f" (n={total})."
    )
    return Finding(
        "Low and medium priorities dominate the queue",
        statement,
        evidence,
        "priority_counts",
        "Priority is a staff-applied label rather than an independent measure of business impact, and invalid labels were excluded as missing.",
    )


def _status_finding(stats: DatasetStatistics) -> Finding:
    total = sum(stats.status_counts.values())
    if not total:
        return Finding(
            "Status is unavailable",
            "No ticket has a valid status value, so completion cannot be summarised.",
            f"status_counts is empty across {stats.total_tickets} tickets.",
            "missingness_matrix",
            "A missing status may reflect a partial export rather than unfinished work.",
        )

    final = stats.status_counts.get("resolved", 0) + stats.status_counts.get("closed", 0)
    open_count = stats.status_counts.get("open", 0) + stats.status_counts.get("in_progress", 0)
    statement = (
        f"{final} of {total} tickets with a valid status are resolved or closed "
        f"({_pct(final, total)}), while {open_count} are open or in progress "
        f"({_pct(open_count, total)})."
    )
    evidence = (
        "Status counts: "
        + ", ".join(f"{name}={count}" for name, count in stats.status_counts.items())
        + f" (n={total})."
    )
    return Finding(
        "Most recorded tickets are finished",
        statement,
        evidence,
        "status_counts",
        "Status is a snapshot at extraction time; a single file cannot show whether the queue is improving or worsening.",
    )


def _resolution_finding(stats: DatasetStatistics) -> Finding:
    if stats.resolution_count == 0:
        return Finding(
            "Resolution time is unavailable",
            "No ticket has a usable resolution time, so the duration distribution cannot be described.",
            f"resolution_hours has 0 of {stats.total_tickets} usable values.",
            "resolution_histogram",
            "Open tickets legitimately have no resolution time; that missingness is informative rather than an error.",
        )

    mean = stats.resolution_mean
    median = stats.resolution_median
    maximum = stats.resolution_max
    ratio = None
    if mean is not None and median not in (None, 0) and maximum is not None:
        ratio = maximum / median
    statement = (
        f"Resolution time has a mean of {_hours(mean)} and a median of {_hours(median)}; "
        f"the longest resolved ticket took {_hours(maximum)}"
    )
    if ratio is not None:
        statement += f", about {ratio:.1f} times the median."
    else:
        statement += "."
    outlier = next(
        (report for report in stats.outliers if report.column == "resolution_hours"),
        None,
    )
    evidence = (
        f"Resolution hours: n={stats.resolution_count}, mean={_number(mean)}, "
        f"median={_number(median)}, min={_number(stats.resolution_min)}, "
        f"max={_number(maximum)}"
    )
    if outlier is not None:
        evidence += f"; IQR outliers={outlier.count}"
        if outlier.values:
            evidence += " (" + ", ".join(f"{value:.2f} h" for value in outlier.values) + ")"
    evidence += "."
    return Finding(
        "Resolution time is right-skewed",
        statement,
        evidence,
        "resolution_histogram",
        f"Only {stats.resolution_count} of {stats.total_tickets} tickets have a resolution value, and the mean is sensitive to the longest case, so the median is the safer summary.",
    )


def _category_resolution_finding(stats: DatasetStatistics) -> Finding:
    means = {
        name: value
        for name, value in stats.mean_resolution_by_category.items()
        if value is not None
    }
    if len(means) < 2:
        return Finding(
            "Category comparison is limited",
            "Fewer than two categories have a recorded resolution time, so a category comparison cannot be made.",
            f"Categories with a mean resolution time: {len(means)}.",
            "resolution_by_category_box",
            "A single group is not a comparison, and the group may contain only one ticket.",
        )

    items = sorted(means.items(), key=lambda item: (-item[1], item[0]))
    high_name, high_value = items[0]
    low_name, low_value = items[-1]
    statement = (
        f"The highest mean resolution time is {high_name} at {_hours(high_value)}, "
        f"and the lowest is {low_name} at {_hours(low_value)}."
    )
    evidence = (
        "Mean resolution hours by category: "
        + ", ".join(
            f"{name}={_number(value)} (n={stats.resolution_count_by_category.get(name, 0)})"
            for name, value in sorted(stats.mean_resolution_by_category.items())
        )
        + "."
    )
    return Finding(
        "Category averages differ, but groups are small",
        statement,
        evidence,
        "resolution_by_category_box",
        "Groups contain only one to four resolved tickets, so this ordering is descriptive and could change with more data; it is an association, not evidence that changing category would change resolution time.",
    )


def _missingness_finding(
    stats: DatasetStatistics, profile: DataProfile | None
) -> Finding:
    if profile is not None and profile.rows:
        columns = [
            (column.name, column.missing, column.missing_pct)
            for column in profile.column_profiles.values()
        ]
    else:
        columns = [
            (
                column,
                round(rate * stats.total_tickets),
                round(100 * rate, 2),
            )
            for column, rate in stats.missing_rates.items()
        ]

    columns_with_missing = [item for item in columns if item[1] > 0]
    if not columns_with_missing:
        return Finding(
            "No missing cells were found",
            f"The analysed frame has no missing cells across {stats.total_tickets} tickets.",
            f"Missing cells: 0 of {stats.total_tickets} rows in the profiled columns.",
            "missingness_matrix",
            "A complete export still does not guarantee that every value is correct or that the file is a representative sample.",
        )

    name, missing, pct = max(columns_with_missing, key=lambda item: (item[1], item[0]))
    total = profile.rows if profile is not None and profile.rows else stats.total_tickets
    evidence = (
        "Missing counts: "
        + ", ".join(
            f"{column}={count}" for column, count, _ in columns if count > 0
        )
        + f" (n={total} rows)."
    )
    return Finding(
        "Missingness is concentrated in a few fields",
        f"{name} is the most incomplete profiled field, missing in {missing} of {total} rows ({pct:.0f}%).",
        evidence,
        "missingness_matrix",
        "Missing values were retained and never imputed; for resolution time, a blank often describes an open ticket, so missingness itself may carry workflow information.",
    )


def _rating_finding(stats: DatasetStatistics) -> Finding:
    if stats.rating_count == 0:
        return Finding(
            "Customer ratings are unavailable",
            "No ticket has a valid customer rating, so satisfaction cannot be summarised.",
            f"customer_rating has 0 of {stats.total_tickets} usable values.",
            "missingness_matrix",
            "A missing rating may be related to the ticket outcome; treating it as neutral would be unjustified.",
        )

    high = stats.rating_counts.get("4", 0) + stats.rating_counts.get("5", 0)
    statement = (
        f"Among {stats.rating_count} rated tickets, the mean rating is "
        f"{_number(stats.rating_mean)} and {high} ({_pct(high, stats.rating_count)}) "
        "are rated 4 or 5."
    )
    evidence = (
        f"Ratings: n={stats.rating_count}, mean={_number(stats.rating_mean)}, "
        f"median={_number(stats.rating_median)}, min={_number(stats.rating_min)}, "
        f"max={_number(stats.rating_max)}; counts="
        + ", ".join(f"{name}={count}" for name, count in sorted(stats.rating_counts.items()))
        + "."
    )
    return Finding(
        "Ratings are positive but cover few tickets",
        statement,
        evidence,
        "rating_vs_resolution_scatter",
        f"Only {stats.rating_count} of {stats.total_tickets} tickets have a rating, so the average is unstable and may not represent unrated customers.",
    )


def _association_finding(stats: DatasetStatistics) -> Finding:
    rating = stats.correlations.get("customer_rating", {})
    coefficient = rating.get("resolution_hours")
    paired = stats.paired_rating_resolution_count

    if paired < 3 or coefficient is None:
        return Finding(
            "The rating-resolution relationship is undetermined",
            "There are not enough tickets with both a rating and a resolution time to estimate their association.",
            f"Complete rating-resolution pairs: {paired}.",
            "rating_vs_resolution_scatter",
            "A correlation estimated from fewer than three pairs would be dominated by individual tickets, so none is reported.",
        )

    direction = "negative" if coefficient < 0 else "positive"
    strength = "weak" if abs(coefficient) < 0.3 else ("moderate" if abs(coefficient) < 0.7 else "strong")
    statement = (
        f"Customer rating and resolution time have a {strength} {direction} Pearson "
        f"correlation of {coefficient:.2f} across {paired} tickets with both values."
    )
    evidence = (
        f"Pearson r(customer_rating, resolution_hours)={_number(coefficient)} over "
        f"{paired} complete pairs."
    )
    return Finding(
        f"Rating-resolution association is {strength} in this sample",
        statement,
        evidence,
        "rating_vs_resolution_scatter",
        f"An estimate from {paired} pairs is unstable, and other factors are uncontrolled. The pattern describes co-occurrence only: it is not evidence that changing resolution time would change ratings.",
    )


def _outlier_finding(stats: DatasetStatistics) -> Finding:
    report = next(
        (item for item in stats.outliers if item.column == "resolution_hours"),
        None,
    )
    if report is None:
        return Finding(
            "Outliers cannot be assessed",
            "No resolution-time column is available for an outlier check.",
            "resolution_hours is absent from the analysed frame.",
            "missingness_matrix",
            "Without a duration measure there is no quantitative basis for an outlier discussion.",
        )

    if report.count:
        noun = "time" if report.count == 1 else "times"
        statement = (
            f"The 1.5xIQR rule flags {report.count} resolution {noun} as unusual: "
            + ", ".join(f"{value:.2f} h" for value in report.values)
            + "."
        )
    else:
        statement = "The 1.5xIQR rule flags no resolution time as an outlier."

    evidence = (
        f"{report.note}; flagged={report.count}"
        + (f" at values {', '.join(f'{value:.2f}' for value in report.values)}" if report.values else "")
        + "."
    )
    return Finding(
        "Outlier check on resolution time",
        statement,
        evidence,
        "resolution_histogram",
        "An outlier is a value far from the rest of this sample, not proof of a data-entry error; with a small sample the fences themselves are sensitive to individual tickets.",
    )


def _quality_finding(stats: DatasetStatistics, quality: DataQualityReport | None) -> Finding:
    if quality is None:
        return Finding(
            "Scope and exclusions",
            f"The analysis covers {stats.total_tickets} tickets; no separate quality report was supplied.",
            f"Analysed tickets: {stats.total_tickets}.",
            "missingness_matrix",
            "Without a quality report, excluded rows and coerced values cannot be quantified.",
        )

    issue_text = "; ".join(
        f"{issue.column}: {issue.issue}={issue.count}"
        for issue in quality.issues
    ) or "none"
    row_word = "row" if quality.rejected_rows == 1 else "rows"
    value_word = "value" if quality.affected_values == 1 else "values"
    statement = (
        f"The analysis covers {stats.total_tickets} tickets and excludes "
        f"{quality.rejected_rows} structurally malformed {row_word}; "
        f"{quality.affected_values} {value_word} required coercion or exclusion as missing."
    )
    evidence = (
        f"Quality report: rows={quality.rows}, rejected={quality.rejected_rows}, "
        f"duplicate_rows={quality.duplicate_rows}, "
        f"duplicate_ticket_ids={quality.duplicate_ticket_ids}, issues={issue_text}."
    )
    return Finding(
        "Data quality limits the strength of the conclusions",
        statement,
        evidence,
        "missingness_matrix",
        "Exclusions and coercions change the analysed sample; the raw file is preserved so every step can be rerun and checked.",
    )


def generate_findings(
    stats: DatasetStatistics,
    profile: DataProfile | None = None,
    quality: DataQualityReport | None = None,
    min_findings: int = 5,
) -> tuple[Finding, ...]:
    """Return at least ``min_findings`` evidence-backed observations."""

    findings: list[Finding] = [
        _category_finding(stats),
        _priority_finding(stats),
        _status_finding(stats),
        _resolution_finding(stats),
        _category_resolution_finding(stats),
        _missingness_finding(stats, profile),
        _rating_finding(stats),
        _association_finding(stats),
        _outlier_finding(stats),
        _quality_finding(stats, quality),
    ]

    # The fixed list above already exceeds five, but keep the contract if a
    # future refactor removes a section.
    while len(findings) < min_findings:
        findings.append(
            Finding(
                "Scope note",
                f"This analysis describes {stats.total_tickets} tickets in a single snapshot.",
                f"Analysed tickets: {stats.total_tickets}; findings supplied: {len(findings)}.",
                "missingness_matrix",
                "The dataset may not represent other time periods or ticket populations.",
            )
        )

    return tuple(findings)


def contains_causal_language(text: str) -> bool:
    """Return True if ``text`` uses a causal phrase the report forbids."""

    lowered = text.lower()
    return any(phrase in lowered for phrase in BANNED_CAUSAL_PHRASES)
