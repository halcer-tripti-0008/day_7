"""Numerical summaries, correlations and outlier rules."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ticket_eda import compute_statistics, detect_outliers


def test_ticket_counts(stats) -> None:
    assert stats.total_tickets == 8
    assert stats.resolved_tickets == 6
    assert stats.unresolved_tickets == 2
    assert stats.status_missing == 0


def test_value_counts(stats) -> None:
    assert stats.status_counts == {"closed": 1, "open": 2, "resolved": 5}
    assert stats.priority_counts == {"high": 1, "low": 3, "medium": 2, "urgent": 1}
    assert stats.category_counts == {"Account": 2, "Billing": 4, "Technical": 2}


def test_resolution_statistics(stats) -> None:
    assert stats.resolution_count == 6
    assert stats.resolution_mean == pytest.approx(8.9167)
    assert stats.resolution_median == pytest.approx(4.25)
    assert stats.resolution_min == 1.0
    assert stats.resolution_max == 30.0
    assert stats.resolution_q1 == pytest.approx(2.25)
    assert stats.resolution_q3 == pytest.approx(10.375)


def test_rating_statistics(stats) -> None:
    assert stats.rating_count == 4
    assert stats.rating_mean == pytest.approx(3.5)
    assert stats.rating_median == pytest.approx(3.5)
    assert stats.rating_min == 2.0
    assert stats.rating_max == 5.0
    assert stats.rating_counts == {"2": 1, "3": 1, "4": 1, "5": 1}


def test_category_resolution_statistics(stats) -> None:
    assert stats.mean_resolution_by_category == pytest.approx(
        {"Account": 2.0, "Billing": 9.875, "Technical": 12.0}
    )
    assert stats.median_resolution_by_category == pytest.approx(
        {"Account": 2.0, "Billing": 4.25, "Technical": 12.0}
    )
    assert stats.resolution_count_by_category == {"Account": 1, "Billing": 4, "Technical": 1}


def test_missing_rates(stats) -> None:
    assert stats.missing_rates["resolution_time_hours"] == 0.25
    assert stats.missing_rates["customer_rating"] == 0.5
    assert stats.missing_rates["category"] == 0.0


def test_correlations_and_pair_count(stats) -> None:
    assert stats.paired_rating_resolution_count == 4
    assert stats.correlations["customer_rating"]["customer_rating"] == 1.0
    assert stats.correlations["customer_rating"]["resolution_hours"] == pytest.approx(-0.0909)
    assert stats.correlations["resolution_hours"]["customer_rating"] == pytest.approx(-0.0909)
    # The raw source column is removed when the derived column exists.
    assert "resolution_time_hours" not in stats.correlations


def test_outlier_report(stats) -> None:
    (report,) = stats.outliers
    assert report.column == "resolution_hours"
    assert report.method == "iqr"
    assert report.count == 1
    assert report.values == (30.0,)
    assert report.indices == (4,)
    assert report.lower_bound == pytest.approx(-9.9375)
    assert report.upper_bound == pytest.approx(22.5625)
    assert "IQR fences" in report.note


def test_statistics_to_dict_is_serialisable(stats) -> None:
    payload = stats.to_dict()
    encoded = json.dumps(payload)
    assert '"total_tickets": 8' in encoded
    assert payload["outliers"][0]["count"] == 1  # type: ignore[index]


def test_detect_outliers_on_an_obvious_high_value() -> None:
    frame = pd.DataFrame({"resolution_hours": [10.0, 11.0, 12.0, 13.0, 100.0]})
    report = detect_outliers(frame, "resolution_hours")
    assert report.count == 1
    assert report.values == (100.0,)
    assert report.indices == (4,)


def test_detect_outliers_handles_small_samples() -> None:
    frame = pd.DataFrame({"resolution_hours": [1.0, 2.0, 100.0]})
    report = detect_outliers(frame, "resolution_hours")
    assert report.count == 0
    assert "fewer than 4 observations" in report.note


def test_detect_outliers_handles_missing_column() -> None:
    report = detect_outliers(pd.DataFrame({"x": [1, 2, 3]}), "resolution_hours")
    assert report.count == 0
    assert "not present" in report.note


def test_zscore_method_flags_extreme_value() -> None:
    frame = pd.DataFrame({"resolution_hours": [10.0, 11.0, 12.0, 13.0, 100.0]})
    report = detect_outliers(frame, "resolution_hours", method="zscore", threshold=1.5)
    assert report.count == 1
    assert report.values == (100.0,)


def test_invalid_outlier_configuration() -> None:
    frame = pd.DataFrame({"resolution_hours": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="method"):
        detect_outliers(frame, "resolution_hours", method="magic")
    with pytest.raises(ValueError, match="threshold"):
        detect_outliers(frame, "resolution_hours", threshold=0)


def test_empty_frame_statistics() -> None:
    frame = pd.DataFrame(
        columns=["ticket_id", "category", "priority", "status", "resolution_hours", "customer_rating"]
    )
    stats = compute_statistics(frame)
    assert stats.total_tickets == 0
    assert stats.resolved_tickets == 0
    assert stats.resolution_count == 0
    assert stats.resolution_mean is None
    assert stats.rating_mean is None
    assert stats.category_counts == {}
    assert stats.outliers[0].count == 0


def test_single_value_std_is_none() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": ["T1"],
            "priority": ["low"],
            "status": ["resolved"],
            "resolution_hours": [5.0],
        }
    )
    stats = compute_statistics(frame)
    assert stats.resolution_count == 1
    assert stats.resolution_std is None


def test_statistics_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        compute_statistics({"resolution_hours": [1, 2]})  # type: ignore[arg-type]
