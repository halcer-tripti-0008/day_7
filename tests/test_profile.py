"""Task A profile: counts, missingness, unique values and summaries."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ticket_eda import (
    categorical_summary,
    numeric_summary,
    profile_data,
)


def test_profile_shape_and_columns(profile) -> None:
    assert profile.rows == 8
    assert profile.columns == (
        "ticket_id",
        "category",
        "priority",
        "description",
        "resolution_time_hours",
        "customer_rating",
        "status",
        "resolution_hours",
    )
    assert set(profile.column_profiles) == set(profile.columns)


def test_missing_counts_and_percentages(profile) -> None:
    assert profile.missing_cells == 9
    resolution = profile.column_profiles["resolution_time_hours"]
    assert (resolution.non_null, resolution.missing, resolution.missing_pct) == (6, 2, 25.0)
    rating = profile.column_profiles["customer_rating"]
    assert (rating.non_null, rating.missing, rating.missing_pct) == (4, 4, 50.0)


def test_unique_and_top_values(profile) -> None:
    category = profile.column_profiles["category"]
    assert category.unique == 3
    assert category.top_value == "Billing"
    assert category.top_count == 4
    priority = profile.column_profiles["priority"]
    assert priority.unique == 4
    assert priority.missing == 1


def test_duplicate_metadata(profile) -> None:
    assert profile.duplicate_rows == 0
    assert profile.duplicate_ticket_ids == 0


def test_numeric_columns_and_stats(profile) -> None:
    assert set(profile.numeric_columns) == {
        "resolution_time_hours",
        "customer_rating",
        "resolution_hours",
    }
    resolution = profile.column_profiles["resolution_hours"]
    assert resolution.is_numeric
    assert resolution.mean == pytest.approx(8.9167)
    assert resolution.median == pytest.approx(4.25)
    assert resolution.minimum == 1.0
    assert resolution.maximum == 30.0
    assert resolution.q1 == pytest.approx(2.25)
    assert resolution.q3 == pytest.approx(10.375)


def test_categorical_columns_and_high_cardinality(profile) -> None:
    assert "category" in profile.categorical_columns
    assert "ticket_id" in profile.high_cardinality_columns
    assert profile.constant_columns == ()


def test_missingness_table(profile) -> None:
    table = profile.missingness()
    assert list(table.columns) == ["column", "dtype", "non_null", "missing", "missing_pct"]
    assert len(table) == 8
    row = table.set_index("column").loc["customer_rating"]
    assert row["missing"] == 4
    assert row["missing_pct"] == 50.0


def test_numeric_summary_table(frame) -> None:
    table = numeric_summary(frame)
    assert list(table.columns) == [
        "column", "count", "missing", "mean", "median", "std", "min", "q1", "q3", "max"
    ]
    assert set(table["column"]) == {
        "resolution_time_hours",
        "customer_rating",
        "resolution_hours",
    }
    resolution = table.set_index("column").loc["resolution_hours"]
    assert resolution["count"] == 6
    assert resolution["max"] == 30.0


def test_categorical_summary_table(frame) -> None:
    table = categorical_summary(frame)
    assert list(table.columns) == [
        "column", "non_null", "missing", "unique", "top_value", "top_count", "top_share"
    ]
    category = table.set_index("column").loc["category"]
    assert category["top_value"] == "Billing"
    assert category["top_share"] == pytest.approx(0.5)


def test_profile_to_dict_is_json_serialisable(profile) -> None:
    payload = profile.to_dict()
    encoded = json.dumps(payload)
    assert '"rows": 8' in encoded
    assert payload["column_profiles"]["resolution_hours"]["maximum"] == 30.0  # type: ignore[index]


def test_profile_does_not_mutate_the_frame(frame) -> None:
    before = frame.copy(deep=True)
    profile_data(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_empty_frame_profile() -> None:
    frame = pd.DataFrame(columns=["ticket_id", "priority", "resolution_hours"])
    profile = profile_data(frame)
    assert profile.rows == 0
    assert profile.missing_cells == 0
    assert profile.column_profiles["ticket_id"].missing_pct == 0.0
    assert profile.column_profiles["ticket_id"].unique == 0
    assert profile.high_cardinality_columns == ()


def test_profile_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        profile_data([1, 2, 3])  # type: ignore[arg-type]


def test_constant_column_is_flagged() -> None:
    frame = pd.DataFrame({"ticket_id": ["A", "B"], "priority": ["low", "low"]})
    profile = profile_data(frame)
    assert profile.constant_columns == ("priority",)
    assert profile.column_profiles["priority"].is_constant


def test_memory_usage_is_positive(profile) -> None:
    assert profile.memory_bytes > 0
