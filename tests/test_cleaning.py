"""Documented cleaning rules: no mutation, no imputation, explicit quality issues."""

from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from ticket_eda import clean_tickets


def test_cleaning_does_not_mutate_the_input(loaded) -> None:
    original = loaded.frame.copy(deep=True)
    clean_tickets(loaded.frame, rejected_rows=1)
    assert_frame_equal(loaded.frame, original)


def test_shape_and_index_are_preserved(cleaned) -> None:
    assert cleaned.frame.shape[0] == 8
    assert list(cleaned.frame.index) == list(range(8))
    assert "resolution_hours" in cleaned.frame.columns


def test_category_is_title_cased(cleaned) -> None:
    assert cleaned.frame.loc[5, "category"] == "Account"
    assert cleaned.frame.loc[0, "category"] == "Billing"


def test_priority_and_status_are_canonical(cleaned) -> None:
    assert cleaned.frame.loc[0, "priority"] == "high"
    assert cleaned.frame.loc[1, "status"] == "closed"
    assert cleaned.frame.loc[3, "status"] == "resolved"


def test_invalid_priority_becomes_missing_not_guessed(cleaned) -> None:
    assert pd.isna(cleaned.frame.loc[6, "priority"])
    issue = next(
        issue
        for issue in cleaned.quality.issues
        if issue.column == "priority" and "invalid value" in issue.issue
    )
    assert issue.count == 1
    assert issue.examples == ("critical",)


def test_invalid_rating_becomes_missing(cleaned) -> None:
    assert pd.isna(cleaned.frame.loc[7, "customer_rating"])
    issue = next(
        issue
        for issue in cleaned.quality.issues
        if issue.column == "customer_rating" and "outside" in issue.issue
    )
    assert issue.count == 1
    assert issue.examples == ("9",)


def test_blank_numeric_values_are_missing_not_quality_issues(cleaned) -> None:
    assert pd.isna(cleaned.frame.loc[2, "resolution_time_hours"])
    assert pd.isna(cleaned.frame.loc[2, "customer_rating"])
    columns = {(issue.column, issue.issue) for issue in cleaned.quality.issues}
    assert ("resolution_time_hours", "not a number") not in columns
    assert ("customer_rating", "not a number") not in columns


def test_missing_values_are_not_imputed(cleaned) -> None:
    # D003 and D006 have no resolution time; the column keeps NaN rather than
    # a mean or a zero.
    assert cleaned.frame["resolution_hours"].isna().sum() == 2
    assert cleaned.frame.loc[2, "resolution_hours"] != 0


def test_quality_report_metadata(cleaned) -> None:
    quality = cleaned.quality
    assert quality.rows == 8
    assert quality.rejected_rows == 1
    assert quality.duplicate_rows == 0
    assert quality.duplicate_ticket_ids == 0
    assert quality.affected_values == 2
    assert quality.issue_count >= 2


def test_quality_report_is_json_serialisable(cleaned) -> None:
    import json

    payload = cleaned.quality.to_dict()
    assert json.loads(json.dumps(payload))["rejected_rows"] == 1


def test_resolution_hours_prefers_recorded_value() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": ["T1"],
            "priority": ["low"],
            "status": ["resolved"],
            "resolution_time_hours": ["8"],
            "created_at": ["2025-01-01 09:00"],
            "resolved_at": ["2025-01-01 10:00"],
        }
    )
    result = clean_tickets(frame)
    assert result.frame.loc[0, "resolution_hours"] == 8.0


def test_resolution_hours_is_derived_from_timestamps() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": ["T1", "T2"],
            "priority": ["low", "low"],
            "status": ["resolved", "open"],
            "created_at": ["2025-01-01 09:00", "2025-01-02 09:00"],
            "resolved_at": ["2025-01-01 15:30", pd.NA],
        }
    )
    result = clean_tickets(frame)
    assert result.frame.loc[0, "resolution_hours"] == pytest.approx(6.5)
    assert pd.isna(result.frame.loc[1, "resolution_hours"])


def test_resolved_before_created_is_missing_and_reported() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": ["T1"],
            "priority": ["low"],
            "status": ["resolved"],
            "created_at": ["2025-01-02 09:00"],
            "resolved_at": ["2025-01-01 09:00"],
        }
    )
    result = clean_tickets(frame)
    assert pd.isna(result.frame.loc[0, "resolution_hours"])
    issue = next(i for i in result.quality.issues if i.issue == "resolved before created")
    assert issue.count == 1


def test_invalid_text_values_are_reported_with_examples(raw_frame) -> None:
    result = clean_tickets(raw_frame)
    assert result.frame.loc[3, "priority"] is pd.NA
    assert result.frame.loc[4, "resolution_time_hours"] is pd.NA or pd.isna(
        result.frame.loc[4, "resolution_time_hours"]
    )
    invalid_rating = next(
        i for i in result.quality.issues if "outside" in i.issue
    )
    assert invalid_rating.examples == ("9",)


def test_negative_duration_is_missing_and_reported(raw_frame) -> None:
    result = clean_tickets(raw_frame)
    assert pd.isna(result.frame.loc[4, "resolution_time_hours"])
    issue = next(i for i in result.quality.issues if i.issue == "negative duration")
    assert issue.count == 1


def test_non_integer_rating_is_missing_and_reported() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": ["T1"],
            "priority": ["low"],
            "status": ["open"],
            "customer_rating": ["4.5"],
        }
    )
    result = clean_tickets(frame)
    assert pd.isna(result.frame.loc[0, "customer_rating"])
    issue = next(i for i in result.quality.issues if i.issue == "not an integer")
    assert issue.count == 1


def test_invalid_timestamp_becomes_nat_and_is_reported() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": ["T1", "T2"],
            "priority": ["low", "low"],
            "status": ["open", "open"],
            "created_at": ["09/01/2025", "2025-01-01 09:00"],
        }
    )
    result = clean_tickets(frame)
    assert pd.isna(result.frame.loc[0, "created_at"])
    assert result.frame.loc[1, "created_at"] is not pd.NaT
    issue = next(i for i in result.quality.issues if i.issue == "invalid timestamp")
    assert issue.count == 1


def test_text_whitespace_is_trimmed_and_collapsed() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": ["  T1  "],
            "category": ["  it   support "],
            "priority": [" HIGH "],
            "status": [" in progress "],
            "description": ["line one\nline   two"],
            "customer": [" Ann   Lee "],
        }
    )
    result = clean_tickets(frame)
    assert result.frame.loc[0, "ticket_id"] == "T1"
    assert result.frame.loc[0, "category"] == "It Support"
    assert result.frame.loc[0, "priority"] == "high"
    assert result.frame.loc[0, "status"] == "in_progress"
    assert result.frame.loc[0, "description"] == "line one line two"
    assert result.frame.loc[0, "customer"] == "Ann Lee"


def test_duplicate_rows_are_counted_not_dropped() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": ["T1", "T1"],
            "category": ["Billing", "Billing"],
            "priority": ["low", "low"],
            "status": ["open", "open"],
        }
    )
    result = clean_tickets(frame)
    assert len(result.frame) == 2
    assert result.quality.duplicate_rows == 1
    assert result.quality.duplicate_ticket_ids == 1


def test_blank_identifier_is_reported() -> None:
    frame = pd.DataFrame(
        {
            "ticket_id": [" ", "T2"],
            "priority": ["low", "low"],
            "status": ["open", "open"],
        }
    )
    result = clean_tickets(frame)
    assert pd.isna(result.frame.loc[0, "ticket_id"])
    issue = next(i for i in result.quality.issues if i.issue == "blank identifier")
    assert issue.count == 1


def test_empty_frame_is_handled() -> None:
    frame = pd.DataFrame(
        columns=["ticket_id", "category", "priority", "status", "resolution_time_hours"]
    )
    result = clean_tickets(frame)
    assert result.rows == 0
    assert result.quality.rows == 0
    assert result.quality.affected_values == 0
    assert "resolution_hours" in result.frame.columns


def test_non_dataframe_input_is_rejected() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        clean_tickets([{"ticket_id": "T1"}])  # type: ignore[arg-type]


def test_rating_is_nullable_integer(cleaned) -> None:
    assert str(cleaned.frame["customer_rating"].dtype) == "Int64"
    assert cleaned.frame.loc[0, "customer_rating"] == 4
