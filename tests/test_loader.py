"""Task A input contract: shape, header normalisation and rejected rows."""

from __future__ import annotations

import pandas as pd
import pytest

from ticket_eda import MalformedCsvError, SchemaError, load_tickets, read_tickets
from ticket_eda.loader import LoadResult, normalise_header


def test_day01_file_shape(loaded: LoadResult) -> None:
    assert loaded.schema == "day01"
    assert loaded.rows_loaded == 8
    assert loaded.rows_rejected == 1
    assert loaded.rows_read == 9
    assert loaded.columns == (
        "ticket_id",
        "category",
        "priority",
        "description",
        "resolution_time_hours",
        "customer_rating",
        "status",
    )


def test_extra_fields_row_is_rejected_with_line_number(loaded: LoadResult) -> None:
    (rejected,) = loaded.rejected
    assert rejected.line_number == 8
    assert "expected 7 fields, found 9" in rejected.reason
    assert "D007" in (rejected.raw or "")


def test_loaded_values_are_still_text(loaded: LoadResult) -> None:
    assert all(str(dtype) == "object" for dtype in loaded.frame.dtypes)
    assert loaded.frame.loc[0, "resolution_time_hours"] == "5.5"
    assert loaded.frame.loc[2, "resolution_time_hours"] == ""


def test_line_numbers_are_kept(loaded: LoadResult) -> None:
    # Data starts on physical line 2; the rejected line consumed line 8.
    assert loaded.line_numbers == (2, 3, 4, 5, 6, 7, 9, 10)


def test_load_twice_returns_independent_frames(day01_path) -> None:
    first = load_tickets(day01_path)
    second = load_tickets(day01_path)
    first.frame.loc[0, "category"] = "Changed"
    assert second.frame.loc[0, "category"] == "Billing"
    assert first.frame is not second.frame


def test_load_tickets_alias() -> None:
    assert load_tickets is read_tickets


def test_header_is_normalised(write_csv) -> None:
    path = write_csv(
        " Ticket_ID , Priority , Status , Category \nT1,low,open,Billing\n"
    )
    result = load_tickets(path)
    assert result.columns == ("ticket_id", "priority", "status", "category")
    assert result.frame.loc[0, "ticket_id"] == "T1"


def test_duplicate_header_is_rejected(write_csv) -> None:
    path = write_csv("ticket_id,status, status\nT1,open,closed\n")
    with pytest.raises(MalformedCsvError, match=r"duplicate column name.*'status' at columns 2, 3"):
        load_tickets(path)


def test_case_variant_headers_are_duplicates(write_csv) -> None:
    with pytest.raises(MalformedCsvError, match="duplicate"):
        normalise_header(["Status", "STATUS"])


def test_empty_header_name_is_rejected(write_csv) -> None:
    path = write_csv("ticket_id,,status\nT1,x,open\n")
    with pytest.raises(MalformedCsvError, match="empty column name"):
        load_tickets(path)


def test_empty_file_is_rejected(write_csv) -> None:
    with pytest.raises(MalformedCsvError, match="empty CSV file"):
        load_tickets(write_csv(""))


def test_blank_only_file_is_rejected(write_csv) -> None:
    with pytest.raises(MalformedCsvError, match="empty CSV file"):
        load_tickets(write_csv("\n  \n"))


def test_missing_file_raises_file_not_found(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_tickets(tmp_path / "does_not_exist.csv")


def test_missing_required_column_reports_the_column(write_csv) -> None:
    path = write_csv("ticket_id,priority\nT1,low\n")
    with pytest.raises(SchemaError) as info:
        load_tickets(path)
    assert info.value.missing == ("status",)
    assert "missing required column" in str(info.value)


def test_short_record_is_rejected_but_later_rows_load(write_csv) -> None:
    path = write_csv(
        "ticket_id,category,priority,status\n"
        "T1,Billing,low\n"
        "T2,Billing,high,open\n"
    )
    result = load_tickets(path)
    assert result.rows_rejected == 1
    assert result.rows_loaded == 1
    assert result.frame.loc[0, "ticket_id"] == "T2"
    assert "expected 4 fields, found 3" in result.rejected[0].reason


def test_unclosed_quote_is_a_csv_error(write_csv) -> None:
    path = write_csv(
        "ticket_id,category,priority,description,resolution_time_hours,"
        "customer_rating,status\n"
        'D1,Billing,low,"unterminated,1,4,open\n'
    )
    with pytest.raises(MalformedCsvError, match="not valid CSV"):
        load_tickets(path)


def test_blank_lines_and_bom_are_ignored(write_csv) -> None:
    path = write_csv(
        "\ufeffticket_id,priority,status\n\n\nT1,low,open\n"
    )
    result = load_tickets(path)
    assert result.rows_loaded == 1
    assert result.frame.loc[0, "ticket_id"] == "T1"


def test_multiline_quoted_description_is_one_row(write_csv) -> None:
    path = write_csv(
        "ticket_id,category,priority,description,resolution_time_hours,"
        "customer_rating,status\n"
        'D1,Billing,low,"line one\nline two",1,4,resolved\n'
    )
    result = load_tickets(path)
    assert result.rows_loaded == 1
    assert "\n" in result.frame.loc[0, "description"]


def test_day02_file_detects_timestamp_schema(day02_path) -> None:
    result = load_tickets(day02_path)
    assert result.schema == "day02"
    assert result.rows_loaded == 11
    assert result.rows_rejected == 0
    assert "created_at" in result.columns


def test_generic_reduced_schema_is_supported(write_csv) -> None:
    path = write_csv("ticket_id,priority,status\nG1,low,open\n")
    result = load_tickets(path)
    assert result.schema == "generic"
    assert result.rows_loaded == 1


def test_duplicate_ticket_ids_are_not_dropped_by_the_loader(write_csv) -> None:
    path = write_csv(
        "ticket_id,category,priority,status\n"
        "T1,Billing,low,open\n"
        "T1,Account,high,open\n"
    )
    result = load_tickets(path)
    assert list(result.frame["ticket_id"]) == ["T1", "T1"]


def test_load_result_to_dict_is_serialisable(loaded: LoadResult) -> None:
    payload = loaded.to_dict()
    assert payload["rows_loaded"] == 8
    assert payload["rows_rejected"] == 1
    assert payload["rejected"][0]["line_number"] == 8  # type: ignore[index]


def test_loader_does_not_fill_missing_values(loaded: LoadResult) -> None:
    # Blank CSV fields are still text at this stage, not NaN.
    assert loaded.frame.loc[2, "customer_rating"].strip() == ""
    assert not loaded.frame.loc[2].isna().any()


def test_empty_data_file_with_valid_header_returns_zero_rows(write_csv) -> None:
    path = write_csv("ticket_id,category,priority,status\n")
    result = load_tickets(path)
    assert result.rows_loaded == 0
    assert isinstance(result.frame, pd.DataFrame)
    assert list(result.frame.columns) == ["ticket_id", "category", "priority", "status"]
