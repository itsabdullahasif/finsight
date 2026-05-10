"""Tests for app.ingest."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from app.ingest import IngestError, _coerce_amount, _parse_date, load_csv, validate_columns


def test_validate_columns_passes_with_required_only():
    validate_columns(["date", "description", "amount"])


def test_validate_columns_rejects_missing():
    with pytest.raises(IngestError, match="missing required columns"):
        validate_columns(["date", "amount"])


def test_parse_date_iso():
    assert _parse_date("2024-03-15") == pd.Timestamp("2024-03-15")


def test_parse_date_european_dayfirst():
    # 13/02/2024 has a leading 13 -> day-first heuristic kicks in.
    assert _parse_date("13/02/2024") == pd.Timestamp("2024-02-13")


def test_parse_date_rejects_garbage():
    with pytest.raises(IngestError):
        _parse_date("not-a-date")


def test_coerce_amount_currency_symbol():
    assert _coerce_amount("$1,234.56") == 1234.56


def test_coerce_amount_parens_means_negative():
    assert _coerce_amount("(45.00)") == -45.0


def test_load_csv_minimum_columns():
    csv = io.StringIO(
        "date,description,amount\n"
        "2024-01-05,Tesco Express,-22.50\n"
        "2024-01-15,Salary,2500.00\n"
    )
    df = load_csv(csv)
    assert list(df.columns) == ["date", "description", "amount", "account", "type"]
    assert len(df) == 2
    assert df.loc[0, "type"] == "expense"
    assert df.loc[1, "type"] == "income"
    assert df["account"].tolist() == ["default", "default"]


def test_load_csv_with_account_and_type():
    csv = io.StringIO(
        "date,description,amount,account,type\n"
        "2024-02-01,Refund,15.00,Checking,income\n"
        "2024-02-02,Coffee,-4.20,Checking,expense\n"
    )
    df = load_csv(csv)
    assert df.loc[0, "account"] == "Checking"
    assert df.loc[0, "type"] == "income"
    assert df.loc[1, "type"] == "expense"


def test_load_csv_rejects_empty_description():
    csv = io.StringIO(
        "date,description,amount\n"
        "2024-01-05, ,-10.00\n"
    )
    with pytest.raises(IngestError, match="empty description"):
        load_csv(csv)


def test_load_csv_sorts_by_date():
    csv = io.StringIO(
        "date,description,amount\n"
        "2024-03-01,Late,-5.00\n"
        "2024-01-01,Early,-5.00\n"
    )
    df = load_csv(csv)
    assert df.iloc[0]["description"] == "Early"
    assert df.iloc[1]["description"] == "Late"
