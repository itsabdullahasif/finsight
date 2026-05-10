"""Tests for app.analytics."""

from __future__ import annotations

import pandas as pd
import pytest

from app.analytics import (
    budget_progress,
    category_breakdown,
    category_zscores,
    compute_kpis,
    detect_anomalies,
    monthly_totals,
    rolling_average,
    top_merchants,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    rows = [
        ("2024-01-05", "Tesco", -50.0, "default", "expense", "Groceries"),
        ("2024-01-12", "Salary", 2500.0, "default", "income", "Salary"),
        ("2024-01-20", "Starbucks", -4.5, "default", "expense", "Coffee"),
        ("2024-02-03", "Tesco", -55.0, "default", "expense", "Groceries"),
        ("2024-02-10", "Starbucks", -5.0, "default", "expense", "Coffee"),
        ("2024-02-15", "Uber", -12.0, "default", "expense", "Transport"),
        ("2024-02-20", "Salary", 2500.0, "default", "income", "Salary"),
        ("2024-03-02", "Tesco", -60.0, "default", "expense", "Groceries"),
        ("2024-03-08", "Restaurant Spree", -800.0, "default", "expense", "Restaurants"),
        ("2024-03-15", "Salary", 2500.0, "default", "income", "Salary"),
        ("2024-04-04", "Restaurant", -80.0, "default", "expense", "Restaurants"),
        ("2024-04-09", "Tesco", -65.0, "default", "expense", "Groceries"),
    ]
    df = pd.DataFrame(rows, columns=[
        "date", "description", "amount", "account", "type", "category"
    ])
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_compute_kpis_basic(sample_df):
    k = compute_kpis(sample_df)
    assert k.total_income == 7500.0
    assert k.total_expense == pytest.approx(50 + 4.5 + 55 + 5 + 12 + 60 + 800 + 80 + 65)
    assert k.net == pytest.approx(k.total_income - k.total_expense)
    assert k.txn_count == 12
    assert k.avg_daily_spend > 0


def test_compute_kpis_empty():
    empty = pd.DataFrame(columns=["date", "description", "amount", "type"])
    k = compute_kpis(empty)
    assert k.total_income == 0
    assert k.total_expense == 0
    assert k.txn_count == 0


def test_monthly_totals(sample_df):
    out = monthly_totals(sample_df)
    assert len(out) == 4  # Jan, Feb, Mar, Apr
    jan = out.iloc[0]
    assert jan["income"] == 2500.0
    assert jan["expense"] == pytest.approx(50.0 + 4.5)


def test_category_breakdown(sample_df):
    out = category_breakdown(sample_df)
    cats = out["category"].tolist()
    # Restaurants should top the list because of the 800.
    assert cats[0] == "Restaurants"


def test_top_merchants(sample_df):
    out = top_merchants(sample_df, n=3)
    assert len(out) == 3
    # Single Restaurant Spree at 800 should be top.
    assert out.iloc[0]["description"] == "Restaurant Spree"


def test_rolling_average(sample_df):
    out = rolling_average(sample_df, window=7)
    assert "rolling_avg" in out.columns
    # Should cover every day from min to max date.
    assert (out["date"].diff().dropna() == pd.Timedelta(days=1)).all()


def test_zscores_and_anomaly_detection(sample_df):
    z = category_zscores(sample_df)
    assert {"month", "category", "z"}.issubset(z.columns)
    # The 800 Restaurants outlier should yield a high z somewhere.
    rest_rows = z[z["category"] == "Restaurants"]
    assert (rest_rows["z"].abs() > 0).any()

    flagged = detect_anomalies(sample_df, z_threshold=0.5)
    # At least one flagged anomaly is the Restaurants spike.
    assert len(flagged) >= 1
    assert (flagged["category"] == "Restaurants").any()


def test_budget_progress(sample_df):
    budgets = {"Groceries": 200.0, "Coffee": 30.0, "Restaurants": 100.0}
    # Use March, which has the 800 restaurant spree.
    out = budget_progress(sample_df, budgets, month="2024-03-01")
    rest_row = out[out["category"] == "Restaurants"].iloc[0]
    assert rest_row["spent"] == 800.0
    assert rest_row["pct"] > 100  # over budget


def test_budget_progress_empty_df():
    budgets = {"Groceries": 100.0}
    out = budget_progress(pd.DataFrame(columns=["date", "amount", "type"]), budgets)
    assert out.iloc[0]["spent"] == 0
    assert out.iloc[0]["remaining"] == 100.0
