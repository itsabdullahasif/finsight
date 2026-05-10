"""Analytics primitives: KPIs, breakdowns, rolling trends, anomalies, budgets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class KPIs:
    total_income: float
    total_expense: float
    net: float
    avg_daily_spend: float
    txn_count: int


def _expense_only(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows that represent outflows (expenses) with positive magnitudes."""
    if df.empty:
        return df.assign(magnitude=pd.Series(dtype=float))
    out = df.copy()
    if "type" in out.columns:
        mask = out["type"].astype(str).str.lower() == "expense"
    else:
        mask = out["amount"] < 0
    out = out.loc[mask].copy()
    out["magnitude"] = out["amount"].abs()
    return out


def _income_only(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if "type" in out.columns:
        mask = out["type"].astype(str).str.lower() == "income"
    else:
        mask = out["amount"] > 0
    return out.loc[mask].copy()


def compute_kpis(df: pd.DataFrame) -> KPIs:
    if df.empty:
        return KPIs(0.0, 0.0, 0.0, 0.0, 0)
    income = _income_only(df)["amount"].sum() if not df.empty else 0.0
    expense = _expense_only(df)["magnitude"].sum() if not df.empty else 0.0
    net = float(income) - float(expense)

    days = max((df["date"].max() - df["date"].min()).days + 1, 1)
    avg_daily = float(expense) / days

    return KPIs(
        total_income=float(income),
        total_expense=float(expense),
        net=float(net),
        avg_daily_spend=float(avg_daily),
        txn_count=int(len(df)),
    )


def monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame indexed by month with income and expense columns."""
    if df.empty:
        return pd.DataFrame(columns=["month", "income", "expense", "net"])
    work = df.copy()
    work["month"] = pd.to_datetime(work["date"]).dt.to_period("M").dt.to_timestamp()
    inc = _income_only(work).groupby("month")["amount"].sum()
    exp = _expense_only(work).groupby("month")["magnitude"].sum()
    out = pd.DataFrame({"income": inc, "expense": exp}).fillna(0.0)
    out["net"] = out["income"] - out["expense"]
    out = out.reset_index()
    return out.sort_values("month").reset_index(drop=True)


def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "category" not in df.columns:
        return pd.DataFrame(columns=["category", "total"])
    exp = _expense_only(df)
    out = (
        exp.groupby("category")["magnitude"].sum()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"magnitude": "total"})
    )
    return out


def top_merchants(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["description", "total", "count"])
    exp = _expense_only(df)
    grp = exp.groupby("description")
    out = pd.DataFrame(
        {
            "total": grp["magnitude"].sum(),
            "count": grp.size(),
        }
    ).reset_index()
    out = out.sort_values("total", ascending=False).head(n).reset_index(drop=True)
    return out


def rolling_average(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Return daily spend with a rolling-window average column."""
    if df.empty:
        return pd.DataFrame(columns=["date", "daily_spend", "rolling_avg"])
    exp = _expense_only(df)
    if exp.empty:
        return pd.DataFrame(columns=["date", "daily_spend", "rolling_avg"])
    daily = (
        exp.groupby(pd.to_datetime(exp["date"]).dt.normalize())["magnitude"]
        .sum()
        .rename("daily_spend")
    )
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx, fill_value=0.0)
    rolling = daily.rolling(window=window, min_periods=1).mean()
    out = pd.DataFrame({"date": daily.index, "daily_spend": daily.values,
                        "rolling_avg": rolling.values})
    return out


def category_zscores(df: pd.DataFrame, min_months: int = 2) -> pd.DataFrame:
    """Compute per-category monthly z-scores for anomaly detection."""
    if df.empty or "category" not in df.columns:
        return pd.DataFrame(columns=["month", "category", "total", "mean", "std", "z"])
    exp = _expense_only(df)
    if exp.empty:
        return pd.DataFrame(columns=["month", "category", "total", "mean", "std", "z"])
    exp["month"] = pd.to_datetime(exp["date"]).dt.to_period("M").dt.to_timestamp()
    monthly = (
        exp.groupby(["month", "category"])["magnitude"]
        .sum()
        .reset_index()
        .rename(columns={"magnitude": "total"})
    )
    stats = monthly.groupby("category")["total"].agg(["mean", "std", "count"]).reset_index()
    merged = monthly.merge(stats, on="category", how="left")
    merged["std"] = merged["std"].fillna(0.0)
    merged["z"] = np.where(
        (merged["std"] > 0) & (merged["count"] >= min_months),
        (merged["total"] - merged["mean"]) / merged["std"],
        0.0,
    )
    return merged[["month", "category", "total", "mean", "std", "z"]].sort_values(
        ["month", "category"]
    ).reset_index(drop=True)


def detect_anomalies(df: pd.DataFrame, z_threshold: float = 1.8) -> pd.DataFrame:
    z = category_zscores(df)
    if z.empty:
        return z
    flagged = z[z["z"].abs() >= z_threshold].copy()
    flagged["explanation"] = flagged.apply(
        lambda r: (
            f"{r['category']} in {r['month'].strftime('%b %Y')}: "
            f"${r['total']:.0f} vs avg ${r['mean']:.0f}, z={r['z']:.2f}"
        ),
        axis=1,
    )
    return flagged.sort_values("z", ascending=False).reset_index(drop=True)


def budget_progress(
    df: pd.DataFrame, budgets: Dict[str, float], month: Optional[pd.Timestamp] = None
) -> pd.DataFrame:
    """Return per-category spend versus monthly limits for the given month."""
    if df.empty:
        rows = [
            {"category": cat, "limit": lim, "spent": 0.0, "remaining": lim, "pct": 0.0}
            for cat, lim in (budgets or {}).items()
        ]
        return pd.DataFrame(rows)

    work = df.copy()
    work["month"] = pd.to_datetime(work["date"]).dt.to_period("M").dt.to_timestamp()
    if month is None:
        month = work["month"].max()
    else:
        month = pd.Timestamp(month).to_period("M").to_timestamp()
    in_month = work[work["month"] == month]
    exp = _expense_only(in_month)
    spent_by_cat = exp.groupby("category")["magnitude"].sum() if not exp.empty else pd.Series(dtype=float)

    rows: List[dict] = []
    for cat, limit in (budgets or {}).items():
        spent = float(spent_by_cat.get(cat, 0.0))
        limit = float(limit)
        pct = 0.0 if limit == 0 else (spent / limit) * 100.0
        rows.append({
            "category": cat,
            "limit": limit,
            "spent": spent,
            "remaining": limit - spent,
            "pct": pct,
        })
    return pd.DataFrame(rows)
