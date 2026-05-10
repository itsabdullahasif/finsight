"""CSV ingestion and schema validation for FinSight.

Accepts a CSV with at minimum the columns: date, description, amount.
Optional columns: account, type.

Negative amounts are treated as expenses, positive as income, unless an
explicit `type` column ("expense"/"income") is supplied.
"""

from __future__ import annotations

import io
from typing import Iterable, Union

import pandas as pd
from dateutil import parser as dtparser


REQUIRED_COLUMNS = {"date", "description", "amount"}
OPTIONAL_COLUMNS = {"account", "type"}


class IngestError(ValueError):
    """Raised when an input CSV cannot be parsed into the expected schema."""


def _parse_date(value) -> pd.Timestamp:
    if pd.isna(value):
        raise IngestError("Empty date value")
    if isinstance(value, pd.Timestamp):
        return value
    s = str(value).strip()
    if not s:
        raise IngestError("Empty date value")
    # Try ISO first (fast path), then fall back to dateutil with day-first
    # heuristic for European dates.
    try:
        return pd.Timestamp(s)
    except (ValueError, TypeError):
        pass
    # Heuristic: if the first chunk is > 12, it's a day; otherwise let
    # dateutil decide but bias toward day-first when ambiguous.
    dayfirst = False
    parts = s.replace("-", "/").split("/")
    if len(parts) >= 1:
        try:
            head = int(parts[0])
            if head > 12:
                dayfirst = True
        except ValueError:
            pass
    try:
        return pd.Timestamp(dtparser.parse(s, dayfirst=dayfirst))
    except (ValueError, TypeError) as exc:
        raise IngestError(f"Could not parse date: {value!r}") from exc


def _coerce_amount(value) -> float:
    if pd.isna(value):
        raise IngestError("Empty amount value")
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        raise IngestError("Empty amount value")
    # Strip common currency markers and thousands separators.
    for ch in ["$", "£", "€", ",", " "]:
        s = s.replace(ch, "")
    # Parens denote negatives: (12.34) -> -12.34
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    try:
        return float(s)
    except ValueError as exc:
        raise IngestError(f"Could not parse amount: {value!r}") from exc


def validate_columns(columns: Iterable[str]) -> None:
    cols = {c.lower().strip() for c in columns}
    missing = REQUIRED_COLUMNS - cols
    if missing:
        raise IngestError(
            "CSV is missing required columns: "
            + ", ".join(sorted(missing))
            + ". Required columns are: date, description, amount."
        )


def load_csv(source: Union[str, io.IOBase, "pd.DataFrame"]) -> pd.DataFrame:
    """Load a CSV (path or file-like) and return a normalized DataFrame.

    The returned DataFrame has columns:
        date (datetime64), description (str), amount (float),
        account (str), type ("expense"|"income").
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(source)

    # Normalize column names.
    df.columns = [str(c).strip().lower() for c in df.columns]
    validate_columns(df.columns)

    # Parse dates.
    try:
        df["date"] = df["date"].apply(_parse_date)
    except IngestError:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise IngestError(f"Failed to parse dates: {exc}") from exc

    # Parse amounts.
    df["amount"] = df["amount"].apply(_coerce_amount)

    # Description.
    df["description"] = df["description"].astype(str).str.strip()
    if (df["description"] == "").any():
        raise IngestError("One or more rows have an empty description")

    # Account.
    if "account" not in df.columns:
        df["account"] = "default"
    else:
        df["account"] = df["account"].fillna("default").astype(str)

    # Type column: derive from amount if absent.
    if "type" in df.columns:
        df["type"] = df["type"].astype(str).str.lower().str.strip()
        df.loc[~df["type"].isin(["expense", "income"]), "type"] = df["amount"].apply(
            lambda v: "income" if v > 0 else "expense"
        )
    else:
        df["type"] = df["amount"].apply(lambda v: "income" if v > 0 else "expense")

    df = df.sort_values("date").reset_index(drop=True)
    keep = ["date", "description", "amount", "account", "type"]
    return df[keep]
