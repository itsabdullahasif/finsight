"""FinSight — main Streamlit entry point.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import io
import os
import sys

import pandas as pd
import streamlit as st

# Make sibling modules importable when Streamlit launches us as a script.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from categorize import apply_rules  # noqa: E402
from classifier import categorize_dataframe, train_classifier  # noqa: E402
from ingest import IngestError, load_csv  # noqa: E402
from storage import (  # noqa: E402
    clear_all,
    init_db,
    insert_transactions,
    load_overrides,
    load_transactions,
    transaction_count,
)


SAMPLE_PATH = os.path.join("data", "sample_transactions.csv")
SEED_PATH = os.path.join("data", "training_seed.csv")
MODEL_PATH = os.path.join("data", "model.pkl")


st.set_page_config(
    page_title="FinSight",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def cached_transactions() -> pd.DataFrame:
    return load_transactions()


def _ingest_and_store(df: pd.DataFrame, source_label: str) -> int:
    overrides = load_overrides()
    categorized = categorize_dataframe(
        df, rule_fn=apply_rules, overrides=overrides,
        seed_path=SEED_PATH, model_path=MODEL_PATH,
    )
    n = insert_transactions(categorized, source_file=source_label)
    cached_transactions.clear()
    return n


def main() -> None:
    init_db()

    st.title("FinSight")
    st.caption("Personal expense analytics — drop in a CSV, get insights.")

    with st.sidebar:
        st.header("Pages")
        st.markdown(
            "- **Overview** — KPIs and monthly income vs expense\n"
            "- **Categories** — pie chart and manual corrections\n"
            "- **Merchants** — top spend by merchant\n"
            "- **Trends** — rolling-average daily spend\n"
            "- **Anomalies** — months that deviate from your norm\n"
            "- **Budgets** — set monthly limits and watch progress"
        )
        st.divider()
        if st.button("Reset all data", type="secondary"):
            clear_all()
            cached_transactions.clear()
            st.success("Database cleared.")

    st.subheader("Load transactions")
    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        upload = st.file_uploader(
            "Upload a CSV with columns: date, description, amount (account/type optional)",
            type=["csv"],
        )
        if upload is not None:
            try:
                raw = load_csv(io.BytesIO(upload.getvalue()))
                count = _ingest_and_store(raw, source_label=upload.name)
                st.success(f"Imported {count} transactions from {upload.name}.")
            except IngestError as exc:
                st.error(f"Could not parse CSV: {exc}")

    with col2:
        if st.button("Use sample data"):
            if not os.path.exists(SAMPLE_PATH):
                st.error(f"Sample file missing: {SAMPLE_PATH}")
            else:
                try:
                    raw = load_csv(SAMPLE_PATH)
                    count = _ingest_and_store(raw, source_label="sample_transactions.csv")
                    st.success(f"Loaded {count} sample transactions.")
                except IngestError as exc:
                    st.error(f"Could not parse sample CSV: {exc}")

    with col3:
        if st.button("Re-train classifier"):
            try:
                train_classifier(SEED_PATH, MODEL_PATH)
                st.success("Classifier retrained.")
            except Exception as exc:  # pragma: no cover - UI feedback only
                st.error(f"Training failed: {exc}")

    st.divider()
    n = transaction_count()
    st.metric("Transactions stored", f"{n:,}")
    if n == 0:
        st.info("No transactions yet. Upload a CSV or click 'Use sample data' to begin.")
        return

    df = cached_transactions()
    st.write(f"Date range: **{df['date'].min().date()}** to **{df['date'].max().date()}**.")
    st.dataframe(df.tail(20), use_container_width=True)


if __name__ == "__main__":
    main()
