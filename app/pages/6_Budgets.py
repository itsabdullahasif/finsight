"""Budgets page — set monthly limits and view this month's progress."""

from __future__ import annotations

import os
import sys

import streamlit as st

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from analytics import budget_progress  # noqa: E402
from categorize import CATEGORIES  # noqa: E402
from storage import (  # noqa: E402
    delete_budget,
    load_budgets,
    load_transactions,
    set_budget,
)


st.set_page_config(page_title="Budgets - FinSight", layout="wide")
st.title("Budgets")

df = load_transactions()
budgets = load_budgets()

st.subheader("Set or update a monthly budget")
with st.form("budget_form"):
    cat = st.selectbox("Category", CATEGORIES)
    limit = st.number_input("Monthly limit ($)", min_value=0.0, value=200.0, step=10.0)
    col_a, col_b = st.columns(2)
    save = col_a.form_submit_button("Save budget")
    remove = col_b.form_submit_button("Remove budget")
    if save:
        set_budget(cat, float(limit))
        st.success(f"Saved {cat} budget at ${limit:,.2f} / month.")
    if remove:
        delete_budget(cat)
        st.info(f"Removed {cat} budget.")

st.divider()
st.subheader("This month's progress")

budgets = load_budgets()
if not budgets:
    st.info("No budgets set yet — add one above.")
else:
    progress = budget_progress(df, budgets)
    if progress.empty:
        st.info("No data for the current month.")
    else:
        for _, row in progress.iterrows():
            label = (
                f"**{row['category']}** — ${row['spent']:,.2f} of "
                f"${row['limit']:,.2f} ({row['pct']:.0f}%)"
            )
            st.markdown(label)
            st.progress(min(row["pct"] / 100.0, 1.0))
            if row["pct"] >= 100:
                st.warning(f"Over budget on {row['category']} this month.")
        st.dataframe(progress, use_container_width=True, hide_index=True)
