"""Categories page — breakdown pie chart plus manual category corrections."""

from __future__ import annotations

import os
import sys

import plotly.express as px
import streamlit as st

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from analytics import category_breakdown  # noqa: E402
from categorize import CATEGORIES  # noqa: E402
from classifier import train_classifier  # noqa: E402
from storage import (  # noqa: E402
    add_override,
    load_transactions,
    update_category,
)


SEED_PATH = os.path.join("data", "training_seed.csv")
MODEL_PATH = os.path.join("data", "model.pkl")


st.set_page_config(page_title="Categories - FinSight", layout="wide")
st.title("Categories")

df = load_transactions()
if df.empty:
    st.info("No transactions yet.")
    st.stop()

breakdown = category_breakdown(df)

col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("Spending by category")
    if breakdown.empty:
        st.info("No expense rows to chart.")
    else:
        fig = px.pie(breakdown, values="total", names="category", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("Category totals")
    st.dataframe(breakdown, use_container_width=True)

st.divider()
st.subheader("Correct a category")
st.caption(
    "Pick a row, choose the right category, and (optionally) save it as a "
    "rule override so future transactions matching the same description get "
    "the same label automatically."
)

view = df[["id", "date", "description", "amount", "category"]].copy()
view["date"] = view["date"].dt.strftime("%Y-%m-%d")
st.dataframe(view, use_container_width=True, hide_index=True)

with st.form("correct"):
    txn_id = st.number_input("Transaction id", min_value=1, step=1)
    new_cat = st.selectbox("New category", CATEGORIES, index=CATEGORIES.index("Other"))
    save_override = st.checkbox(
        "Also save as rule override (matches the exact description in future imports)",
        value=True,
    )
    submitted = st.form_submit_button("Apply correction")
    if submitted:
        if int(txn_id) not in df["id"].astype(int).values:
            st.error("That id is not in the loaded data.")
        else:
            update_category(int(txn_id), new_cat)
            if save_override:
                desc = df.loc[df["id"] == int(txn_id), "description"].iloc[0]
                # Use the literal description as a regex (escaped) so it
                # matches itself but no other strings.
                import re as _re
                add_override(_re.escape(str(desc)), new_cat)
            st.success(f"Updated transaction {int(txn_id)} -> {new_cat}.")

st.divider()
if st.button("Retrain classifier from current data"):
    try:
        # Fold corrected rows back into training so the model learns.
        labeled = df.dropna(subset=["category"])[["description", "category"]]
        train_classifier(SEED_PATH, MODEL_PATH, extra_rows=labeled)
        st.success("Classifier retrained.")
    except Exception as exc:  # pragma: no cover - UI feedback only
        st.error(f"Training failed: {exc}")
