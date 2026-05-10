"""Merchants page — top-N merchants with sortable table."""

from __future__ import annotations

import os
import sys

import plotly.express as px
import streamlit as st

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from analytics import top_merchants  # noqa: E402
from storage import load_transactions  # noqa: E402


st.set_page_config(page_title="Merchants - FinSight", layout="wide")
st.title("Top merchants")

df = load_transactions()
if df.empty:
    st.info("No transactions yet.")
    st.stop()

n = st.slider("How many merchants to show", min_value=5, max_value=50, value=10, step=5)
top = top_merchants(df, n=n)

if top.empty:
    st.info("No expense rows to summarize.")
else:
    fig = px.bar(
        top.sort_values("total"),
        x="total",
        y="description",
        orientation="h",
        labels={"total": "Total spent", "description": "Merchant"},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(top, use_container_width=True, hide_index=True)
