"""Trends page — rolling-average daily spend."""

from __future__ import annotations

import os
import sys

import plotly.express as px
import streamlit as st

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from analytics import rolling_average  # noqa: E402
from storage import load_transactions  # noqa: E402


st.set_page_config(page_title="Trends - FinSight", layout="wide")
st.title("Spending trends")

df = load_transactions()
if df.empty:
    st.info("No transactions yet.")
    st.stop()

window = st.radio("Rolling window (days)", options=[7, 30, 90], horizontal=True, index=1)
trend = rolling_average(df, window=int(window))

if trend.empty:
    st.info("Not enough expense data to compute a trend.")
else:
    fig = px.line(
        trend,
        x="date",
        y=["daily_spend", "rolling_avg"],
        labels={"value": "Amount", "date": "Date", "variable": ""},
    )
    fig.update_layout(legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(trend.tail(30), use_container_width=True, hide_index=True)
