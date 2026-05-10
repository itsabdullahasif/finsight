"""Overview page — KPI cards and monthly income vs expense."""

from __future__ import annotations

import os
import sys

import plotly.express as px
import streamlit as st

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from analytics import compute_kpis, monthly_totals  # noqa: E402
from storage import load_transactions  # noqa: E402


st.set_page_config(page_title="Overview - FinSight", layout="wide")
st.title("Overview")

df = load_transactions()
if df.empty:
    st.info("No transactions yet. Go to the home page to upload a CSV or load sample data.")
    st.stop()

kpis = compute_kpis(df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total income", f"${kpis.total_income:,.2f}")
c2.metric("Total expense", f"${kpis.total_expense:,.2f}")
c3.metric("Net", f"${kpis.net:,.2f}")
c4.metric("Avg daily spend", f"${kpis.avg_daily_spend:,.2f}")

st.subheader("Monthly income vs expense")
monthly = monthly_totals(df)
if monthly.empty:
    st.info("Not enough data to chart.")
else:
    long_df = monthly.melt(
        id_vars="month",
        value_vars=["income", "expense"],
        var_name="kind",
        value_name="amount",
    )
    fig = px.bar(
        long_df,
        x="month",
        y="amount",
        color="kind",
        barmode="group",
        labels={"month": "Month", "amount": "Amount", "kind": "Type"},
    )
    fig.update_layout(legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Net by month")
    net_fig = px.bar(monthly, x="month", y="net", labels={"net": "Net"})
    st.plotly_chart(net_fig, use_container_width=True)
