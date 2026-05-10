"""Anomalies page — flagged category-months."""

from __future__ import annotations

import os
import sys

import streamlit as st

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from analytics import detect_anomalies  # noqa: E402
from storage import load_transactions  # noqa: E402


st.set_page_config(page_title="Anomalies - FinSight", layout="wide")
st.title("Anomalies")

df = load_transactions()
if df.empty:
    st.info("No transactions yet.")
    st.stop()

z_threshold = st.slider(
    "Flag months whose category total exceeds this many standard deviations",
    min_value=1.0, max_value=4.0, value=1.8, step=0.1,
)

anomalies = detect_anomalies(df, z_threshold=z_threshold)
if anomalies.empty:
    st.success("No anomalies above the current threshold. Try lowering it.")
else:
    st.write(f"Found **{len(anomalies)}** category-months above z={z_threshold:.1f}.")
    for _, row in anomalies.iterrows():
        st.markdown(f"- {row['explanation']}")
    st.dataframe(
        anomalies[["month", "category", "total", "mean", "std", "z"]],
        use_container_width=True,
        hide_index=True,
    )
