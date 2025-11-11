import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

from app import guess_datetime_and_aqi_columns, coerce_datetime, compute_dataset_overview

st.title("Dataset & Stats")
st.caption("Explore the structure, summary statistics, and key distributions of your dataset.")

if "dataframe" not in st.session_state:
	st.info("Please open the main app (`app.py`) to load a dataset first.")
	st.stop()

df: pd.DataFrame = st.session_state["dataframe"]
dt_col, aqi_col = guess_datetime_and_aqi_columns(df)
df = coerce_datetime(df, dt_col)

overview = compute_dataset_overview(df, dt_col)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{overview['rows']:,}")
c2.metric("Columns", f"{overview['columns']:,}")
c3.metric("Missing (%)", f"{overview['missing_pct']:.2f}%")
c4.metric("Memory", f"{overview['memory_mb']:.2f} MB")

if overview["time_range"] is not None:
	st.caption(f"Time range: {overview['time_range'][0]} → {overview['time_range'][1]}")

st.markdown("### Columns and dtypes")
st.dataframe(df.dtypes.to_frame("dtype"), use_container_width=True)

st.markdown("### Sample")
st.dataframe(df.head(100), use_container_width=True)

st.markdown("### Missing values per column")
miss = df.isna().sum().sort_values(ascending=False).to_frame("missing_count").reset_index().rename(columns={"index": "column"})
st.dataframe(miss, use_container_width=True)

st.markdown("### Key distributions")
num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
sel = st.multiselect("Choose numeric columns to plot", options=num_cols, default=num_cols[:4])
if sel:
	for c in sel:
		fig = px.histogram(df, x=c, nbins=80, title=f"Distribution: {c}", marginal="box")
		st.plotly_chart(fig, use_container_width=True)


