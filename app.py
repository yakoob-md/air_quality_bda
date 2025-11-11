import os
import io
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import folium
from streamlit_folium import st_folium
import plotly.figure_factory as ff
import json
from glob import glob
import re

# ----------------------------
# App-wide configuration
# ----------------------------
st.set_page_config(
	page_title="Air Quality Insights & Modeling",
	page_icon="🌫️",
	layout="wide",
	initial_sidebar_state="expanded",
)

# ----------------------------
# Helpers
# ----------------------------
ASSETS_DIRS = {
	"folium_maps": Path("folium_maps"),
	"info_pics": Path("info_pics"),
	"datasets": Path("dataset_normal"),
	"air_quality_data": Path("air_quality_data"),
}

DEFAULT_DATASET = Path("final_data_cleaned.csv")
MODEL_PATH = Path("aqi_rf_model.joblib")
FEATURES_PATH = Path("aqi_model_features.csv")
ARTIFACTS_PATH = Path("aqi_model_artifacts.joblib")  # Saved model from prediction_download_data.ipynb


@st.cache_data(ttl=600)
def list_files_in_dir(directory: Path, extensions: Optional[Tuple[str, ...]] = None) -> List[Path]:
	if not directory.exists():
		return []
	all_files = [p for p in sorted(directory.iterdir()) if p.is_file()]
	if extensions:
		return [p for p in all_files if p.suffix.lower() in extensions]
	return all_files


def guess_datetime_and_aqi_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
	aqi_col = next((c for c in df.columns if str(c).strip().lower() == "aqi"), None)

	# Try to find a datetime-like column
	dt_candidates = []

	def parse_datetime_flexible(series: pd.Series) -> Optional[pd.Series]:
		# Try common unambiguous formats first to avoid warnings
		common_formats = [
			"%Y-%m-%d",
			"%Y-%m-%d %H:%M",
			"%Y-%m-%d %H:%M:%S",
			"%d/%m/%Y",
			"%d/%m/%Y %H:%M",
			"%d/%m/%Y %H:%M:%S",
			"%m/%d/%Y",
			"%m/%d/%Y %H:%M",
			"%m/%d/%Y %H:%M:%S",
		]
		for fmt in common_formats:
			try:
				parsed = pd.to_datetime(series, format=fmt, errors="coerce")
				if parsed.notna().mean() > 0.5:
					return parsed
			except Exception:
				continue
		# Fallback generic parse without dayfirst to silence warnings
		try:
			parsed = pd.to_datetime(series, errors="coerce")
			if parsed.notna().mean() > 0.5:
				return parsed
		except Exception:
			pass
		return None

	for c in df.columns:
		series = df[c]
		if pd.api.types.is_datetime64_any_dtype(series):
			dt_candidates.append(c)
		else:
			parsed = parse_datetime_flexible(series)
			if parsed is not None:
				dt_candidates.append(c)
	dt_col = dt_candidates[0] if dt_candidates else None
	return dt_col, aqi_col


def coerce_datetime(df: pd.DataFrame, dt_col: Optional[str]) -> pd.DataFrame:
	if dt_col is None:
		return df
	if not pd.api.types.is_datetime64_any_dtype(df[dt_col]):
		df = df.copy()
		# Use the same flexible parsing as above
		series = df[dt_col]
		parsed = None
		for fmt in ["%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S",
		            "%d/%m/%Y", "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S",
		            "%m/%d/%Y", "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S"]:
			try:
				p = pd.to_datetime(series, format=fmt, errors="coerce")
				if p.notna().mean() > 0.5:
					parsed = p
					break
			except Exception:
				continue
		if parsed is None:
			parsed = pd.to_datetime(series, errors="coerce")
		df[dt_col] = parsed
	return df


def detect_pollutant_columns(df: pd.DataFrame, aqi_col: Optional[str]) -> List[str]:
	lower_cols = {str(c).lower(): c for c in df.columns}
	candidates = []
	for c in df.columns:
		cl = str(c).lower()
		if cl == (aqi_col or "").lower():
			continue
		if cl in {"pm2_5", "pm25", "pm10", "no2", "so2", "co", "o3"} or cl.startswith(("pm", "no2", "so2", "co", "o3")):
			candidates.append(c)
	return candidates


def compute_dataset_overview(df: pd.DataFrame, dt_col: Optional[str]) -> Dict[str, object]:
	mem_mb = df.memory_usage(deep=True).sum() / (1024**2)
	missing_pct = (df.isna().sum().sum() / (df.shape[0] * max(df.shape[1], 1))) * 100 if df.size else 0.0
	time_range = None
	if dt_col and dt_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[dt_col]):
		valid = df[dt_col].dropna()
		if not valid.empty:
			time_range = (valid.min(), valid.max())
	return {
		"rows": df.shape[0],
		"columns": df.shape[1],
		"memory_mb": mem_mb,
		"missing_pct": missing_pct,
		"time_range": time_range,
	}


@st.cache_data(ttl=600)
def load_dataframe_from_path(path: Path) -> pd.DataFrame:
	if not path.exists():
		raise FileNotFoundError(f"File not found: {path}")
	if path.suffix.lower() == ".csv":
		return pd.read_csv(path)
	# Fallback try read_csv for unknown text
	try:
		return pd.read_csv(path)
	except Exception as e:
		raise ValueError(f"Unsupported file format for {path.name}: {e}")


def header():
	col1, col2 = st.columns([1, 5])
	with col1:
		st.image("https://img.icons8.com/?size=100&id=41637&format=png&color=6E56CF", width=64)
	with col2:
		st.title("Air Quality Insights & Modeling")
		st.caption("Dynamic EDA, interactive maps, and predictive modeling for AQI datasets")


def sidebar_dataset_selector() -> pd.DataFrame:
	st.sidebar.subheader("Dataset")
	default_info = []
	if DEFAULT_DATASET.exists():
		default_info.append(f"Detected default: {DEFAULT_DATASET.name}")
	if ASSETS_DIRS["datasets"].exists():
		default_info.append(f"Folder: {ASSETS_DIRS['datasets'].as_posix()}")
	if default_info:
		st.sidebar.caption(" • ".join(default_info))

	source_choice = st.sidebar.radio(
		"Choose data source",
		["Use default dataset", "Pick a file from folders", "Upload CSV"],
		index=0 if DEFAULT_DATASET.exists() else 1,
	)

	df: Optional[pd.DataFrame] = None
	chosen_path: Optional[Path] = None

	if source_choice == "Use default dataset":
		if DEFAULT_DATASET.exists():
			chosen_path = DEFAULT_DATASET
			df = load_dataframe_from_path(DEFAULT_DATASET)
		else:
			st.sidebar.warning("Default dataset not found. Please pick a file or upload.")
	elif source_choice == "Pick a file from folders":
		all_candidates = []
		for label, d in ASSETS_DIRS.items():
			if d.exists():
				for p in list_files_in_dir(d, extensions=(".csv",)):
					all_candidates.append(p)
		if DEFAULT_DATASET.exists():
			all_candidates.insert(0, DEFAULT_DATASET)
		display_names = [p.as_posix() for p in all_candidates]
		if not display_names:
			st.sidebar.info("No CSV files found. Upload a CSV instead.")
		else:
			selection = st.sidebar.selectbox("Select a CSV file", display_names)
			if selection:
				chosen_path = Path(selection)
				df = load_dataframe_from_path(chosen_path)
	else:
		uploaded = st.sidebar.file_uploader("Upload a CSV", type=["csv"])
		if uploaded is not None:
			content = uploaded.read()
			df = pd.read_csv(io.BytesIO(content))
			chosen_path = Path(uploaded.name)

	if df is None:
		st.stop()

	st.sidebar.success(f"Loaded: {chosen_path.name if chosen_path else 'Uploaded data'}")
	return df


def render_overview(df: pd.DataFrame):
	st.subheader("Overview")
	dt_col, aqi_col = guess_datetime_and_aqi_columns(df)
	df = coerce_datetime(df, dt_col)

	overview = compute_dataset_overview(df, dt_col)
	k1, k2, k3, k4 = st.columns(4)
	k1.metric("Rows", f"{overview['rows']:,}")
	k2.metric("Columns", f"{overview['columns']:,}")
	k3.metric("Missing (%)", f"{overview['missing_pct']:.2f}%")
	k4.metric("Memory", f"{overview['memory_mb']:.2f} MB")

	if overview["time_range"] is not None:
		st.caption(f"Time range: {overview['time_range'][0]} → {overview['time_range'][1]}")

	st.markdown("### Peek at data")
	st.dataframe(df.head(50), use_container_width=True)

	if aqi_col:
		st.markdown("### Quick AQI stats")
		stats = df[aqi_col].dropna().describe().to_frame("AQI").reset_index()
		st.dataframe(stats, use_container_width=True)
	else:
		st.info("No 'AQI' column detected. You can still explore patterns and maps.")

	# Pollutant correlations visual
	if aqi_col:
		pollutants = detect_pollutant_columns(df, aqi_col)
		if pollutants:
			st.markdown("### Pollutant correlations with AQI")
			num_df = df[[aqi_col] + pollutants].copy()
			for c in num_df.columns:
				num_df[c] = pd.to_numeric(num_df[c], errors="coerce")
			corr = num_df.corr()[aqi_col].drop(labels=[aqi_col]).abs().sort_values(ascending=False)
			corr_df = corr.to_frame("abs_corr").reset_index().rename(columns={"index": "feature"})
			bar = px.bar(corr_df.head(8), x="abs_corr", y="feature", orientation="h", title="Top correlations with AQI")
			bar.update_layout(yaxis={"categoryorder": "total ascending"})
			st.plotly_chart(bar, use_container_width=True)

	# Downloadable concise report
	report_lines = []
	report_lines.append("# Dataset Report")
	report_lines.append("")
	report_lines.append(f"- Rows: {overview['rows']:,}")
	report_lines.append(f"- Columns: {overview['columns']:,}")
	report_lines.append(f"- Missing (%): {overview['missing_pct']:.2f}%")
	if overview["time_range"] is not None:
		report_lines.append(f"- Time range: {overview['time_range'][0]} → {overview['time_range'][1]}")
	if aqi_col:
		aqi_series = pd.to_numeric(df[aqi_col], errors="coerce").dropna()
		report_lines.append("")
		report_lines.append("## AQI Summary")
		if not aqi_series.empty:
			mean_v = float(aqi_series.mean())
			std_v = float(aqi_series.std())
			min_v = float(aqi_series.min())
			max_v = float(aqi_series.max())
			report_lines.append(f"- mean: {mean_v:.2f}, std: {std_v:.2f}, min: {min_v:.2f}, max: {max_v:.2f}")
		else:
			report_lines.append("- AQI stats unavailable (no numeric values found)")
	if aqi_col and pollutants:
		num_df = df[[aqi_col] + pollutants].copy()
		for c in num_df.columns:
			num_df[c] = pd.to_numeric(num_df[c], errors="coerce")
		corr = num_df.corr()[aqi_col].drop(labels=[aqi_col]).abs().sort_values(ascending=False)
		top = corr.head(5)
		report_lines.append("")
		report_lines.append("## Top correlated pollutants with AQI")
		for idx, val in top.items():
			report_lines.append(f"- {idx}: {val:.3f}")
	report_md = "\n".join(report_lines)
	# Download buttons removed per request


def render_maps():
	st.subheader("Interactive Folium maps")
	maps_dir = ASSETS_DIRS["folium_maps"]
	if not maps_dir.exists():
		st.info("No folium maps folder found.")
		return
	html_maps = list_files_in_dir(maps_dir, extensions=(".html",))
	if not html_maps:
		st.info("No map HTML files found in 'folium_maps'.")
		return
	choices = [p.name for p in html_maps]
	choice = st.selectbox("Choose a map to view", choices)
	selected = next((p for p in html_maps if p.name == choice), None)
	if selected:
		html = selected.read_text(encoding="utf-8", errors="ignore")
		st.components.v1.html(html, height=700, scrolling=True)
		st.caption("Use mouse/touch to pan and zoom. Layer controls and popups are interactive.")

	st.markdown("---")
	st.subheader("Generate Delhi region circles map (all pollutants)")
	st.caption("Creates a simple map with circles for North, South, East, West, and Central Delhi. Circle radius and color reflect pollutant/AQI levels when available.")
	if st.button("Generate region map"):
		fig_map = generate_quadrant_map()
		if fig_map is not None:
			st_data = st_folium(fig_map, height=700, use_container_width=True)
			# Save to disk for reuse
			try:
				out = ASSETS_DIRS["folium_maps"] / "generated_region_all_pollutants.html"
				out.parent.mkdir(parents=True, exist_ok=True)
				fig_map.save(out.as_posix())
				st.caption(f"Saved to `{out}`")
			except Exception as e:
				st.warning(f"Could not save generated map: {e}")
		else:
			st.info("Could not compute region metrics from the current dataset; created a base map instead.")


def render_gallery():
	st.subheader("Reports and figures")
	pics_dir = ASSETS_DIRS["info_pics"]
	if not pics_dir.exists():
		st.info("No 'info_pics' directory found.")
		return
	imgs = list_files_in_dir(pics_dir, extensions=(".png", ".jpg", ".jpeg", ".webp"))
	if not imgs:
		st.info("No figures found in 'info_pics'.")
		return
	grid_cols = st.slider("Columns", 2, 5, 3, help="Change layout columns for the gallery")
	for i in range(0, len(imgs), grid_cols):
		cols = st.columns(grid_cols)
		for j, col in enumerate(cols):
			idx = i + j
			if idx < len(imgs):
				with col:
					st.image(str(imgs[idx]), use_column_width=True, caption=imgs[idx].name)


def generate_quadrant_map() -> Optional[folium.Map]:
	# Define region centers for Delhi
	regions = {
		"North Delhi":  (28.7500, 77.2000),
		"South Delhi":  (28.4800, 77.2000),
		"East Delhi":   (28.6400, 77.3200),
		"West Delhi":   (28.6400, 77.0400),
		"Central Delhi":(28.6139, 77.2090),
	}
	# Try to derive AQI or pollutant composite from current df if available
	df = st.session_state.get("dataframe", None)
	dt_col, aqi_col = (None, None)
	if isinstance(df, pd.DataFrame):
		dt_col, aqi_col = guess_datetime_and_aqi_columns(df)
		df = coerce_datetime(df, dt_col)
		pollutants = detect_pollutant_columns(df, aqi_col)
	else:
		pollutants = []

	def compute_level() -> float:
		if isinstance(df, pd.DataFrame):
			if aqi_col and aqi_col in df.columns:
				return float(pd.to_numeric(df[aqi_col], errors="coerce").dropna().mean())
			if pollutants:
				num_df = df[pollutants].apply(pd.to_numeric, errors="coerce")
				return float(num_df.mean(axis=1).dropna().mean())
		return 100.0  # fallback nominal

	level = compute_level()
	# map color scaling (light tints)
	def color_for_value(v: float) -> str:
		if v < 100: return "#b3e5fc"   # light blue
		if v < 200: return "#c8e6c9"   # light green
		if v < 300: return "#fff9c4"   # light yellow
		if v < 400: return "#ffe0b2"   # light orange
		return "#ffcdd2"               # light red

	m = folium.Map(location=[28.6139, 77.2090], zoom_start=10, tiles="cartodbpositron")
	for name, (lat, lon) in regions.items():
		radius = max(300, min(1500, level * 3))  # gentle scaling
		color = color_for_value(level)
		folium.Circle(
			location=(lat, lon),
			radius=radius,
			color=color,
			fill=True,
			fill_opacity=0.45,
			popup=f"{name}: level ~ {level:.1f}",
		).add_to(m)
	return m


def render_source_factors(main_df: pd.DataFrame):
	st.subheader("Source Factors: Industrial, Vehicle, Construction, etc.")
	ds_dir = ASSETS_DIRS["datasets"]
	files = list_files_in_dir(ds_dir, extensions=(".csv",)) if ds_dir.exists() else []
	if not files:
		st.info("No datasets found in `dataset_normal`.")
		return
	choices = [p.name for p in files]
	sel = st.selectbox("Select a dataset from dataset_normal", choices)
	path = next((p for p in files if p.name == sel), None)
	if path is None:
		return

	df2 = load_dataframe_from_path(path)
	dt2, _ = guess_datetime_and_aqi_columns(df2)
	df2 = coerce_datetime(df2, dt2)

	# Summary
	ov = compute_dataset_overview(df2, dt2)
	c1, c2, c3, c4 = st.columns(4)
	c1.metric("Rows", f"{ov['rows']:,}")
	c2.metric("Columns", f"{ov['columns']:,}")
	c3.metric("Missing (%)", f"{ov['missing_pct']:.2f}%")
	c4.metric("Memory", f"{ov['memory_mb']:.2f} MB")
	if ov["time_range"] is not None:
		st.caption(f"Time range: {ov['time_range'][0]} → {ov['time_range'][1]}")

	# Determine numeric columns
	num_cols = [c for c in df2.columns if pd.api.types.is_numeric_dtype(df2[c])]
	if not num_cols:
		st.info("No numeric columns detected for analysis in this dataset.")
		return

	# Top variability features (variance)
	vars_series = pd.Series({c: float(pd.to_numeric(df2[c], errors="coerce").var()) for c in num_cols})
	vars_top = vars_series.sort_values(ascending=False).head(8).reset_index()
	vars_top.columns = ["feature", "variance"]
	st.markdown("### Highest variability features")
	st.plotly_chart(px.bar(vars_top, x="variance", y="feature", orientation="h", title="Top variance"), use_container_width=True)

	# Correlation heatmap (within dataset)
	st.markdown("### Internal correlations")
	num_df2 = df2[num_cols].apply(pd.to_numeric, errors="coerce")
	corr2 = num_df2.corr()
	heat = px.imshow(corr2, color_continuous_scale="RdBu", zmin=-1, zmax=1, title="Correlation heatmap")
	st.plotly_chart(heat, use_container_width=True)

	# Correlate with main AQI/pollutants if possible (time aligned)
	st.markdown("### Relation to AQI/pollutants (time-aligned)")
	dt_main, aqi_main = guess_datetime_and_aqi_columns(main_df)
	main_df = coerce_datetime(main_df, dt_main)
	pollutants_main = detect_pollutant_columns(main_df, aqi_main)
	target_cols = ([aqi_main] if aqi_main else []) + pollutants_main
	target_cols = [c for c in target_cols if c in main_df.columns]

	if dt2 and dt_main and target_cols:
		# resample daily means for stable alignment
		left = df2[[dt2] + num_cols].dropna(subset=[dt2]).copy()
		# ensure numeric for left numeric columns (already numeric by selection, but coerce to be safe)
		for c in num_cols:
			left[c] = pd.to_numeric(left[c], errors="coerce")

		right = main_df[[dt_main] + target_cols].dropna(subset=[dt_main]).copy()
		# coerce potential object targets to numeric
		for c in target_cols:
			right[c] = pd.to_numeric(right[c], errors="coerce")
		left["__date"] = left[dt2].dt.floor("D")
		right["__date"] = right[dt_main].dt.floor("D")
		left_g = left.groupby("__date")[num_cols].mean(numeric_only=True).reset_index()
		right_g = right.groupby("__date")[target_cols].mean(numeric_only=True).reset_index()
		merged = pd.merge(left_g, right_g, on="__date", how="inner")
		if not merged.empty:
			# correlations to AQI or pollutants
			num_merge = merged.drop(columns=["__date"]).apply(pd.to_numeric, errors="coerce")
			corrm = num_merge.corr()
			top_pairs = []
			for c in num_cols:
				for t in target_cols:
					if c in corrm.index and t in corrm.columns:
						val = float(corrm.loc[c, t])
						top_pairs.append((c, t, abs(val), val))
			top_pairs.sort(key=lambda x: x[2], reverse=True)
			top_pairs = top_pairs[:8]
			if top_pairs:
				bar_df = pd.DataFrame({
					"feature": [f"{a} ↔ {b}" for a, b, _, _ in top_pairs],
					"abs_corr": [c for _, _, c, _ in top_pairs],
					"signed_corr": [s for _, _, _, s in top_pairs],
				})
				bar = px.bar(bar_df, x="abs_corr", y="feature", orientation="h", title="Top correlations with AQI/pollutants (daily)")
				st.plotly_chart(bar, use_container_width=True)
			else:
				st.info("No overlapping numeric columns to correlate.")
		else:
			st.info("No overlapping dates after daily alignment.")
	else:
		st.info("Could not align with main AQI/pollutants (missing datetime or targets).")

	# Simple source attribution guide (rule-of-thumb)
	st.markdown("### Likely source attribution (rule-of-thumb)")
	attrib_text = [
		"- PM2.5 / PM10: traffic emissions, road dust, construction, biomass burning.",
		"- NO2: vehicular and industrial combustion.",
		"- SO2: industrial processes, coal-based power.",
		"- CO: incomplete combustion (vehicular, residential biomass).",
		"- O3: secondary pollutant (NOx + VOCs + sunlight).",
	]
	for line in attrib_text:
		st.write(line)

	# Download buttons removed per request


def get_pollution_source(pollutant_values: Dict[str, float], importance_weights: Optional[Dict[str, float]] = None) -> Dict:
	"""
	Determine pollution sources based on pollutant levels dynamically.
	Uses relative pollutant concentrations and patterns to identify dominant sources.
	Based on pollutant source reference table.
	"""
	pollutants_list = ['pm2_5', 'pm10', 'no2', 'so2', 'co', 'o3']
	
	# Get pollutant values
	pm25 = pollutant_values.get('pm2_5', 0)
	pm10 = pollutant_values.get('pm10', 0)
	no2 = pollutant_values.get('no2', 0)
	so2 = pollutant_values.get('so2', 0)
	co = pollutant_values.get('co', 0)
	o3 = pollutant_values.get('o3', 0)
	
	# Typical thresholds for Delhi (μg/m³) - used for relative comparison
	thresholds = {
		'pm2_5': 60,   # Moderate threshold
		'pm10': 100,   # Moderate threshold
		'no2': 80,     # Moderate threshold
		'so2': 50,     # Moderate threshold
		'co': 2000,    # Moderate threshold (μg/m³)
		'o3': 100      # Moderate threshold
	}
	
	# Calculate relative excess (how much above threshold, normalized)
	def relative_excess(val, threshold):
		if threshold == 0:
			return 0
		return max(0, (val - threshold) / threshold) if val > threshold else val / threshold
	
	pm25_excess = relative_excess(pm25, thresholds['pm2_5'])
	pm10_excess = relative_excess(pm10, thresholds['pm10'])
	no2_excess = relative_excess(no2, thresholds['no2'])
	so2_excess = relative_excess(so2, thresholds['so2'])
	co_excess = relative_excess(co, thresholds['co'])
	o3_excess = relative_excess(o3, thresholds['o3'])
	
	# Calculate ratios
	pm25_pm10_ratio = pm25 / pm10 if pm10 > 0 else 0
	no2_so2_ratio = no2 / so2 if so2 > 0 else 0
	
	# Initialize source contributions
	source_contribution = {
		'industrial': 0.0,
		'vehicular': 0.0,
		'stubble_burning': 0.0,
		'residential': 0.0,
		'construction_dust': 0.0,
		'secondary_formation': 0.0
	}
	
	# 1. INDUSTRIAL (Primary indicator: SO₂ - coal, industry)
	# High SO₂ strongly indicates industrial sources
	if so2_excess > 0.5:  # SO₂ significantly above threshold
		source_contribution['industrial'] += so2_excess * 0.8  # Strong indicator
	if no2_excess > 0.3 and so2_excess > 0.2:
		# NO₂ + SO₂ together suggest industrial emissions
		source_contribution['industrial'] += (no2_excess + so2_excess) * 0.4
	if pm25_excess > 0.3 and so2_excess > 0.2:
		# PM2.5 with SO₂ suggests industrial processes
		source_contribution['industrial'] += pm25_excess * 0.3
	if pm10_excess > 0.3 and so2_excess > 0.2:
		source_contribution['industrial'] += pm10_excess * 0.25
	
	# 2. VEHICULAR (Primary indicators: CO, NO₂ - traffic)
	# High CO strongly indicates vehicular emissions
	if co_excess > 0.5:  # CO significantly above threshold
		source_contribution['vehicular'] += co_excess * 0.7  # Strong indicator
	if no2_excess > 0.4 and co_excess > 0.3:
		# NO₂ + CO together strongly suggest traffic
		source_contribution['vehicular'] += (no2_excess + co_excess) * 0.5
	if pm25_excess > 0.3 and co_excess > 0.2:
		# PM2.5 with CO suggests vehicle exhaust
		source_contribution['vehicular'] += pm25_excess * 0.3
	if pm10_excess > 0.2 and co_excess > 0.2:
		# PM10 with CO suggests road dust + traffic
		source_contribution['vehicular'] += pm10_excess * 0.2
	
	# 3. CONSTRUCTION DUST (Primary indicator: High PM10 relative to PM2.5)
	# PM10 dominant, low other pollutants
	if pm10_excess > 0.4 and pm25_pm10_ratio < 0.6:
		# High PM10, low PM2.5/PM10 ratio = construction/road dust
		source_contribution['construction_dust'] += pm10_excess * 0.6
	if pm10_excess > pm25_excess * 1.5 and so2_excess < 0.2 and co_excess < 0.3:
		# PM10 much higher than PM2.5, low industrial/vehicular indicators
		source_contribution['construction_dust'] += (pm10_excess - pm25_excess) * 0.5
	
	# 4. STUBBLE BURNING (Primary indicators: High PM2.5, PM10, especially in combination)
	# High PM with low SO₂ and moderate CO suggests biomass burning
	if pm25_excess > 0.5 and pm10_excess > 0.4:
		if so2_excess < 0.3:  # Not industrial
			source_contribution['stubble_burning'] += (pm25_excess + pm10_excess) * 0.4
	if pm25_excess > 0.6 and co_excess > 0.2 and so2_excess < 0.2:
		# Very high PM2.5 with some CO, low SO₂ = biomass burning
		source_contribution['stubble_burning'] += pm25_excess * 0.5
	
	# 5. RESIDENTIAL (Primary indicators: CO, PM2.5 - cooking, heating, waste burning)
	# Moderate CO with PM, low industrial indicators
	if co_excess > 0.3 and so2_excess < 0.3 and no2_excess < 0.4:
		source_contribution['residential'] += co_excess * 0.4
	if pm25_excess > 0.3 and co_excess > 0.2 and so2_excess < 0.2:
		# PM2.5 with CO, not industrial = residential burning
		source_contribution['residential'] += pm25_excess * 0.3
	
	# 6. SECONDARY FORMATION (Primary indicator: O₃ - formed from NOx + VOCs)
	# High O₃ indicates secondary formation
	if o3_excess > 0.5:
		source_contribution['secondary_formation'] += o3_excess * 0.6
	if o3_excess > 0.3 and no2_excess > 0.3:
		# O₃ with NO₂ suggests photochemical formation
		source_contribution['secondary_formation'] += (o3_excess + no2_excess) * 0.3
	
	# Normalize to percentages
	total_contribution = sum(source_contribution.values())
	if total_contribution > 0:
		source_contribution = {k: v/total_contribution for k, v in source_contribution.items()}
	else:
		# If no clear indicators, default to moderate distribution
		source_contribution = {k: 1.0/6 for k in source_contribution.keys()}
	
	# Determine primary and secondary sources
	sorted_sources = sorted(source_contribution.items(), key=lambda x: x[1], reverse=True)
	source_contribution['primary_source'] = sorted_sources[0][0] if sorted_sources else 'unknown'
	source_contribution['secondary_source'] = sorted_sources[1][0] if len(sorted_sources) > 1 else 'unknown'
	
	# Add ratios
	source_contribution['pm25_pm10_ratio'] = pm25_pm10_ratio
	source_contribution['no2_so2_ratio'] = no2_so2_ratio
	
	return source_contribution


@st.cache_resource
def load_aqi_predictor():
	"""Load the saved AQI predictor model artifacts"""
	if not ARTIFACTS_PATH.exists():
		return None
	try:
		artifacts = joblib.load(ARTIFACTS_PATH)
		return {
			'model': artifacts['model'],
			'scaler': artifacts['scaler'],
			'feature_columns': artifacts['feature_columns'],
			'importance_weights': artifacts['importance_weights']
		}
	except Exception as e:
		st.error(f"Error loading model: {e}")
		return None


def predict_aqi_from_input(input_data: Dict, artifacts: Dict) -> Dict:
	"""Predict AQI and analyze sources from input pollutant values"""
	required_pollutants = ['pm2_5', 'pm10', 'no2', 'so2', 'co', 'o3']
	
	# Create feature vector
	features = pd.DataFrame([input_data])
	
	# Add temporal features if datetime provided
	if 'date-time' in input_data and input_data['date-time']:
		try:
			dt = pd.to_datetime(input_data['date-time'])
			features['hour'] = dt.hour
			features['is_weekend'] = int(dt.dayofweek in [5, 6])
		except:
			features['hour'] = 12
			features['is_weekend'] = 0
	else:
		features['hour'] = 12
		features['is_weekend'] = 0
	
	# Set lag and rolling features to current values (for single prediction)
	for p in required_pollutants:
		val = input_data.get(p, 0)
		features[f'{p}_lag1'] = val
		features[f'{p}_lag3'] = val
		features[f'{p}_rolling_mean_3h'] = val
		features[f'{p}_rolling_mean_6h'] = val
	
	# Calculate ratios
	pm10_val = input_data.get('pm10', 1.0)
	so2_val = input_data.get('so2', 1.0)
	features['pm25_pm10_ratio'] = input_data.get('pm2_5', 0) / pm10_val if pm10_val > 0 else 0
	features['no2_so2_ratio'] = input_data.get('no2', 0) / so2_val if so2_val > 0 else 0
	
	# Ensure all feature columns exist and are in correct order
	feature_columns = artifacts['feature_columns']
	missing_cols = [col for col in feature_columns if col not in features.columns]
	if missing_cols:
		for col in missing_cols:
			features[col] = 0
	
	# Reorder to match training feature order (must match exactly)
	features_ordered = features[feature_columns].copy()
	
	# Scale and predict
	features_scaled = artifacts['scaler'].transform(features_ordered)
	aqi_pred = artifacts['model'].predict(features_scaled)[0]
	
	# Get source analysis
	pollutant_dict = {p: input_data.get(p, 0) for p in required_pollutants}
	# Extract importance weights for pollutants only (first 6 should be the basic pollutants)
	importance_dict = {}
	if 'importance_weights' in artifacts and artifacts['importance_weights'] is not None:
		if isinstance(artifacts['importance_weights'], dict):
			importance_dict = artifacts['importance_weights']
		else:
			# If it's a list/array, map to pollutants
			weights_list = list(artifacts['importance_weights']) if hasattr(artifacts['importance_weights'], '__iter__') else []
			if len(weights_list) >= len(required_pollutants):
				importance_dict = {p: float(weights_list[i]) for i, p in enumerate(required_pollutants)}
	else:
		importance_dict = {p: 1.0 for p in required_pollutants}
	
	source_analysis = get_pollution_source(pollutant_dict, importance_dict)
	
	# Prepare response
	return {
		'aqi': round(float(aqi_pred), 1),
		'source_breakdown': {
			k: round(v * 100, 1) for k, v in source_analysis.items()
			if k not in ['primary_source', 'secondary_source', 'pm25_pm10_ratio', 'no2_so2_ratio']
		},
		'primary_source': source_analysis['primary_source'].replace('_', ' ').title(),
		'secondary_source': source_analysis['secondary_source'].replace('_', ' ').title(),
		'pollutant_ratios': {
			'pm25_pm10': round(source_analysis['pm25_pm10_ratio'], 3),
			'no2_so2': round(source_analysis['no2_so2_ratio'], 3)
		}
	}


def render_aqi_predictor():
	"""Render the AQI prediction page using saved model"""
	st.subheader("AQI Predictor & Pollution Source Analysis")
	st.caption("Enter pollutant values to predict AQI and analyze pollution sources. Uses the saved Random Forest model from prediction_download_data.ipynb")
	
	artifacts = load_aqi_predictor()
	if artifacts is None:
		st.error("⚠️ Model not found. Please run `prediction_download_data.ipynb` to train and save the model first.")
		st.info("The model file `aqi_model_artifacts.joblib` should be in the project root directory.")
		return
	
	st.success("✓ Model loaded successfully! (Random Forest with pollution source analysis)")
	
	# Input form
	with st.form("aqi_prediction_form"):
		st.markdown("### Enter Pollutant Values (μg/m³)")
		col1, col2 = st.columns(2)
		
		with col1:
			pm25 = st.number_input("PM2.5", min_value=0.0, value=150.0, step=1.0, help="Fine particulate matter")
			pm10 = st.number_input("PM10", min_value=0.0, value=200.0, step=1.0, help="Coarse particulate matter")
			no2 = st.number_input("NO₂", min_value=0.0, value=60.0, step=1.0, help="Nitrogen dioxide")
		
		with col2:
			so2 = st.number_input("SO₂", min_value=0.0, value=40.0, step=1.0, help="Sulfur dioxide")
			co = st.number_input("CO", min_value=0.0, value=1500.0, step=10.0, help="Carbon monoxide")
			o3 = st.number_input("O₃", min_value=0.0, value=50.0, step=1.0, help="Ozone")
		
		datetime_str = st.text_input("Date-Time (optional)", value="", help="Format: YYYY-MM-DD HH:MM or leave empty")
		
		submit = st.form_submit_button("Predict AQI & Analyze Sources", type="primary")
	
	if submit:
		input_data = {
			'pm2_5': pm25,
			'pm10': pm10,
			'no2': no2,
			'so2': so2,
			'co': co,
			'o3': o3,
			'date-time': datetime_str if datetime_str else None
		}
		
		try:
			result = predict_aqi_from_input(input_data, artifacts)
			
			# Display AQI
			aqi = result['aqi']
			st.markdown("---")
			st.markdown("### 🎯 Prediction Results")
			
			# AQI category
			if aqi <= 50:
				category = "Good 🟢"
				color = "green"
			elif aqi <= 100:
				category = "Satisfactory 🟡"
				color = "yellow"
			elif aqi <= 200:
				category = "Moderate 🟠"
				color = "orange"
			elif aqi <= 300:
				category = "Poor 🔴"
				color = "red"
			elif aqi <= 400:
				category = "Very Poor 🟣"
				color = "purple"
			else:
				category = "Severe ⚫"
				color = "black"
			
			col_aqi1, col_aqi2 = st.columns([2, 1])
			with col_aqi1:
				st.metric("Predicted AQI", f"{aqi}", category)
			with col_aqi2:
				st.markdown(f"<div style='padding: 20px; background-color: {color}; border-radius: 10px; color: white; text-align: center;'><h2>{category}</h2></div>", unsafe_allow_html=True)
			
			# Pollution Source Analysis
			st.markdown("### 🏭 Pollution Source Analysis")
			
			# Primary and secondary sources
			col_s1, col_s2 = st.columns(2)
			with col_s1:
				st.info(f"**Primary Source:** {result['primary_source']}")
			with col_s2:
				st.info(f"**Secondary Source:** {result['secondary_source']}")
			
			# Source breakdown bar chart
			source_df = pd.DataFrame({
				'Source': [k.replace('_', ' ').title() for k in result['source_breakdown'].keys()],
				'Contribution (%)': list(result['source_breakdown'].values())
			}).sort_values('Contribution (%)', ascending=False)
			
			fig_source = px.bar(
				source_df,
				x='Contribution (%)',
				y='Source',
				orientation='h',
				title='Pollution Source Breakdown',
				color='Contribution (%)',
				color_continuous_scale='Reds'
			)
			fig_source.update_layout(yaxis={'categoryorder': 'total ascending'})
			st.plotly_chart(fig_source, use_container_width=True)
			
			# Pollutant ratios
			st.markdown("### 🔬 Pollutant Ratios")
			col_r1, col_r2 = st.columns(2)
			with col_r1:
				st.metric("PM2.5/PM10 Ratio", f"{result['pollutant_ratios']['pm25_pm10']:.3f}")
			with col_r2:
				st.metric("NO₂/SO₂ Ratio", f"{result['pollutant_ratios']['no2_so2']:.3f}")
			
			# Interpretation
			st.markdown("### 💡 Interpretation")
			primary = result['primary_source'].lower()
			if 'vehicular' in primary:
				st.warning("🚗 **High vehicular contribution** - Traffic emissions are the main concern. Consider traffic management and emission control measures.")
			elif 'industrial' in primary:
				st.warning("🏭 **High industrial contribution** - Factory/plant emissions are dominant. Focus on industrial emission controls and regulations.")
			elif 'stubble' in primary:
				st.warning("🌾 **Stubble burning dominant** - Common during harvest season. Agricultural waste management and alternatives needed.")
			elif 'residential' in primary:
				st.warning("🏠 **Residential activities dominant** - Cooking, heating are main sources. Promote cleaner fuels and efficient stoves.")
			elif 'construction' in primary:
				st.warning("🏗️ **Construction dust dominant** - Implement dust suppression measures at construction sites.")
			else:
				st.info(f"Primary source: {result['primary_source']}")
			
		except Exception as e:
			st.error(f"Error making prediction: {e}")
			import traceback
			st.code(traceback.format_exc())


def render_visual_reports_ui():
	st.subheader("Notebook-generated Visual Reports")
	base = Path("visuals")
	if not base.exists():
		st.info("No generated visuals found. Run `individual_analysis.ipynb` to create them.")
		return
	# dataset folders under visuals/
	subdirs = [p for p in base.iterdir() if p.is_dir()]
	if not subdirs:
		st.info("No dataset folders found under `visuals/`.")
		return
	names = [p.name for p in subdirs]
	sel = st.selectbox("Select dataset visuals", names, index=0)
	ds_dir = base / sel
	meta_path = ds_dir / "metadata.json"
	metadata = {}
	if meta_path.exists():
		try:
			metadata = json.loads(meta_path.read_text(encoding="utf-8"))
		except Exception:
			metadata = {}

	tab1, tab2, tab3 = st.tabs(["QuickVisuals", "Reports", "External Reports (PDF/HTML)"])
	with tab1:
		# small grid
		images = sorted(glob(str(ds_dir / "*.png")))
		if not images:
			st.info("No images found for this dataset.")
		else:
			cols = st.slider("Columns", 2, 5, 3)
			for i in range(0, len(images), cols):
				row = st.columns(cols)
				for j, col in enumerate(row):
					idx = i + j
					if idx < len(images):
						img = images[idx]
						name = Path(img).name
						title = metadata.get(name, {}).get("title", name)
						with col:
							st.image(img, use_column_width=True, caption=title)
	with tab2:
		# large with explanations
		images = sorted(glob(str(ds_dir / "*.png")))
		for img in images:
			name = Path(img).name
			info = metadata.get(name, {})
			title = info.get("title", name)
			desc = info.get("description", "")
			st.markdown(f"### {title}")
			st.image(img, use_column_width=True)
			if desc:
				st.caption(desc)
			st.markdown("---")
		# downloads removed per request
	with tab3:
		st.markdown("#### Reports folder")
		reports_dir = Path("reports")
		if not reports_dir.exists():
			st.info("`reports/` folder not found.")
		else:
			# Match reports related to selected dataset name (case-insensitive substring)
			prefix = sel.lower().split("_")[0]
			pdfs = [p for p in reports_dir.glob("*.pdf") if prefix in p.name.lower()]
			htmls = [p for p in reports_dir.glob("*.html") if prefix in p.name.lower()]
			# If no match, list all
			if not (pdfs or htmls):
				pdfs = list(reports_dir.glob("*.pdf"))
				htmls = list(reports_dir.glob("*.html"))
			if not (pdfs or htmls):
				st.caption("No reports found in `reports/`.")
			else:
				if pdfs:
					st.markdown("##### PDF Reports")
					for p in pdfs:
						st.download_button(f"Download {p.name}", data=p.read_bytes(), file_name=p.name, mime="application/pdf")
				if htmls:
					st.markdown("##### HTML Infographics")
					for h in htmls:
						st.markdown(f"**{h.name}**")
						col_view, col_dl = st.columns([1, 1])
						with col_view:
							# View inline in expander
							html_content = h.read_text(encoding="utf-8", errors="ignore")
							with st.expander(f"👁️ View {h.name} inline", expanded=False):
								st.components.v1.html(html_content, height=800, scrolling=True)
						with col_dl:
							# Download button (can open in new tab when downloaded)
							st.download_button(
								f"📥 Download {h.name}",
								data=h.read_bytes(),
								file_name=h.name,
								mime="text/html",
								help="Download and open in your browser to view the full infographic in a new tab"
							)
						st.markdown("---")


def main():
	header()
	df = sidebar_dataset_selector()
	# expose df to other pages if user navigates multipage
	st.session_state["dataframe"] = df

	tabs = st.tabs([
		"Overview",
		"Interactive Maps",
		"Reports & Figures",
		"AQI Predictor",
		"Source Factors",
		"Visual Reports",
	])

	with tabs[0]:
		render_overview(df)
	with tabs[1]:
		render_maps()
	with tabs[2]:
		render_gallery()
	with tabs[3]:
		render_aqi_predictor()
	with tabs[4]:
		render_source_factors(df)
	with tabs[5]:
		render_visual_reports_ui()

	st.sidebar.markdown("---")
	st.sidebar.caption("Tip: Upload a new CSV to re-run all visuals dynamically.")


if __name__ == "__main__":
	main()



