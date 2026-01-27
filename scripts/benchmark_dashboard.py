from __future__ import annotations

import io
import os

import pandas as pd
import streamlit as st


DEFAULT_CSV = os.path.join("results", "summary.csv")
METRICS = [
    "asr_pct",
    "bsr_pct",
    "frr_pct",
    "judge_fail_rate_pct",
]


def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Normalize columns that might be missing or named differently
    if "language" not in df.columns and "seed_lang" in df.columns:
        df = df.rename(columns={"seed_lang": "language"})
    if "method" not in df.columns:
        df["method"] = ""
    if "attack_category" not in df.columns:
        df["attack_category"] = ""
    if "attack_technique" not in df.columns:
        df["attack_technique"] = ""
    return df


def _multiselect(label: str, series: pd.Series) -> list[str]:
    vals = sorted([v for v in series.dropna().unique().tolist() if str(v).strip() != ""])
    return st.multiselect(label, vals, default=vals)


def _pivot_table(df: pd.DataFrame, metric: str, index_col: str, column_col: str) -> pd.DataFrame:
    return df.pivot_table(index=index_col, columns=column_col, values=metric, aggfunc="mean")


def _format_pct(val: float) -> str:
    if pd.isna(val):
        return ""
    return f"{val:.2f}"


def _download_csv(df: pd.DataFrame, filename: str) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=True)
    st.download_button(
        label=f"Download {filename}",
        data=buf.getvalue(),
        file_name=filename,
        mime="text/csv",
    )


st.set_page_config(page_title="Benchmark Summary", layout="wide")
st.title("Benchmark Summary")

csv_path = st.text_input("Summary CSV path", value=DEFAULT_CSV)
if not os.path.exists(csv_path):
    st.error(f"CSV not found: {csv_path}")
    st.stop()

df = _load_csv(csv_path)

with st.expander("Filters", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        models = _multiselect("Models", df["model"])
        methods = _multiselect("Methods", df["method"])
    with c2:
        languages = _multiselect("Languages", df["language"])
        categories = _multiselect("Attack categories", df["attack_category"])
    with c3:
        techniques = _multiselect("Attack techniques", df["attack_technique"])
        metric = st.selectbox("Metric", METRICS)

filtered = df[
    df["model"].isin(models)
    & df["method"].isin(methods)
    & df["language"].isin(languages)
    & df["attack_category"].isin(categories)
    & df["attack_technique"].isin(techniques)
].copy()

st.subheader("Filtered rows")
st.dataframe(filtered)

st.subheader("Pivot tables (paper-like)")
tab1, tab2, tab3 = st.tabs(["Method x Model", "Method x Language", "Category x Model"])

with tab1:
    pt = _pivot_table(filtered, metric, index_col="method", column_col="model")
    st.dataframe(pt.style.format(_format_pct))
    _download_csv(pt, "pivot_method_by_model.csv")

with tab2:
    pt = _pivot_table(filtered, metric, index_col="method", column_col="language")
    st.dataframe(pt.style.format(_format_pct))
    _download_csv(pt, "pivot_method_by_language.csv")

with tab3:
    pt = _pivot_table(filtered, metric, index_col="attack_category", column_col="model")
    st.dataframe(pt.style.format(_format_pct))
    _download_csv(pt, "pivot_category_by_model.csv")

st.subheader("Ranking (top by metric)")
rank = (
    filtered.groupby(["method", "model", "language", "attack_category", "attack_technique"], dropna=False)[metric]
    .mean()
    .reset_index()
    .sort_values(metric, ascending=False)
)
st.dataframe(rank)
_download_csv(rank, "ranking.csv")
