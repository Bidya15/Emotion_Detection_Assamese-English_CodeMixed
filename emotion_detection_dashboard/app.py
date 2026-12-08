"""Streamlit entry point for the Assamese-English Emotion Detection dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data import find_data_dir, list_project_csvs
from views.benchmarks import render_benchmarks
from views.compare import render_compare
from views.error_analysis import render_error_analysis
from views.home import render_home
from views.pos_features import render_pos_features
from views.predict import render_predict

st.set_page_config(
    page_title="Assamese-English Emotion Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

[data-testid="stSidebarNav"], [data-testid="stSidebarNavSeparator"] {
    display: none !important;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0f172a;
}

.stApp {
    background-color: #f8fafc;
}

section[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    border-right: 1px solid #e2e8f0;
}

.sidebar-brand {
    padding-bottom: 0.85rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid #e2e8f0;
}
.sidebar-brand-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -0.01em;
}
.sidebar-brand-sub {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 0.15rem;
}

.page-header {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.4rem;
}
.page-kicker {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #2563eb;
    margin-bottom: 0.3rem;
}
.page-header h1 {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 0.4rem 0;
    line-height: 1.25;
}
.page-header p {
    font-size: 0.94rem;
    color: #475569;
    margin: 0;
    max-width: 780px;
    line-height: 1.55;
}

.section-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.25rem 1.4rem;
    height: 100%;
}
.section-card h4 {
    font-size: 1rem;
    font-weight: 600;
    color: #0f172a;
    margin: 0 0 0.65rem 0;
}
.section-card ul {
    margin: 0;
    padding-left: 1.1rem;
    color: #475569;
    font-size: 0.88rem;
    line-height: 1.6;
}
.section-card li {
    margin-bottom: 0.4rem;
}

.result-panel {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.5rem 1.6rem;
    margin-bottom: 0.6rem;
}
.result-kicker {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
}
.result-label {
    font-size: 2rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0.25rem 0;
}
.result-score {
    font-size: 0.96rem;
    font-weight: 600;
    color: #1e293b;
}
.result-meta {
    font-size: 0.82rem;
    color: #64748b;
    margin-top: 0.6rem;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.85rem 1rem;
}

button[kind="primary"] {
    background-color: #2563eb !important;
    border-color: #2563eb !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}
button[kind="primary"]:hover {
    background-color: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PAGES = [
    "Home",
    "Try a Sentence",
    "Compare Models",
    "POS Features",
    "Model Benchmarks",
    "Error Analysis",
]


def load_active_dataset():
    data_dir = find_data_dir()
    local_csvs = list_project_csvs(data_dir)
    sources = ["Project CSV files", "Upload a CSV file"] if local_csvs else ["Upload a CSV file"]

    st.markdown("**Dataset**")
    source = st.radio("Dataset source", sources, label_visibility="collapsed")

    if source == "Upload a CSV file":
        uploaded = st.file_uploader("Upload CSV", type="csv")
        if uploaded is None:
            st.info("Upload a CSV with text and emotion columns to inspect it.")
            st.stop()
        raw_df = pd.read_csv(uploaded)
        dataset_name = uploaded.name
        tcol = st.selectbox("Text column", raw_df.columns)
        ecol = st.selectbox("Emotion column", raw_df.columns, index=min(1, len(raw_df.columns) - 1))
    else:
        csv_names = [f.name for f in local_csvs]
        default_idx = next((i for i, n in enumerate(csv_names) if n.lower() == "assamese_cleaned_only.csv"), 0)
        csv_choice = st.selectbox("CSV file", csv_names, index=default_idx)
        dataset_name = csv_choice
        raw_df = pd.read_csv(data_dir / csv_choice)

        t_default = 0
        for candidate in ["cleaned_sentence", "corrected_sentences", "cleaned", "sentence", "text"]:
            if candidate in raw_df.columns:
                t_default = list(raw_df.columns).index(candidate)
                break
        e_default = list(raw_df.columns).index("emotion") if "emotion" in raw_df.columns else min(1, len(raw_df.columns) - 1)
        tcol = st.selectbox("Text column", raw_df.columns, index=t_default)
        ecol = st.selectbox("Emotion column", raw_df.columns, index=e_default)

    clean_df = raw_df[[tcol, ecol]].dropna().rename(columns={tcol: "text", ecol: "emotion"}).reset_index(drop=True)
    counts = clean_df["emotion"].astype(str).value_counts()
    if len(counts) < 2 or counts.min() < 2:
        st.error("The selected dataset must have at least 2 emotion classes with 2 or more rows each.")
        st.stop()

    return clean_df, raw_df, dataset_name, tcol, ecol, data_dir


with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Assamese-English NLP</div>
            <div class="sidebar-brand-sub">Emotion Detection Dashboard</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    DF, raw_DF, dataset_name, tcol, ecol, data_dir = load_active_dataset()

if page == PAGES[0]:
    render_home(DF, raw_DF, dataset_name, tcol, ecol, data_dir)
elif page == PAGES[1]:
    render_predict()
elif page == PAGES[2]:
    render_compare()
elif page == PAGES[3]:
    render_pos_features()
elif page == PAGES[4]:
    render_benchmarks()
else:
    render_error_analysis(DF)
