"""
Emotion Detection in Assamese-English Code-Mixed Text (Streamlit Dashboard)
An advanced, production-grade NLP research dashboard featuring:
- 7 Classical & Deep Learning Models (MNB, LR, RF, SVM, RNN, LSTM, BiLSTM)
- Live Lexicon/POS Feature Extraction & Ablation Analysis
- Real-time Multi-Model Consensus & Error Analysis
- Custom Glassmorphism UI & High-Resolution Visualizations
"""

import importlib.util
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from utils.inference import run_inference
from utils.model_loader import artifact_ready, load_artifacts, load_registry

# ----------------------------------------------------------------------------
# PAGE SETUP & BRANDING
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Assamese–English Emotion Detection Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEED = 42
MAXLEN = 30
TF_OK = importlib.util.find_spec("tensorflow") is not None
APP_DIR = Path(__file__).resolve().parent


def saved_models_for(dataset, model_types=None):
    """Return registered, available models for fast inference on a dataset."""
    models = load_registry().get("models", {})
    ready, unavailable = [], []
    for name, config in models.items():
        if config.get("dataset") != dataset:
            continue
        if model_types and config.get("type") not in model_types:
            continue
        if config.get("type") == "keras" and not TF_OK:
            unavailable.append((name, "TensorFlow is not installed"))
            continue
        is_ready, reason = artifact_ready(name)
        if is_ready:
            ready.append((name, config))
        else:
            unavailable.append((name, reason))
    return ready, unavailable


def saved_score_data(result):
    """Turn a saved model's probabilities or decision margins into chart data."""
    scores = result.get("probabilities")
    score_kind = "probability"
    if scores is None:
        scores = result.get("decision_scores") or {}
        score_kind = "decision score"
    labels = list(scores.keys())
    values = [float(scores[label]) for label in labels]
    return labels, values, score_kind

# Palette & Emojis
EMOTION_COLORS = {
    "joy": "#10B981",       # Emerald
    "anger": "#EF4444",     # Red
    "sadness": "#3B82F6",   # Blue
    "fear": "#F59E0B",      # Amber
    "surprise": "#8B5CF6",  # Violet
    "disgust": "#EC4899",   # Pink
    "neutral": "#64748B",   # Slate
    "anticipation": "#06B6D4",  # Cyan
    "trust": "#F43F5E",         # Rose
}
EMOTION_EMOJIS = {
    "joy": "😊",
    "anger": "😡",
    "sadness": "😢",
    "fear": "😨",
    "surprise": "😲",
    "disgust": "🤢",
    "neutral": "😐",
    "anticipation": "🤔",
    "trust": "🤝",
}

# ----------------------------------------------------------------------------
# PREMIUM CUSTOM CSS (Glassmorphism, Neon Glows, Dark Luxury Aesthetic)
# ----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* Force hide Streamlit default multi-page navigation header */
[data-testid="stSidebarNav"], [data-testid="stSidebarNavSeparator"] {
    display: none !important;
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #e2e8f0;
}

.stApp {
    background: radial-gradient(circle at 15% 15%, rgba(99, 102, 241, 0.12) 0%, transparent 40%),
                radial-gradient(circle at 85% 85%, rgba(16, 185, 129, 0.08) 0%, transparent 45%),
                #0b0f19;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background: #080c16 !important;
    border-right: 1px solid rgba(255, 255, 255, 0.07);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}

/* Header & Banner */
.hero-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 20px;
    padding: 2.2rem 2.4rem;
    margin-bottom: 2rem;
    box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    position: relative;
    overflow: hidden;
}

.hero-card::before {
    content: '';
    position: absolute;
    top: 0; right: 0; width: 350px; height: 100%;
    background: radial-gradient(circle, rgba(99, 102, 241, 0.25) 0%, transparent 70%);
    pointer-events: none;
}

.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    color: #a78bfa;
    margin-bottom: 0.5rem;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
}

.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    line-height: 1.2;
    margin: 0.2rem 0 0.8rem 0;
    background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 50%, #94a3b8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    font-size: 1.02rem;
    line-height: 1.6;
    color: #94a3b8;
    max-width: 820px;
    margin-bottom: 1.2rem;
}

.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
}

.tech-badge {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 9999px;
    padding: 0.32rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #cbd5e1;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    backdrop-filter: blur(8px);
}

.tech-badge.accent {
    background: rgba(99, 102, 241, 0.15);
    border-color: rgba(99, 102, 241, 0.35);
    color: #c7d2fe;
}

/* Glass Cards */
.glass-panel {
    background: rgba(17, 24, 39, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
    backdrop-filter: blur(12px);
    box-shadow: 0 10px 25px -10px rgba(0, 0, 0, 0.4);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.glass-panel:hover {
    border-color: rgba(255, 255, 255, 0.14);
}

/* Stat Tile */
.stat-tile {
    background: rgba(17, 24, 39, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    position: relative;
    overflow: hidden;
}

.stat-tile::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #6366f1, #10b981);
}

.stat-label {
    font-size: 0.82rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600;
}

.stat-val {
    font-size: 2.1rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 0.3rem 0;
    letter-spacing: -0.02em;
}

.stat-desc {
    font-size: 0.8rem;
    color: #64748b;
}

/* Prediction Result Card */
.prediction-box {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(99, 102, 241, 0.12) 100%);
    border: 2px solid rgba(52, 211, 153, 0.4);
    border-radius: 20px;
    padding: 2.2rem 1.8rem;
    text-align: center;
    box-shadow: 0 15px 35px -10px rgba(16, 185, 129, 0.25);
    margin: 1rem 0;
}

.prediction-emoji {
    font-size: 4.2rem;
    line-height: 1;
    margin-bottom: 0.4rem;
    display: inline-block;
    filter: drop-shadow(0 8px 16px rgba(0,0,0,0.4));
}

.prediction-title {
    font-size: 2.2rem;
    font-weight: 800;
    text-transform: capitalize;
    color: #f1f5f9;
    margin: 0.2rem 0;
}

.prediction-meta {
    font-size: 0.95rem;
    font-weight: 600;
    color: #34d399;
}

/* Styled Inputs & Buttons */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(15, 23, 42, 0.8) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #f8fafc !important;
    border-radius: 12px !important;
    font-size: 0.96rem !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #818cf8 !important;
    box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.25) !important;
}

button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    border: none !important;
    padding: 0.6rem 1.6rem !important;
    box-shadow: 0 10px 20px -5px rgba(99, 102, 241, 0.45) !important;
    transition: all 0.2s ease !important;
}

button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 15px 25px -5px rgba(99, 102, 241, 0.6) !important;
}

/* Brand Sidebar Title */
.brand-container {
    padding: 0.4rem 0 1rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: 1.2rem;
}
.brand-title {
    font-size: 1.15rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.01em;
}
.brand-sub {
    font-size: 0.76rem;
    color: #64748b;
    margin-top: 0.15rem;
    font-family: 'JetBrains Mono', monospace;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# 1. DEMO DATA (High-quality code-mixed toy set with rich emotion markers)
# ----------------------------------------------------------------------------
DEMO = {
    "joy": [
        "moi aji bohut khushi, best day ever!",
        "result pai moi bhal pailu, so happy",
        "tumar logot dekha pai bohut anondo hoise",
        "what a lovely day, mon bhal lagise",
        "birthday party ot bohut maja korilu",
        "moi job pailu, bohut khushi lagise",
        "amar team jitise, bohut proud feel hoise",
        "mor ma ahise, ghor khon anondot bhoril",
        "tumar gift pai moi bohut happy",
        "এই খবৰটো শুনি মই বহুত খুশী",
        "so excited for bihu, moi naasim",
        "exam ot first hoilu, ki anondo!",
    ],
    "anger": [
        "moi bohut rag uthise, this is unacceptable",
        "tumi eitu kiyo korili, I am so angry",
        "bohut bisi rag lagise, stop it now",
        "eitu bhal nohoi, mur khong uthise",
        "service ta ekdom kharap, mur khong uthise",
        "kiyo mitha kotha koi asa, I hate liars",
        "মোৰ বহুত ক্ৰোধ উঠিছে",
        "stop disturbing me, moi aru nusunu",
        "he cheated me, mur bohut rag",
        "this is too much, bohut bisi hoi gol",
        "tumar behavior dekhi mur khong uthise",
        "I am furious, kiba kobo nopara",
    ],
    "sadness": [
        "moi bohut dukhi, kono ekhon nai",
        "mor mon bhal nai, feeling very low",
        "ma ke mis kori asu, bohut kando kando lagise",
        "মই বহুত দুখী",
        "alone feel kori asu, kunuo nai mur logot",
        "exam ot fail hoilu, bohut sad",
        "he left me, mur mon bhangi gol",
        "aji bohut ro ro lagise, so depressed",
        "pet dog mori gol, moi bohut dukh pailu",
        "life ta ekdom empty lagise",
        "mur dukh kunuwei bujipua nai",
        "cried all night, mon kharap",
    ],
    "fear": [
        "mur bohut bhoi lagise, what will happen",
        "রাতি অকলে থাকিবলৈ মোৰ ভয় লাগে",
        "exam result nimitte bhoi lagise, heart racing",
        "ghost story shuni bhoi pailu",
        "dark room ot moi bhoi khai asu",
        "earthquake hol, ami sob bhoi khaisu",
        "doctor ke dekhi bhoi lagise, nervous",
        "I am scared, kiba hoi jabo naki",
        "interview nimitte bohut tension, bhoi lagise",
        "phone ot unknown call, mur bhoi lagise",
        "bijuli maribole bhoi, thunder ta bohut jor",
        "someone is following me, moi bhoi pai asu",
    ],
}


def demo_df():
    return pd.DataFrame([(t, e) for e, ts in DEMO.items() for t in ts], columns=["text", "emotion"])


# ----------------------------------------------------------------------------
# 2. TEXT NORMALIZATION & PREPROCESSING
# ----------------------------------------------------------------------------
def normalize_only(t):
    return unicodedata.normalize("NFC", str(t)).lower().strip()


def clean_text(t):
    """Keeps letters, Assamese vowel signs/marks & digits; cleans URLs, mentions, punctuation."""
    t = normalize_only(t)
    t = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", t)
    t = "".join(c if (unicodedata.category(c)[0] in "LMN" or c.isspace()) else " " for c in t)
    return re.sub(r"\s+", " ", t).strip()


# ----------------------------------------------------------------------------
# 3. LINGUISTIC & POS-STYLE FEATURE EXTRACTION
# ----------------------------------------------------------------------------
PRON = {"moi", "mor", "mur", "mo", "tumi", "tumar", "tomar", "ami", "amar", "he", "i", "me", "my", "you", "your",
        "we", "she", "they", "মই", "মোৰ", "তুমি", "আমি"}
NEG = {"nai", "nohoi", "not", "no", "never", "nusunu", "nopara", "নাই", "নহয়"}
INTENS = {"bohut", "bisi", "ekdom", "very", "so", "too", "really", "বহুত"}
ADJ = {"bhal", "kharap", "good", "bad", "best", "lovely", "low", "empty", "unacceptable", "proud", "excited",
       "nervous", "alone", "happy", "sad", "angry", "furious", "scared", "depressed", "khushi", "dukhi", "খুশী", "দুখী"}
VERB_SUFFIX = ("ise", "isu", "ilu", "ilo", "iche", "uwa", "ing", "ed", "lagise", "pailu")
POS_NAMES = ["pronoun_ratio", "negation_ratio", "intensifier_ratio", "verb_like_ratio", "adjective_ratio",
             "has_exclamation", "has_question", "assamese_script_ratio", "latin_ratio", "length_ratio"]


def pos_features(text):
    raw = unicodedata.normalize("NFC", str(text))
    toks = clean_text(raw).split()
    n = max(len(toks), 1)
    letters = [c for c in raw if c.isalpha()]
    nl = max(len(letters), 1)
    return np.array([
        sum(t in PRON for t in toks) / n,
        sum(t in NEG for t in toks) / n,
        sum(t in INTENS for t in toks) / n,
        sum(len(t) > 3 and t.endswith(VERB_SUFFIX) for t in toks) / n,
        sum(t in ADJ for t in toks) / n,
        float("!" in raw),
        float("?" in raw),
        sum("\u0980" <= c <= "\u09FF" for c in letters) / nl,
        sum(c.isascii() for c in letters) / nl,
        min(len(toks) / MAXLEN, 1.0),
    ], dtype=float)


# ----------------------------------------------------------------------------
# 6. INFERENCE & CHART BUILDERS
# ----------------------------------------------------------------------------
def styled_plotly_chart(fig, height=340):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#cbd5e1", size=12),
        margin=dict(l=20, r=20, t=40, b=20),
        height=height,
    )
    return fig


def score_chart(labels, scores, kind):
    df = pd.DataFrame({"Emotion": labels, "Score": scores}).sort_values("Score", ascending=True)
    df["Color"] = [EMOTION_COLORS.get(e.lower(), "#6366f1") for e in df["Emotion"]]
    title = "Confidence Distribution" if kind == "probability" else "Decision Boundary Scores"
    
    fig = go.Figure(go.Bar(
        x=df["Score"],
        y=df["Emotion"],
        orientation="h",
        marker=dict(
            color=df["Color"],
            line=dict(color="rgba(255,255,255,0.2)", width=1),
        ),
        text=[f"{s:.1%}" if kind == "probability" else f"{s:.2f}" for s in df["Score"]],
        textposition="auto",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#f8fafc")),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        yaxis=dict(showgrid=False),
    )
    return styled_plotly_chart(fig, height=280)


# ----------------------------------------------------------------------------
# 7. SIDEBAR NAVIGATION & DATASET LOADER
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="brand-container">
        <div class="brand-title">🧠 NEURO-MIX LAB</div>
        <div class="brand-sub">Assamese–English Emotion NLP</div>
    </div>
    """, unsafe_allow_html=True)

    PAGES = [
        "Home",
        "Predict an Emotion",
        "Compare Model Predictions",
        "Explore Text Features",
        "Model Scores",
        "Error Analysis",
    ]
    page = st.radio("Pages", PAGES, label_visibility="collapsed")
    st.divider()

    # Resolve project data relative to this file so startup does not depend on cwd.
    possible_data_dirs = [
        APP_DIR.parent / "Data",
        APP_DIR / "Data",
        Path.cwd() / "Data",
        Path.cwd() / "data",
    ]
    local_data_dir = next((d for d in possible_data_dirs if d.is_dir()), None)
    dataset_priority = {
        "assamese_cleaned_only.csv": 0,
        "assamese_corrected_dataset.csv": 1,
        "assamese_emotion_detection.csv": 2,
    }
    local_csvs = (
        sorted(
            local_data_dir.glob("*.csv"),
            key=lambda path: (dataset_priority.get(path.name.lower(), 3), path.name.lower()),
        )
        if local_data_dir
        else []
    )

    demo_source = "Small demo sample (4 emotions)"
    # Keep the four-class toy set unavailable when the real project datasets
    # exist, preventing an accidental four-class training/evaluation run.
    project_source = "Project CSV files"
    upload_source = "Upload a CSV file"
    sources = [project_source] if local_csvs else [demo_source]
    sources.append(upload_source)
    default_source = project_source if local_csvs else demo_source

    st.markdown("<p style='font-size:0.78rem; text-transform:uppercase; letter-spacing:0.1em; color:#a78bfa; font-weight:700; margin-bottom:0.3rem;'>Choose data</p>", unsafe_allow_html=True)
    src = st.radio(
        "Dataset",
        sources,
        index=sources.index(default_source),
        label_visibility="collapsed",
    )

    if src == upload_source:
        up = st.file_uploader("Upload Code-Mixed CSV", type="csv")
        if up is None:
            st.info("Upload a CSV containing text and emotion columns.")
            st.stop()
        raw = pd.read_csv(up)
        dataset_name = up.name
        tcol = st.selectbox("Sentence text column", raw.columns)
        ecol = st.selectbox("Emotion label column", raw.columns, index=min(1, len(raw.columns) - 1))
        DF = raw[[tcol, ecol]].dropna().rename(columns={tcol: "text", ecol: "emotion"}).reset_index(drop=True)
    elif src == project_source:
        csv_names = [f.name for f in local_csvs]
        csv_default = next((index for index, name in enumerate(csv_names)
                            if name.lower() == "assamese_cleaned_only.csv"), 0)
        csv_choice = st.selectbox("Choose a dataset file", csv_names, index=csv_default)
        dataset_name = csv_choice
        raw = pd.read_csv(local_data_dir / csv_choice)
        t_default = 0
        for cand in ["cleaned_sentence", "corrected_sentences", "cleaned", "sentence", "text"]:
            if cand in raw.columns:
                t_default = list(raw.columns).index(cand)
                break
        e_default = list(raw.columns).index("emotion") if "emotion" in raw.columns else min(1, len(raw.columns) - 1)
        tcol = st.selectbox("Sentence text column", raw.columns, index=t_default)
        ecol = st.selectbox("Emotion label column", raw.columns, index=e_default)
        DF = raw[[tcol, ecol]].dropna().rename(columns={tcol: "text", ecol: "emotion"}).reset_index(drop=True)
    else:
        raw = demo_df()
        dataset_name = "Built-in demo sample"
        tcol, ecol = "text", "emotion"
        DF = raw.copy()
        st.markdown("""
        <div style="background:rgba(234, 179, 8, 0.1); border:1px solid rgba(234, 179, 8, 0.25); border-radius:10px; padding:0.6rem 0.8rem; font-size:0.75rem; color:#fde047; margin-top:0.4rem;">
            ⚡ <b>Demo Mode Active:</b> ~48 sample sentences loaded for instant testing.
        </div>
        """, unsafe_allow_html=True)

    counts = DF["emotion"].astype(str).value_counts()
    if len(counts) < 2 or counts.min() < 2:
        st.error("Dataset requires at least 2 emotion classes with 2+ samples each.")
        st.stop()

    class_profile = counts.rename("Samples").to_frame()
    class_profile["Share"] = (class_profile["Samples"] / len(DF) * 100).round(1)
    class_profile.index.name = "Emotion"
    class_profile = class_profile.reset_index()
    text_lengths = DF["text"].astype(str).str.split().str.len()
    duplicate_texts = int(DF["text"].astype(str).str.strip().str.lower().duplicated().sum())
    missing_selected = int(raw[[tcol, ecol]].isna().sum().sum())

# ----------------------------------------------------------------------------
# 8. DASHBOARD VIEWS
# ----------------------------------------------------------------------------

# PAGE 1: OVERVIEW & LAB
if page == PAGES[0]:
    st.markdown("""
    <div class="hero-card">
        <div class="hero-eyebrow">⚡ CSE Research & Development Platform</div>
        <h1 class="hero-title">Assamese–English Emotion Detection</h1>
        <p class="hero-sub">
            This dashboard studies emotion in Assamese–English text. Explore the original and cleaned datasets,
            try predictions, compare models, and review the sentences they get wrong.
        </p>
        <div class="badge-row">
            <span class="tech-badge accent">🎯 7 Architecture Baselines</span>
            <span class="tech-badge">🧬 Rule & Lexicon POS Tagging</span>
            <span class="tech-badge">🔄 Dual Normalization Pipelines</span>
            <span class="tech-badge">⚖️ Real-time Consensus Engine</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="stat-tile">
            <div class="stat-label">Rows in selected data</div>
            <div class="stat-val">{len(DF):,}</div>
            <div class="stat-desc">{"Small demo" if src.startswith("Small demo") else "Selected dataset"}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="stat-tile">
            <div class="stat-label">Emotion types</div>
            <div class="stat-val">{len(counts)}</div>
            <div class="stat-desc">{", ".join(list(counts.index)[:3])}...</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        ready_models, _ = saved_models_for("cleaned", {"sklearn", "sklearn_svm", "keras"})
        n_mods = len(ready_models)
        st.markdown(f"""
        <div class="stat-tile">
            <div class="stat-label">Models ready</div>
            <div class="stat-val">0{n_mods}</div>
            <div class="stat-desc">Text prediction methods</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="stat-tile">
            <div class="stat-label">Text methods</div>
            <div class="stat-val">03</div>
            <div class="stat-desc">TF-IDF, POS+, Sequences</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    st.subheader("About the data")
    st.markdown(
        f"The active source is **{dataset_name}** using `{tcol}` as text and `{ecol}` as the emotion label. "
        "The table and chart below describe the rows in this file. Prediction pages use the saved models trained for the original or cleaned data. "
        "The default project source is `assamese_cleaned_only.csv`; choose the corrected or original CSV in the sidebar to inspect those alternatives."
    )
    profile_a, profile_b, profile_c = st.columns(3)
    profile_a.metric("Rows used", f"{len(DF):,}", help="Rows remaining after removing records with missing selected text or emotion values.")
    profile_b.metric("Emotion classes", len(counts), help="Distinct labels in the selected emotion column.")
    profile_c.metric("Repeated text rows", f"{duplicate_texts:,}", help="Repeated text after trimming outer whitespace and lowercasing; repeated rows are counted after the first occurrence.")
    st.caption(f"The selected columns had {missing_selected:,} missing cells before rows with missing values were dropped. Sentence length averages {text_lengths.mean():.1f} whitespace-separated tokens (median {text_lengths.median():.0f}).")

    profile_left, profile_right = st.columns([1.2, 1])
    with profile_left:
        fig_profile = px.bar(
            class_profile.sort_values("Samples", ascending=True),
            x="Samples", y="Emotion", orientation="h", text="Samples",
            color="Share", color_continuous_scale="Teal",
            labels={"Samples": "Sentence rows", "Emotion": "Emotion label", "Share": "Dataset share (%)"},
            title="Class balance in the selected cleaned text",
        )
        fig_profile.update_traces(textposition="outside")
        st.plotly_chart(styled_plotly_chart(fig_profile, height=380), use_container_width=True)
        st.caption("Each bar counts retained sentence rows for one label; the color encodes that class's percentage of all retained rows. Large differences signal class imbalance, which can make plain accuracy hide weak minority-class performance.")
    with profile_right:
        st.markdown("**Emotion counts and shares**")
        st.dataframe(class_profile, use_container_width=True, hide_index=True)
        st.caption("`Samples` is the row count used for training and testing. `Share` is that count divided by the total selected rows. These are dataset frequencies, not model predictions or accuracy scores.")
        length_profile = pd.DataFrame({
            "Text length statistic": ["Mean tokens", "Median tokens", "Shortest", "Longest"],
            "Value": [round(text_lengths.mean(), 1), int(text_lengths.median()), int(text_lengths.min()), int(text_lengths.max())],
        })
        st.markdown("**Text length summary**")
        st.dataframe(length_profile, use_container_width=True, hide_index=True)
        st.caption("Token counts here use whitespace splitting, a transparent approximation of sentence length rather than a linguistic tokenizer.")

    st.markdown("### Original and cleaned dataset comparison")
    st.markdown(
        "This comparison always uses the project's original and cleaned CSV files, even if a different source is selected for live model training. "
        "Rows are counted only when both the selected text column and emotion label are present."
    )
    original_path = local_data_dir / "Assamese_Emotion_Detection.csv" if local_data_dir else None
    cleaned_path = local_data_dir / "assamese_cleaned_only.csv" if local_data_dir else None
    if original_path and cleaned_path and original_path.exists() and cleaned_path.exists():
        original_raw = pd.read_csv(original_path)
        cleaned_raw = pd.read_csv(cleaned_path)
        original_text_col = next((c for c in ["sentence", "text"] if c in original_raw.columns), None)
        cleaned_text_col = next((c for c in ["cleaned_sentence", "cleaned", "text"] if c in cleaned_raw.columns), None)
        if original_text_col and cleaned_text_col and "emotion" in original_raw.columns and "emotion" in cleaned_raw.columns:
            original_valid = original_raw.dropna(subset=[original_text_col, "emotion"])
            cleaned_valid = cleaned_raw.dropna(subset=[cleaned_text_col, "emotion"])

            def emotion_counts(frame):
                labels = frame["emotion"].astype(str).str.strip().str.lower()
                return labels.value_counts()

            original_counts = emotion_counts(original_valid)
            cleaned_counts = emotion_counts(cleaned_valid)
            all_labels = sorted(set(original_counts.index) | set(cleaned_counts.index))
            comparison = pd.DataFrame({"Emotion": all_labels})
            comparison["Original rows"] = comparison["Emotion"].map(original_counts).fillna(0).astype(int)
            comparison["Cleaned rows"] = comparison["Emotion"].map(cleaned_counts).fillna(0).astype(int)
            comparison["Original share (%)"] = (comparison["Original rows"] / max(len(original_valid), 1) * 100).round(1)
            comparison["Cleaned share (%)"] = (comparison["Cleaned rows"] / max(len(cleaned_valid), 1) * 100).round(1)
            comparison["Row change"] = comparison["Cleaned rows"] - comparison["Original rows"]

            original_total, cleaned_total = st.columns(2)
            original_total.metric("Original dataset rows", f"{len(original_valid):,}", help=f"{original_path.name}, using `{original_text_col}` and `emotion`.")
            cleaned_total.metric("Cleaned dataset rows", f"{len(cleaned_valid):,}", help=f"{cleaned_path.name}, using `{cleaned_text_col}` and `emotion`.")

            compare_chart = comparison.melt(
                id_vars="Emotion",
                value_vars=["Original share (%)", "Cleaned share (%)"],
                var_name="Dataset",
                value_name="Share (%)",
            )
            compare_chart["Dataset"] = compare_chart["Dataset"].replace({
                "Original share (%)": "Original",
                "Cleaned share (%)": "Cleaned",
            })
            fig_compare = px.bar(
                compare_chart,
                x="Emotion",
                y="Share (%)",
                color="Dataset",
                barmode="group",
                color_discrete_map={"Original": "#6366f1", "Cleaned": "#10b981"},
                title="Emotion share: original vs cleaned dataset",
                labels={"Emotion": "Emotion label", "Share (%)": "Share of each dataset (%)"},
            )
            st.plotly_chart(styled_plotly_chart(fig_compare, height=390), use_container_width=True)
            st.caption("Grouped bars compare each emotion's percentage within its own dataset, so the different total row counts do not dominate the chart. A shift in share indicates that the class mix changed between the supplied files.")
            st.dataframe(comparison, use_container_width=True, hide_index=True)
            st.caption("`Original rows` and `Cleaned rows` are absolute class frequencies; each share is that class's percentage of its file's valid rows. `Row change` is cleaned minus original. These files may differ through filtering, correction, and cleaning, so the change should not be interpreted as duplicate removal alone.")
        else:
            st.warning("Could not find the expected text and emotion columns in both comparison files.")
    else:
        st.info("Place both `Assamese_Emotion_Detection.csv` and `assamese_cleaned_only.csv` in the project's Data folder to show the side-by-side comparison.")

    with st.expander("How this dashboard uses cleaned text"):
        st.markdown(
            "- **Cleaned dataset** means the CSV and text column selected above. By default, the app selects `assamese_cleaned_only.csv` and its `cleaned_sentence` column.\n"
            "- **Cleaned pipeline** applies the app's NFC normalization, lowercasing, URL/mention and punctuation cleanup to the selected text. **Original pipeline** applies NFC normalization and lowercasing only. If the chosen CSV is already cleaned, the Original pipeline is still operating on that cleaned source; it is not the raw corpus.\n"
            "- The displayed metrics use a stratified train/test split where possible. They describe this live split, not the historical scores in the notebook result files.\n"
            "- All nine labels remain in the evaluation when they occur in the selected data. Macro averages give every label equal weight, while accuracy weights rows equally."
        )

    col_a, col_b = st.columns([1.5, 1])
    with col_a:
        st.markdown("""
        <div class="glass-panel">
            <h4 style="margin-top:0; color:#f8fafc; font-weight:700;">How predictions are made</h4>
            <p style="color:#94a3b8; font-size:0.92rem; line-height:1.6;">
                <b>1. Two Text Pipelines:</b> Every model is benchmarked on the selected text column with light NFC/lowercase normalization and with the app's additional punctuation/noise cleanup. When the selected CSV is already cleaned, both pipelines start from that cleaned text.<br><br>
                <b>2. Grammatical & Lexicon Augmentation:</b> Because standard POS taggers underperform on code-mixed Assamese,
                our custom rule-based extractor infers pronoun frequency, negation polarity, intensifiers, and Assamese-to-Latin script ratios.<br><br>
                <b>3. Transparent Verification:</b> Zero black-box metrics. Train/test splits are evaluated live on your chosen dataset.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="glass-panel">
            <h4 style="margin-top:0; color:#f8fafc; font-weight:700;">Models used</h4>
            <div style="font-size:0.88rem; color:#cbd5e1; line-height:1.7;">
                • <b>Multinomial Naive Bayes</b> — Fast baseline with Laplace smoothing.<br>
                • <b>Logistic Regression</b> — L2-regularized linear classification.<br>
                • <b>Random Forest</b> — 200-estimator non-linear decision ensemble.<br>
                • <b>Linear SVM</b> — Maximum margin boundary classifier.<br>
                • <b>SimpleRNN</b> — Token sequence recurrence.<br>
                • <b>LSTM & BiLSTM</b> — Long short-term memory gating for code-mix context.
            </div>
        </div>
        """, unsafe_allow_html=True)

# PAGE 2: EMOTION PREDICTION
elif page == PAGES[1]:
    st.markdown("""
    <div class="hero-card" style="padding:1.6rem 2rem; margin-bottom:1.5rem;">
        <div class="hero-eyebrow">🔮 Inference Engine</div>
        <h2 style="margin:0; font-weight:800; color:#fff;">Try a sentence</h2>
        <p style="color:#94a3b8; font-size:0.92rem; margin:0.3rem 0 0 0;">Enter a sentence to see what a model predicts and how its scores compare across emotions.</p>
    </div>
    """, unsafe_allow_html=True)

    c_in, c_cfg = st.columns([2, 1])
    with c_in:
        # Quick Preset Buttons
        st.markdown("<p style='font-size:0.8rem; font-weight:600; color:#94a3b8; margin-bottom:0.3rem;'>Try an example:</p>", unsafe_allow_html=True)
        presets = [
            "moi aji bohut xukhi, best day ever! 🎉",
            "tumi eitu kiyo korila, I am so angry 😡",
            "mor mon bhal nai, feeling very low 💔",
            "mur bohut bhoi lagise, what will happen 😨",
            "odishaত titliত নিহতৰ পৰিয়ালক সাহায্য দিয়া হ'ব 📰",
        ]
        chosen_preset = st.selectbox("Sample sentence", ["— Choose a sample or type your own —"] + presets, label_visibility="collapsed")
        
        default_val = presets[0] if chosen_preset.startswith("—") else chosen_preset
        text = st.text_area("Type a sentence", default_val, height=120)

    with c_cfg:
        variant = st.radio("Text cleanup", ["Original", "Cleaned"], horizontal=True, format_func=lambda value: {"Original": "Light cleanup", "Cleaned": "More cleanup"}[value])
        dataset_key = "original" if variant == "Original" else "cleaned"
        saved_models, missing_models = saved_models_for(dataset_key, {"sklearn", "sklearn_svm", "keras"})
        predict_click = False
        if saved_models:
            model_names = [model_name for model_name, _ in saved_models]
            name = st.selectbox("Choose a trained model", model_names)
            predict_click = st.button("Show the prediction", type="primary", use_container_width=True)
        else:
            st.error(f"No trained {variant.lower()} models are ready. Check the saved model files and model_registry.json.")

    if missing_models:
        st.caption("Some trained models are unavailable: " + "; ".join(f"{model_name} ({reason})" for model_name, reason in missing_models))

    if predict_click and saved_models:
        if not text.strip():
            st.warning("Please enter a sentence to evaluate.")
        else:
            try:
                with st.spinner("Running the trained model..."):
                    artifacts = load_artifacts(name)
                    if artifacts is None:
                        st.error(f"Could not load the saved artifacts for {name}.")
                    else:
                        result = run_inference(name, text, artifacts)
                        labels, scores, kind = saved_score_data(result)
                        predicted_emotion = str(result["label"])
                        emoji = EMOTION_EMOJIS.get(predicted_emotion.lower(), "✨")
                        score_map = result.get("probabilities") or result.get("decision_scores") or {}
                        top_score = float(score_map.get(predicted_emotion, 0.0))
                        res_col1, res_col2 = st.columns([1, 1.4])
                        with res_col1:
                            score_label = f"{top_score:.1%} estimated probability" if kind == "probability" else f"Decision score: {top_score:.2f} (not a probability)"
                            st.markdown(f"""
                            <div class="prediction-box">
                                <div class="prediction-emoji">{emoji}</div>
                                <div class="prediction-title">{predicted_emotion}</div>
                                <div class="prediction-meta">{score_label}</div>
                                <div style="font-size:0.75rem; color:#94a3b8; margin-top:0.6rem;">{name}</div>
                            </div>
                            """, unsafe_allow_html=True)
                            st.caption("This result comes from the saved trained model. It is not retrained when you enter a sentence.")
                        with res_col2:
                            st.plotly_chart(score_chart(labels, scores, kind), use_container_width=True)
                            st.caption("The chart shows scores for all nine emotions. Probability models show estimated probabilities; SVM shows decision scores, which are not probabilities.")
            except Exception as exc:
                st.error(f"Prediction failed for {name}: {exc}")
# PAGE 3: MULTI-MODEL COMPARISON
elif page == PAGES[2]:
    st.markdown("""
    <div class="hero-card" style="padding:1.6rem 2rem; margin-bottom:1.5rem;">
        <div class="hero-eyebrow">⚖️ Ensemble Diagnosis</div>
        <h2 style="margin:0; font-weight:800; color:#fff;">Compare model predictions</h2>
        <p style="color:#94a3b8; font-size:0.92rem; margin:0.3rem 0 0 0;">Send one sentence to every model and see where their predictions agree or differ.</p>
    </div>
    """, unsafe_allow_html=True)

    c_left, c_right = st.columns([2.5, 1])
    with c_left:
        text = st.text_area("Type a sentence", "mur bohut bhoi lagise, what will happen", height=95)
    with c_right:
        variant = st.radio("Text cleanup", ["Original", "Cleaned"], horizontal=True, key="mm_var", format_func=lambda value: {"Original": "Light cleanup", "Cleaned": "More cleanup"}[value])
        run_all = st.button("Compare all models", type="primary", use_container_width=True)

    dataset_key = "original" if variant == "Original" else "cleaned"
    saved_models, missing_models = saved_models_for(dataset_key, {"sklearn", "sklearn_svm", "keras"})
    if missing_models:
        st.caption("Some trained models are unavailable: " + "; ".join(f"{model_name} ({reason})" for model_name, reason in missing_models))

    if run_all:
        if not text.strip():
            st.warning("Please enter some text.")
        elif not saved_models:
            st.error(f"No trained {variant.lower()} models are ready.")
        else:
            prediction_rows, failed_models = [], []
            with st.spinner("Running the saved trained models..."):
                for model_name, config in saved_models:
                    try:
                        artifacts = load_artifacts(model_name)
                        if artifacts is None:
                            failed_models.append(model_name)
                            continue
                        result = run_inference(model_name, text, artifacts)
                        label = str(result["label"])
                        labels, scores, kind = saved_score_data(result)
                        score_map = result.get("probabilities") or result.get("decision_scores") or {}
                        top_score = float(score_map.get(label, 0.0))
                        score_text = f"{top_score:.1%} estimated probability" if kind == "probability" else f"{top_score:.2f} decision score (not a probability)"
                        prediction_rows.append({
                            "Model": model_name,
                            "Predicted emotion": label,
                            "Top score": score_text,
                            "Score type": "Estimated probability" if kind == "probability" else "Decision score",
                        })
                    except Exception as exc:
                        failed_models.append(f"{model_name}: {exc}")

            if failed_models:
                st.warning("Some models could not return a prediction: " + "; ".join(failed_models))
            if prediction_rows:
                results_df = pd.DataFrame(prediction_rows)
                votes = results_df["Predicted emotion"].value_counts().rename_axis("Emotion").reset_index(name="Votes")
                top_emotion = votes.iloc[0]["Emotion"]
                agreement = float(votes.iloc[0]["Votes"] / len(results_df) * 100)
                left, right = st.columns([1.5, 1])
                with left:
                    st.metric("Most common prediction", f"{top_emotion} ({agreement:.0f}% of models)")
                    st.dataframe(results_df, use_container_width=True, hide_index=True)
                    st.caption("Every row is one saved, trained model applied to the same sentence. Probability estimates and SVM decision scores use different scales and should not be compared directly.")
                with right:
                    vote_fig = px.pie(
                        votes, names="Emotion", values="Votes", color="Emotion", hole=0.55,
                        color_discrete_map={name: EMOTION_COLORS.get(name.lower(), "#6366f1") for name in votes["Emotion"]},
                        title="How the models voted",
                    )
                    st.plotly_chart(styled_plotly_chart(vote_fig, height=330), use_container_width=True)
                    st.caption("The chart counts the saved models' top predictions. Agreement does not guarantee the prediction is correct.")
                st.caption("Predictions use cached trained model files; models are not retrained when you submit a sentence.")
# PAGE 4: TEXT FEATURES
elif page == PAGES[3]:
    st.markdown("## See what text clues the trained models use")
    st.markdown("Enter a sentence to compare the saved POS experiment models. These models were trained already; submitting a sentence runs inference only.")
    text = st.text_area("Type a sentence", "moi bohut dukhi, mur kuno nai", height=85)
    pos_models, missing_pos_models = saved_models_for("original", {"sklearn_pos"})
    if missing_pos_models:
        st.caption("Some saved text-feature models are unavailable: " + "; ".join(f"{name} ({reason})" for name, reason in missing_pos_models))

    if st.button("Show text clues and predictions", type="primary"):
        if not text.strip():
            st.warning("Please enter a sentence.")
        elif not pos_models:
            st.error("No trained text-feature models are ready. Check their saved files and model_registry.json.")
        else:
            feat_vec = pos_features(text)
            feat_df = pd.DataFrame([feat_vec], columns=[feature.replace("_", " ").title() for feature in POS_NAMES])
            st.markdown("### Simple clues found in the sentence")
            st.dataframe(feat_df.round(3), use_container_width=True, hide_index=True)
            st.caption("These indicators count things like pronouns, negation, intensifiers, punctuation, and script ratios. They are an explanation aid; the saved POS models use their own TF-IDF and grammatical-tag features.")

            prediction_rows, probability_rows = [], []
            with st.spinner("Running the trained text-feature models..."):
                for model_name, config in pos_models:
                    try:
                        artifacts = load_artifacts(model_name)
                        if artifacts is None:
                            continue
                        result = run_inference(model_name, text, artifacts)
                        labels, scores, kind = saved_score_data(result)
                        label = str(result["label"])
                        score_map = result.get("probabilities") or result.get("decision_scores") or {}
                        top_score = float(score_map.get(label, 0.0))
                        prediction_rows.append({
                            "Trained model": "Text only" if "Only" in model_name else "Text + grammar tags",
                            "Predicted emotion": label,
                            "Top score": f"{top_score:.1%}" if kind == "probability" else f"{top_score:.2f} decision score",
                            "Score type": "Estimated probability" if kind == "probability" else "Decision score",
                        })
                        if result.get("probabilities"):
                            probability_rows.extend({
                                "Emotion": emotion,
                                "Model": "Text only" if "Only" in model_name else "Text + grammar tags",
                                "Score": probability,
                            } for emotion, probability in result["probabilities"].items())
                    except Exception as exc:
                        st.warning(f"{model_name} could not run: {exc}")

            if prediction_rows:
                st.markdown("### Predictions from the trained models")
                st.dataframe(pd.DataFrame(prediction_rows), use_container_width=True, hide_index=True)
                st.caption("Both saved models evaluate the same sentence immediately. The text-only model uses word patterns; the second also uses grammatical tags. The top score is not a calibrated measure of correctness.")
                if probability_rows:
                    probability_df = pd.DataFrame(probability_rows)
                    prob_fig = px.bar(
                        probability_df, x="Emotion", y="Score", color="Model", barmode="group",
                        title="Scores for each emotion", labels={"Score": "Estimated probability", "Emotion": "Emotion"},
                    )
                    st.plotly_chart(styled_plotly_chart(prob_fig, height=360), use_container_width=True)
                    st.caption("The bars compare each saved model's estimated probability across the nine emotions. Larger values indicate the model's preferred labels for this sentence.")
            else:
                st.error("The saved text-feature models did not return predictions. Check that the NLTK tagger data and model files are installed.")
# PAGE 5: MODEL Scores
elif page == PAGES[4]:
    st.markdown("""
    <div class="hero-card" style="padding:1.6rem 2rem; margin-bottom:1.5rem;">
        <div class="hero-eyebrow">📊 Live Benchmarking</div>
        <h2 style="margin:0; font-weight:800; color:#fff;">Compare model scores</h2>
        <p style="color:#94a3b8; font-size:0.92rem; margin:0.3rem 0 0 0;">Compare model accuracy and balanced scores on the test data. Higher scores mean more correct predictions.</p>
    </div>
    """, unsafe_allow_html=True)

    st.info("This page shows scores saved by the original and cleaned training notebooks. Opening the page does not retrain models; sentence predictions use the saved models on the prediction pages.")

    st.markdown("### Saved scores: original vs. cleaned data")
    st.markdown(
        "These saved notebook scores are separate from predictions generated when you enter a sentence. The original summary CSV has one row per model; "
        "the cleaned results CSV contains repeated model names without a run/configuration field, so each saved row is retained and numbered."
    )
    history_dir = APP_DIR.parent
    original_results_path = history_dir / "Emotion_Detection_Ass-Eng_Original_dataset" / "model_comparison_summary.csv"
    cleaned_results_path = history_dir / "Emotion_Detection_Ass-Eng_Cleaned_dataset" / "model_results1.csv"
    original_predictions_path = history_dir / "Emotion_Detection_Ass-Eng_Original_dataset" / "original_test_predictions.csv"
    cleaned_predictions_path = history_dir / "Emotion_Detection_Ass-Eng_Cleaned_dataset" / "cleaned_test_predictions.csv"

    if all(path.exists() for path in [original_results_path, cleaned_results_path]):
        original_history = pd.read_csv(original_results_path)
        cleaned_history = pd.read_csv(cleaned_results_path)
        score_columns = ["Accuracy", "Precision", "Recall", "Macro F1"]
        for frame in [original_history, cleaned_history]:
            for col in score_columns:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame["Run"] = frame.groupby("Model").cumcount() + 1
            repeated = frame["Model"].duplicated(keep=False)
            frame["Model configuration"] = frame["Model"]
            frame.loc[repeated, "Model configuration"] = frame.loc[repeated].apply(
                lambda row: f"{row['Model']} (run {row['Run']})", axis=1
            )
        original_history["Dataset"] = "Original"
        cleaned_runs = cleaned_history.copy()
        # Match the project's result.ipynb summary: report the best saved score
        # per cleaned model, while keeping every source row inspectable below.
        cleaned_history = cleaned_history.groupby("Model", as_index=False)[score_columns].max()
        cleaned_history["Model configuration"] = cleaned_history["Model"]
        cleaned_history["Dataset"] = "Cleaned"
        history = pd.concat([original_history, cleaned_history], ignore_index=True)

        history_metric = st.selectbox("Saved results: compare by", score_columns, index=3, key="historical_metric", format_func=lambda value: {"Accuracy": "Accuracy", "Precision": "Balanced precision", "Recall": "Balanced recall", "Macro F1": "Balanced F1 score"}[value])
        history_fig = px.bar(
            history, x="Model configuration", y=history_metric, color="Dataset", barmode="group",
            color_discrete_map={"Original": "#6366f1", "Cleaned": "#10b981"},
            labels={"Model configuration": "Model (run number where repeated)", history_metric: f"{history_metric} (0–1)"},
            title=f"Saved {history_metric} by dataset and model",
        )
        history_fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(styled_plotly_chart(history_fig, height=430), use_container_width=True)
        st.caption("Each bar reproduces one saved results row; higher values are better. The test sets differ in size and the files do not document matched splits or identical model settings, so this is a historical comparison, not a controlled before/after experiment.")
        model_comparison = original_history[["Model", *score_columns]].merge(
            cleaned_history[["Model", *score_columns]], on="Model", how="outer", suffixes=(" (Original)", " (Cleaned)"), indicator=True
        )
        for metric in score_columns:
            original_col, cleaned_col = f"{metric} (Original)", f"{metric} (Cleaned)"
            if original_col in model_comparison and cleaned_col in model_comparison:
                model_comparison[f"{metric} change (Cleaned - Original)"] = model_comparison[cleaned_col] - model_comparison[original_col]
        model_comparison = model_comparison.rename(columns={"_merge": "Available in"})
        st.markdown("**Matched model summary and score changes**")
        st.dataframe(model_comparison.round(4), use_container_width=True, hide_index=True)
        st.caption("The cleaned score for each model is the maximum saved value per metric, matching the aggregation used by the project's result notebook. Positive change means that metric is higher in the cleaned summary. A model missing from one side has no paired comparison.")
        with st.expander("Inspect every raw cleaned result row"):
            st.dataframe(cleaned_runs[["Model", "Run", "Accuracy", "Precision", "Recall", "Macro F1"]].round(4), use_container_width=True, hide_index=True)
            st.caption("The cleaned CSV repeats some model names and does not say which text representation or settings distinguish those runs. This table preserves every row before the per-model maximum summary above.")
        st.caption("Accuracy is the fraction of correct predictions; precision, recall, and Macro F1 are saved summary metrics. The source results use different test sets and do not document matched split indices, so score changes are historical evidence rather than a controlled cleaning-only effect.")
    else:
        st.warning("The original and cleaned historical model-results CSVs were not found in their expected project folders.")

    st.markdown("#### Saved test results for BiLSTM")
    st.markdown("The original and cleaned BiLSTM notebooks exported these prediction files. The dashboard recomputes test accuracy and per-emotion metrics from the saved labels, independently of the summary tables.")
    if original_predictions_path.exists() and cleaned_predictions_path.exists():
        prediction_frames = {
            "Original": pd.read_csv(original_predictions_path),
            "Cleaned": pd.read_csv(cleaned_predictions_path),
        }
        labels = sorted(set().union(*[
            set(frame["actual_emotion"].astype(str)) | set(frame["predicted_emotion"].astype(str))
            for frame in prediction_frames.values()
        ]))
        overall_rows, class_tables = [], {}
        for dataset_name, frame in prediction_frames.items():
            truth = frame["actual_emotion"].astype(str)
            pred = frame["predicted_emotion"].astype(str)
            correct = truth == pred
            overall_rows.append({"Dataset": dataset_name, "Test rows": len(frame), "Correct predictions": int(correct.sum()), "Accuracy from predictions": float(correct.mean())})
            precision, recall, f1, support = precision_recall_fscore_support(truth, pred, labels=labels, zero_division=0)
            class_tables[dataset_name] = pd.DataFrame({
                "Emotion": labels,
                f"{dataset_name} support": support,
                f"{dataset_name} precision": precision,
                f"{dataset_name} recall": recall,
                f"{dataset_name} F1": f1,
            })

        overall = pd.DataFrame(overall_rows)
        overall_display = overall.copy()
        overall_display["Accuracy from predictions"] = overall_display["Accuracy from predictions"].map(lambda value: f"{value:.1%}")
        st.dataframe(overall_display, use_container_width=True, hide_index=True)
        st.caption("Accuracy is correct predictions divided by test rows. These exported test sets contain different numbers of examples, so compare rates rather than raw correct counts.")

        class_comparison = class_tables["Original"].merge(class_tables["Cleaned"], on="Emotion")
        f1_chart = class_comparison.melt(id_vars="Emotion", value_vars=["Original F1", "Cleaned F1"], var_name="Dataset", value_name="F1")
        f1_chart["Dataset"] = f1_chart["Dataset"].str.replace(" F1", "", regex=False)
        fig_f1 = px.bar(
            f1_chart, x="Emotion", y="F1", color="Dataset", barmode="group",
            color_discrete_map={"Original": "#6366f1", "Cleaned": "#10b981"},
            title="BiLSTM F1 by emotion, recomputed from saved predictions",
            labels={"F1": "F1 score (0–1)", "Emotion": "True emotion"},
        )
        fig_f1.update_yaxes(range=[0, 1.05])
        st.plotly_chart(styled_plotly_chart(fig_f1, height=390), use_container_width=True)
        st.caption("Per-class F1 balances precision and recall. Support columns show the true test examples available for each emotion; lower support makes class-level results less stable.")
        st.dataframe(class_comparison.round(3), use_container_width=True, hide_index=True)

        with st.expander("View original and cleaned BiLSTM confusion matrices"):
            matrix_columns = st.columns(2)
            for column, dataset_name in zip(matrix_columns, ["Original", "Cleaned"]):
                frame = prediction_frames[dataset_name]
                matrix = confusion_matrix(frame["actual_emotion"].astype(str), frame["predicted_emotion"].astype(str), labels=labels)
                fig_matrix = px.imshow(
                    matrix, x=labels, y=labels, text_auto=True, color_continuous_scale="Viridis",
                    labels={"x": "Predicted emotion", "y": "True emotion"}, title=f"{dataset_name} BiLSTM",
                )
                with column:
                    st.plotly_chart(styled_plotly_chart(fig_matrix, height=440), use_container_width=True)
            st.caption("Rows are true emotions and columns are predicted emotions. Diagonal values are correct; off-diagonal values are mistakes. Counts depend on each dataset's test class support.")

        consistency_rows = []
        for dataset_name, result_frame in [("Original", original_history if "original_history" in locals() else pd.DataFrame()), ("Cleaned", cleaned_history if "cleaned_history" in locals() else pd.DataFrame())]:
            if not result_frame.empty and (result_frame["Model"] == "BiLSTM").any():
                reported = float(result_frame.loc[result_frame["Model"] == "BiLSTM", "Accuracy"].iloc[0])
                recalculated = float(overall.loc[overall["Dataset"] == dataset_name, "Accuracy from predictions"].iloc[0])
                consistency_rows.append({"Dataset": dataset_name, "Summary CSV accuracy": reported, "Prediction CSV accuracy": recalculated, "Difference": recalculated - reported})
        if consistency_rows:
            st.markdown("**Cross-check of saved BiLSTM artifacts**")
            st.dataframe(pd.DataFrame(consistency_rows).round(4), use_container_width=True, hide_index=True)
            st.caption("The saved summary and prediction files report different BiLSTM accuracies. This suggests they may come from different runs/checkpoints. The per-class chart uses the prediction CSV and should not be presented as the same run as the summary score without checking the notebook exports.")
    else:
        st.info("Both original and cleaned BiLSTM prediction files are needed for per-class comparison.")

# PAGE 6: RESEARCH DIAGNOSTICS & ERROR ANALYSIS
else:
    st.markdown("""
    <div class="hero-card" style="padding:1.6rem 2rem; margin-bottom:1.5rem;">
        <div class="hero-eyebrow">🔎 Qualitative Diagnostics</div>
        <h2 style="margin:0; font-weight:800; color:#fff;">Understand model errors</h2>
        <p style="color:#94a3b8; font-size:0.92rem; margin:0.3rem 0 0 0;">See which emotions get mixed up and review sentences the models classified incorrectly.</p>
    </div>
    """, unsafe_allow_html=True)

    col_dist, col_cm = st.columns([1, 1.4])
    with col_dist:
        st.markdown("<h4 style='color:#f8fafc;'>How many examples are in each emotion?</h4>", unsafe_allow_html=True)
        dist_df = counts.reset_index()
        dist_df.columns = ["Emotion", "Count"]
        fig_dist = px.bar(
            dist_df, x="Emotion", y="Count", color="Emotion",
            color_discrete_map={label: EMOTION_COLORS.get(label.lower(), "#6366f1") for label in dist_df["Emotion"]},
        )
        st.plotly_chart(styled_plotly_chart(fig_dist, height=320), use_container_width=True)
        st.caption("This chart describes the selected dataset's class balance, not model quality.")

    with col_cm:
        st.markdown("<h4 style='color:#f8fafc;'>Where does the trained BiLSTM make mistakes?</h4>", unsafe_allow_html=True)
        saved_variant = st.radio("Saved test results", ["Original", "Cleaned"], horizontal=True, key="diag_var")
        pred_path = APP_DIR.parent / ("Emotion_Detection_Ass-Eng_Original_dataset" if saved_variant == "Original" else "Emotion_Detection_Ass-Eng_Cleaned_dataset") / ("original_test_predictions.csv" if saved_variant == "Original" else "cleaned_test_predictions.csv")
        if pred_path.exists():
            saved_predictions = pd.read_csv(pred_path)
            cm_labels = sorted(set(saved_predictions["actual_emotion"].astype(str)) | set(saved_predictions["predicted_emotion"].astype(str)))
            cm_values = confusion_matrix(saved_predictions["actual_emotion"].astype(str), saved_predictions["predicted_emotion"].astype(str), labels=cm_labels)
            fig_cm = px.imshow(
                cm_values, x=cm_labels, y=cm_labels, text_auto=True, color_continuous_scale="Viridis",
                labels={"x": "Predicted emotion", "y": "True emotion"}, title=f"{saved_variant} BiLSTM test results",
            )
            st.plotly_chart(styled_plotly_chart(fig_cm, height=390), use_container_width=True)
            st.caption("This matrix uses predictions saved from the trained BiLSTM. Rows are true emotions; columns are predictions. Diagonal cells are correct; other cells show the mistakes.")
        else:
            st.warning(f"Saved {saved_variant.lower()} BiLSTM predictions were not found.")

    st.markdown("### Sentences the trained BiLSTM got wrong")
    if pred_path.exists():
        saved_errors = saved_predictions[saved_predictions["actual_emotion"].astype(str) != saved_predictions["predicted_emotion"].astype(str)].copy()
        error_pairs = saved_errors.groupby(["actual_emotion", "predicted_emotion"]).size().reset_index(name="Error count").sort_values("Error count", ascending=False)
        st.caption(f"Showing errors from the saved {saved_variant.lower()} test predictions: {len(saved_errors):,} incorrect rows out of {len(saved_predictions):,} test sentences.")
        st.dataframe(error_pairs, use_container_width=True, hide_index=True)
        st.caption("Each row pairs the correct emotion with the emotion the model predicted. The count is how many test sentences had that exact mistake.")
        st.dataframe(saved_errors[["sentence", "actual_emotion", "predicted_emotion"]].head(50), use_container_width=True, hide_index=True)
        st.caption("These are the first 50 saved mistakes for the selected trained BiLSTM; inspect their wording to understand errors the counts alone cannot explain.")
    else:
        st.info("Saved BiLSTM test predictions are needed to show these errors.")
    st.markdown("### Saved original-versus-cleaned error analysis")
    st.markdown(
        "The following views use the project's exported BiLSTM error-analysis CSVs. The earlier matrix and examples come from the saved test-prediction files; no models are retrained on this page."
    )
    error_dir = APP_DIR.parent / "Analysis" / "Error_Analysis"
    overlap_path = error_dir / "error_overlap_all.csv"
    comparison_path = error_dir / "original_vs_cleaned_error_comparison.csv"
    if overlap_path.exists() and comparison_path.exists():
        overlap_saved = pd.read_csv(overlap_path)
        comparison_saved = pd.read_csv(comparison_path)

        def paired_outcomes(frame, original_col, cleaned_col, cohort_name):
            original_ok = frame[original_col].astype(str).str.lower().eq("true")
            cleaned_ok = frame[cleaned_col].astype(str).str.lower().eq("true")
            return {
                "Cohort file": cohort_name,
                "Paired rows": len(frame),
                "Both correct": int((original_ok & cleaned_ok).sum()),
                "Both incorrect": int((~original_ok & ~cleaned_ok).sum()),
                "Cleaning helped": int((~original_ok & cleaned_ok).sum()),
                "Cleaning hurt": int((original_ok & ~cleaned_ok).sum()),
                "Original correct (%)": round(float(original_ok.mean() * 100), 1),
                "Cleaned correct (%)": round(float(cleaned_ok.mean() * 100), 1),
            }

        outcome_rows = [
            paired_outcomes(overlap_saved, "original_correct", "cleaned_correct", "error_overlap_all.csv"),
            paired_outcomes(comparison_saved, "correct_original", "correct_cleaned", "original_vs_cleaned_error_comparison.csv"),
        ]
        outcomes = pd.DataFrame(outcome_rows)
        st.markdown("#### When cleaning helped or hurt")
        st.dataframe(outcomes, use_container_width=True, hide_index=True)
        st.caption("Each row is computed only within the named file. ‘Cleaning helped’ means the original prediction was wrong and the cleaned prediction was right; ‘hurt’ means the reverse. These files contain different numbers of paired rows, so their counts and rates must not be merged.")

        outcome_chart_data = outcomes.melt(
            id_vars="Cohort file",
            value_vars=["Both correct", "Both incorrect", "Cleaning helped", "Cleaning hurt"],
            var_name="Outcome",
            value_name="Paired sentences",
        )
        outcome_fig = px.bar(
            outcome_chart_data, x="Outcome", y="Paired sentences", color="Cohort file", barmode="group",
            title="Original and cleaned correctness outcomes by saved comparison file",
            labels={"Paired sentences": "Number of paired rows", "Cohort file": "Source cohort"},
        )
        st.plotly_chart(styled_plotly_chart(outcome_fig, height=370), use_container_width=True)
        st.caption("The chart compares outcome counts within each source file. The Error_Analysis notebook explicitly deduplicates predictions and inner-joins on sentence plus actual label, producing the 292-row matched cohort. The separate 365-row comparison export has different totals and should be treated as a different cohort/version.")

        st.warning("Do not combine the 292-row matched overlap and the 365-row comparison export. The notebook's matched cohort is the appropriate source for sentence-by-sentence cleaning effects; the larger export needs its provenance checked.")

        st.markdown("#### Why did the reported accuracy drop, and what can improve it?")
        original_prediction_path = APP_DIR.parent / "Emotion_Detection_Ass-Eng_Original_dataset" / "original_test_predictions.csv"
        cleaned_prediction_path = APP_DIR.parent / "Emotion_Detection_Ass-Eng_Cleaned_dataset" / "cleaned_test_predictions.csv"
        if original_prediction_path.exists() and cleaned_prediction_path.exists():
            original_pred_df = pd.read_csv(original_prediction_path)
            cleaned_pred_df = pd.read_csv(cleaned_prediction_path)
            original_y = original_pred_df["actual_emotion"].astype(str)
            original_hat = original_pred_df["predicted_emotion"].astype(str)
            cleaned_y = cleaned_pred_df["actual_emotion"].astype(str)
            cleaned_hat = cleaned_pred_df["predicted_emotion"].astype(str)
            original_accuracy = float((original_y == original_hat).mean())
            cleaned_accuracy = float((cleaned_y == cleaned_hat).mean())
            _, _, original_macro_f1, _ = precision_recall_fscore_support(original_y, original_hat, average="macro", zero_division=0)
            _, _, cleaned_macro_f1, _ = precision_recall_fscore_support(cleaned_y, cleaned_hat, average="macro", zero_division=0)
            a, b, c, d = st.columns(4)
            a.metric("Original prediction accuracy", f"{original_accuracy:.1%}", help=f"Recomputed from {len(original_pred_df):,} saved BiLSTM predictions.")
            b.metric("Cleaned prediction accuracy", f"{cleaned_accuracy:.1%}", delta=f"{(cleaned_accuracy-original_accuracy)*100:.1f} pp", help=f"Recomputed from {len(cleaned_pred_df):,} saved BiLSTM predictions.")
            c.metric("Original macro F1", f"{original_macro_f1:.1%}", help="Unweighted average of the nine class F1 scores.")
            d.metric("Cleaned macro F1", f"{cleaned_macro_f1:.1%}", delta=f"{(cleaned_macro_f1-original_macro_f1)*100:.1f} pp", help="Unweighted average of the nine class F1 scores.")

            labels_for_report = sorted(set(original_y) | set(original_hat) | set(cleaned_y) | set(cleaned_hat))
            class_rows = []
            for dataset_name, truth, pred in [("Original", original_y, original_hat), ("Cleaned", cleaned_y, cleaned_hat)]:
                p_cls, r_cls, f_cls, support = precision_recall_fscore_support(truth, pred, labels=labels_for_report, zero_division=0)
                for label, p_val, r_val, f_val, n in zip(labels_for_report, p_cls, r_cls, f_cls, support):
                    class_rows.append({"Dataset": dataset_name, "Emotion": label, "Test support": int(n), "Precision": p_val, "Recall": r_val, "F1": f_val})
            class_results = pd.DataFrame(class_rows)
            class_table = class_results.pivot(index="Emotion", columns="Dataset", values=["Test support", "Recall", "F1"])
            class_table.columns = [f"{dataset} {metric}" for metric, dataset in class_table.columns]
            st.dataframe(class_table.reset_index().round(3), use_container_width=True, hide_index=True)
            st.caption("This table shows the saved test-set support and BiLSTM class scores. In the original test set each emotion has 166–167 cases; cleaned test support ranges from 25 (surprise) to 167. Smaller or changed class support makes accuracy less directly comparable and class rates less stable.")

        st.markdown(
            "**What the saved evidence suggests**\n\n"
            "- The cleaned corpus has 5,643 rows versus 10,000 original rows, so the model had fewer training examples. The class distribution also shifts: some emotions have far fewer cleaned examples, which can weaken learned boundaries and minority-class recall.\n"
            "- The test sets are not the same size or class mix (1,500 original versus 847 cleaned). Accuracy is support-weighted, so a different mix of easy and difficult emotion classes changes the headline score even without a pure model-quality change. Macro F1 is more useful alongside accuracy here.\n"
            "- Cleaning has mixed effects on the 292 sentences the notebook actually matched by sentence and label: it fixed 39 errors and introduced 42. That is a net three fewer correct predictions in this overlap, not proof that every cleaned example became worse.\n"
            "- The notebook's prediction-derived scores are about 85.2% original and 73.8% cleaned; the separate summary CSVs report 88.4% and 77.2% for BiLSTM. These saved artifacts likely come from different runs/checkpoints, so first make the reported run reproducible."
        )
        st.markdown(
            "**Recommended improvement steps**\n\n"
            "1. Compare both preprocessing versions on the same deduplicated, stratified holdout examples and record the random seed, row IDs, and model checkpoint. Keep the test set untouched during tuning.\n"
            "2. Address class imbalance in training with class-weighted loss or carefully sampled/augmented minority examples; do not rebalance the test set. Select models using macro F1 and per-class recall as well as accuracy.\n"
            "3. Audit the cleaning rules for emotion cues such as negation, intensifiers, punctuation, Assamese spellings, and code-mixed words. Keep transformations only when paired validation shows they help.\n"
            "4. Tune the BiLSTM with stratified validation, early stopping, and class weights; review the per-emotion errors after each change. The low cleaned support for surprise, anticipation, disgust, and fear makes these classes especially important to monitor."
        )

    misclassified_files = {
        "Original BiLSTM errors": error_dir / "original_misclassified_sentences.csv",
        "Cleaned BiLSTM errors": error_dir / "cleaned_misclassified_sentences.csv",
    }
    available_misclassified = {name: path for name, path in misclassified_files.items() if path.exists()}
    if available_misclassified:
        st.markdown("#### Emotions the model often mixes up")
        error_pair_views = []
        for dataset_name, path in available_misclassified.items():
            frame = pd.read_csv(path)
            if {"actual_emotion", "predicted_emotion"}.issubset(frame.columns):
                counts_by_pair = frame.groupby(["actual_emotion", "predicted_emotion"]).size().reset_index(name="Error count")
                counts_by_pair["Dataset"] = dataset_name.replace(" BiLSTM errors", "")
                error_pair_views.append(counts_by_pair)
        if error_pair_views:
            pair_data = pd.concat(error_pair_views, ignore_index=True)
            pair_data["Error pair"] = pair_data["actual_emotion"] + " → " + pair_data["predicted_emotion"]
            top_pairs = pair_data.groupby("Error pair")["Error count"].sum().nlargest(12).index
            top_pair_data = pair_data[pair_data["Error pair"].isin(top_pairs)]
            pair_fig = px.bar(
                top_pair_data, x="Error pair", y="Error count", color="Dataset", barmode="group",
                title="Most common true-emotion → predicted-emotion mistakes",
                labels={"Error pair": "True emotion → predicted emotion", "Error count": "Misclassified rows"},
                color_discrete_map={"Original": "#6366f1", "Cleaned": "#10b981"},
            )
            st.plotly_chart(styled_plotly_chart(pair_fig, height=430), use_container_width=True)
            st.caption("These counts include only misclassified rows from each saved BiLSTM error CSV. For example, ‘joy → sadness’ means the gold label was joy and the model predicted sadness. They are not normalized by class support, so use the table to identify frequent error patterns, not compare per-class error rates.")
            st.dataframe(pair_data.sort_values(["Dataset", "Error count"], ascending=[True, False]), use_container_width=True, hide_index=True)

        st.markdown("#### Read example sentences")
        example_options = {**available_misclassified}
        for label, filename in [
            ("Cleaning helped", "cleaning_helped.csv"),
            ("Cleaning hurt", "cleaning_hurt.csv"),
            ("Both models correct", "both_models_correct.csv"),
            ("Both models incorrect", "both_models_incorrect.csv"),
        ]:
            candidate = error_dir / filename
            if candidate.exists():
                example_options[label] = candidate
        selected_examples = st.selectbox("Choose saved example set", list(example_options), key="saved_error_examples")
        example_frame = pd.read_csv(example_options[selected_examples])
        st.caption(f"{selected_examples}: {len(example_frame):,} saved rows. These are the actual examples in the chosen CSV, not a random sample.")
        st.dataframe(example_frame.head(100), use_container_width=True, hide_index=True)
        st.caption("Original and cleaned columns show the text and predictions before/after preprocessing. ‘Actual’ is the annotated class; a prediction matching it is correct. The view is limited to the first 100 rows for readability.")
    else:
        st.info("Saved BiLSTM misclassification CSVs were not found in Analysis/Error_Analysis.")
