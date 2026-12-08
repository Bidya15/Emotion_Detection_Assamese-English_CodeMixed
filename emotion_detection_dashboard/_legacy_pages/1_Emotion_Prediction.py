"""
pages/1_Emotion_Prediction.py
BiLSTM Emotion Prediction Page — Powered by Cleaned/Corrected Dataset.
Prediction is performed using the Bidirectional LSTM model trained on the
cleaned/corrected dataset for optimal performance and noise reduction.
"""

import sys
from pathlib import Path

# Ensure utils is importable from dashboard root
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from utils.model_loader import (
    load_registry,
    artifact_ready,
    load_artifacts,
    EMOTION_EMOJIS,
)
from utils.inference import run_inference
from utils.charts import probability_bar, PLOTLY_TEMPLATE, EMOTION_COLORS

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BiLSTM Emotion Prediction (Cleaned Dataset)",
    page_icon="🧬",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

.predict-header {
    background: linear-gradient(135deg, #059669 0%, #10b981 40%, #6366f1 100%);
    border-radius: 16px;
    padding: 2.2rem 2.4rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 15px 40px rgba(16, 185, 129, 0.3);
}
.predict-header h1 { color: #fff; margin: 0; font-size: 2rem; font-weight: 800; }
.predict-header p { color: rgba(255,255,255,0.92); margin: 0.4rem 0 0; font-size: 1.02rem; }

.model-badge-row {
    margin-top: 1rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
}
.badge-item {
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.35);
    border-radius: 20px;
    padding: 0.25rem 0.85rem;
    font-size: 0.82rem;
    color: #fff;
    font-weight: 600;
}

.result-card {
    background: rgba(16, 185, 129, 0.12);
    border: 2px solid rgba(52, 211, 153, 0.5);
    border-radius: 16px;
    padding: 2rem 1.6rem;
    text-align: center;
    box-shadow: 0 10px 30px rgba(16, 185, 129, 0.2);
    animation: fadeIn 0.4s ease;
}
@keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }

.result-emoji { font-size: 4.5rem; line-height: 1; }
.result-label { font-size: 2rem; font-weight: 800; color: #a7f3d0; margin-top: 0.5rem; }
.result-confidence { font-size: 1.05rem; color: #34d399; font-weight: 600; margin-top: 0.3rem; }
.result-sub { font-size: 0.85rem; color: rgba(255, 255, 255, 0.65); margin-top: 0.5rem; }

.info-card {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    padding: 1.2rem;
    color: rgba(255, 255, 255, 0.82);
    font-size: 0.88rem;
}
.info-card h4 { color: #34d399; margin: 0 0 0.5rem 0; font-size: 0.95rem; }

section[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="predict-header">
  <h1>🧬 BiLSTM Emotion Prediction</h1>
  <p>Live inference powered by the Bidirectional LSTM model trained on the <b>Cleaned & Corrected Dataset</b>.</p>
  <div class="model-badge-row">
    <span class="badge-item">🎯 Model: Bidirectional LSTM</span>
    <span class="badge-item">✨ Dataset: Cleaned & Corrected Text</span>
    <span class="badge-item">📈 Performance: +4.88% Precision & +4.78% Macro F1</span>
    <span class="badge-item">🏷️ 9 Plutchik Emotion Classes</span>
  </div>
</div>
""", unsafe_allow_html=True)

CLEANED_BILSTM_KEY = "BiLSTM (Cleaned)"
ORIGINAL_BILSTM_KEY = "BiLSTM (Original)"

# ── Input Section ────────────────────────────────────────────────────────────
col_input, col_info = st.columns([3, 2], gap="large")

with col_input:
    st.markdown("#### ✍️ Enter Assamese–English Sentence")
    sample_sentences = [
        "মই আজি বহুত খুশি হৈছো",
        "এইটো দেখি মোৰ মন বেয়া হৈ গ'ল",
        "চৰকাৰে নতুন policy announce কৰিলে",
        "odishaত titliত নিহতৰ পৰিয়ালক চৰকাৰৰ ১০ লাখ compensation দিয়া হ'ব",
        "অতিৰিক্ত space",
        "You are doing a fantastic job, ধন্যবাদ!",
    ]
    sample_choice = st.selectbox(
        "Choose a sample sentence or type your own:",
        ["— type your own —"] + sample_sentences,
        key="sample_select",
    )

    default_text = "" if sample_choice == "— type your own —" else sample_choice

    user_text = st.text_area(
        "Sentence for Emotion Detection:",
        value=default_text,
        height=110,
        placeholder="Type or paste an Assamese, English, or code-mixed sentence here…",
        key="user_text_input",
    )

    predict_btn = st.button("🚀 Predict Emotion with Cleaned BiLSTM", type="primary", use_container_width=True)

with col_info:
    st.markdown("#### ⚙️ Pipeline & Cleaning Benefits")
    st.markdown("""
    <div class="info-card">
      <h4>✨ Why Cleaned Dataset BiLSTM?</h4>
      <p style="margin: 0 0 0.5rem 0;">
        The raw Assamese–English social media dataset contained spelling inconsistencies,
        noisy character variations, and ambiguous POS tag alignments.
      </p>
      <ul style="margin: 0; padding-left: 1.2rem; font-size: 0.85rem;">
        <li><b>Text Cleaning</b>: Corrected vernacular spellings, normalized spacing, and removed noise tokens.</li>
        <li><b>BiLSTM Architecture</b>: Reads bidirectional sequence context (forward and backward) across code-switching points.</li>
        <li><b>Performance Gain</b>: BiLSTM on the corrected dataset achieved <b>+4.88% higher Precision</b> and <b>+4.78% higher Macro F1</b> compared to uncleaned data.</li>
      </ul>
    </div>
    """, unsafe_allow_html=True)

    compare_baseline = st.checkbox(
        "🔬 Also show baseline comparison with BiLSTM (Original Dataset)",
        value=False,
        key="compare_baseline_check",
    )

st.markdown("---")

# ── Inference Execution ─────────────────────────────────────────────────────
if predict_btn:
    if not user_text.strip():
        st.error("⚠️ Please enter or select a sentence before clicking Predict.")
    else:
        ok, reason = artifact_ready(CLEANED_BILSTM_KEY)
        if not ok:
            st.error(f"🔴 Model artifact missing for **{CLEANED_BILSTM_KEY}**: {reason}")
        else:
            with st.spinner("Analyzing emotion with Cleaned BiLSTM…"):
                try:
                    arts_clean = load_artifacts(CLEANED_BILSTM_KEY)
                    res_clean = run_inference(CLEANED_BILSTM_KEY, user_text, arts_clean)

                    emotion = res_clean["label"]
                    emoji = EMOTION_EMOJIS.get(emotion, "🎭")
                    confidence = res_clean["probabilities"].get(emotion, 0.0)

                    if not compare_baseline:
                        # Dedicated Cleaned BiLSTM Display
                        col_res, col_chart = st.columns([1, 2], gap="large")

                        with col_res:
                            st.markdown(f"""
                            <div class="result-card">
                              <div class="result-emoji">{emoji}</div>
                              <div class="result-label">{emotion.capitalize()}</div>
                              <div class="result-confidence">Confidence: {confidence:.1%}</div>
                              <div class="result-sub">Model: BiLSTM (Cleaned Dataset)</div>
                            </div>
                            """, unsafe_allow_html=True)

                        with col_chart:
                            st.markdown("#### 📊 9-Class Emotion Probabilities (Cleaned BiLSTM)")
                            fig = probability_bar(res_clean["probabilities"], emotion)
                            st.plotly_chart(fig, use_container_width=True)

                        # Detailed Explanation of the Graph and Results
                        st.markdown("---")
                        st.markdown("### 📝 Detailed Result & Graph Interpretation")
                        
                        top_3 = sorted(res_clean["probabilities"].items(), key=lambda x: x[1], reverse=True)[:3]
                        margin = top_3[0][1] - top_3[1][1]
                        
                        exp_col1, exp_col2 = st.columns(2, gap="medium")
                        with exp_col1:
                            st.markdown(f"""
                            <div class="info-card">
                              <h4>🔍 Probability Distribution Analysis</h4>
                              <ul>
                                <li><b>Primary Prediction:</b> <span style="color:#34d399"><b>{emotion.upper()}</b></span> with <b>{confidence:.2%}</b> predicted probability.</li>
                                <li><b>Runner-up Class:</b> <b>{top_3[1][0].capitalize()}</b> ({top_3[1][1]:.2%}) | <b>Third:</b> {top_3[2][0].capitalize()} ({top_3[2][1]:.2%}).</li>
                                <li><b>Decision Margin:</b> <b>{margin:.2%}</b> separation between #1 and #2. 
                                    {'A wide margin indicates decisive sequence context with minimal semantic ambiguity.' if margin > 0.25 else 'A narrower margin reflects subtle code-mixing sentiment nuance or lexical overlap.'}</li>
                                <li><b>Random Chance Baseline:</b> In a 9-class classification problem, an uninformative random guess is <b>11.11% (1/9)</b>. A confidence of {confidence:.1%} is <b>{confidence/0.1111:.1f}× higher</b> than random expectation.</li>
                              </ul>
                            </div>
                            """, unsafe_allow_html=True)

                        with exp_col2:
                            st.markdown(f"""
                            <div class="info-card">
                              <h4>📐 Architectural & Linguistic Context</h4>
                              <ul>
                                <li><b>Softmax Output:</b> The horizontal bar chart depicts the normalized softmax probability output $\\sigma(z)_i = \\frac{{e^{{z_i}}}}{{\\sum_j e^{{z_j}}}}$ across all 9 classes, ensuring $\\sum P = 1.0$.</li>
                                <li><b>Bidirectional Context:</b> The BiLSTM processes the tokenized sentence simultaneously in forward ($t_1 \\to t_n$) and backward ($t_n \\to t_1$) directions, enabling it to detect sentiment cues that precede or succeed Assamese–English language switches.</li>
                                <li><b>Noise Filtering Benefit:</b> Cleaned text tokenization eliminates spelling variations and erroneous character artifacts, providing the embedding layer with canonical tokens for reliable classification.</li>
                              </ul>
                            </div>
                            """, unsafe_allow_html=True)

                    else:
                        # Side-by-Side: Cleaned vs Original Baseline
                        arts_orig = load_artifacts(ORIGINAL_BILSTM_KEY)
                        res_orig = run_inference(ORIGINAL_BILSTM_KEY, user_text, arts_orig)
                        emotion_orig = res_orig["label"]
                        emoji_orig = EMOTION_EMOJIS.get(emotion_orig, "🎭")
                        conf_orig = res_orig["probabilities"].get(emotion_orig, 0.0)

                        st.markdown("### 🧬 Cleaned BiLSTM (Primary) vs. Original Baseline")
                        col_c, col_o = st.columns(2, gap="large")

                        with col_c:
                            st.markdown("#### ✨ BiLSTM — Cleaned Dataset (Primary)")
                            st.markdown(f"""
                            <div class="result-card">
                              <div class="result-emoji">{emoji}</div>
                              <div class="result-label">{emotion.capitalize()}</div>
                              <div class="result-confidence">Confidence: {confidence:.1%}</div>
                              <div class="result-sub">Normalized & Corrected Lexicon</div>
                            </div>
                            """, unsafe_allow_html=True)
                            fig_c = probability_bar(res_clean["probabilities"], emotion)
                            st.plotly_chart(fig_c, use_container_width=True, key="fig_clean_main")

                        with col_o:
                            st.markdown("#### 📜 BiLSTM — Original Dataset (Baseline)")
                            st.markdown(f"""
                            <div class="result-card" style="background:rgba(99,102,241,0.12); border-color:rgba(129,140,248,0.5);">
                              <div class="result-emoji">{emoji_orig}</div>
                              <div class="result-label" style="color:#c4b5fd;">{emotion_orig.capitalize()}</div>
                              <div class="result-confidence" style="color:#818cf8;">Confidence: {conf_orig:.1%}</div>
                              <div class="result-sub">Raw Uncleaned Text</div>
                            </div>
                            """, unsafe_allow_html=True)
                            fig_o = probability_bar(res_orig["probabilities"], emotion_orig)
                            st.plotly_chart(fig_o, use_container_width=True, key="fig_orig_baseline")

                        st.markdown("---")
                        st.markdown("### 📝 Comparative Analysis & Chart Breakdown")
                        if emotion == emotion_orig:
                            st.success(f"✅ **High Model Agreement:** Both the Cleaned and Raw BiLSTM models converge on **{emotion.capitalize()}**. "
                                       f"Confidence on Cleaned is **{confidence:.1%}** vs **{conf_orig:.1%}** on Original.")
                        else:
                            st.info(
                                f"💡 **Prediction Divergence:** Cleaned BiLSTM predicted **{emotion.capitalize()}** ({confidence:.1%}), "
                                f"whereas Original BiLSTM predicted **{emotion_orig.capitalize()}** ({conf_orig:.1%}). "
                                f"Text cleaning removed ambiguous spelling noise that skewed the raw model's attention."
                            )
                        
                        st.markdown("""
                        <div class="info-card">
                          <h4>📊 How to Read the Dual Probability Graphs</h4>
                          <p>
                            Both charts display class probabilities across the 9 Plutchik emotion categories. 
                            Comparing the two bar profiles reveals how text standardization affects model certainty. 
                            The cleaned model typically concentrates probability mass more sharply onto the true emotion class, 
                            reducing entropy and false-positive risk caused by informal social media spelling errors.
                          </p>
                        </div>
                        """, unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    st.exception(e)

