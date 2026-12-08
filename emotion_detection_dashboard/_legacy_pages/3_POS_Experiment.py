"""
pages/3_POS_Experiment.py
Dedicated POS-feature experiment comparison page.
Shows historical results and (when artifacts are available) live predictions.
"""

import sys
from pathlib import Path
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
from utils.inference import predict_pos_tfidf_only, predict_pos_tfidf_plus_pos
from utils.charts import pos_comparison_bar, probability_bar

st.set_page_config(
    page_title="POS Feature Experiment",
    page_icon="🔬",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
.page-header {
    background: linear-gradient(90deg, #f093fb, #f5576c);
    border-radius: 14px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
}
.page-header h1 { color: #fff; margin: 0; font-size: 1.9rem; font-weight: 800; }
.page-header p { color: rgba(255,255,255,0.85); margin: 0.3rem 0 0; }
.pipeline-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px;
    padding: 1.2rem;
    height: 100%;
}
.pipeline-card h3 { font-size: 1rem; color: #a78bfa; margin-bottom: 0.6rem; }
.pipeline-card p, .pipeline-card li { font-size: 0.88rem; color: rgba(255,255,255,0.75); }
.pending-badge {
    background: rgba(245,158,11,0.15);
    border: 1px solid rgba(245,158,11,0.4);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: #fcd34d;
    font-size: 0.9rem;
}
.result-side {
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.4);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.result-side .label { font-size: 1.3rem; font-weight: 700; color: #e2e8f0; }
section[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="page-header">
  <h1>🔬 POS Feature Experiment</h1>
  <p>Comparing TF-IDF only vs. TF-IDF + NLTK POS features for emotion classification.</p>
</div>
""", unsafe_allow_html=True)

registry = load_registry()
POS_TFIDF_NAME = "POS Experiment — TF-IDF Only"
POS_COMBINED_NAME = "POS Experiment — TF-IDF + POS"

tfidf_ready, tfidf_reason = artifact_ready(POS_TFIDF_NAME)
pos_ready, pos_reason = artifact_ready(POS_COMBINED_NAME)
inference_ready = tfidf_ready and pos_ready

# ── Historical Results (always shown) ────────────────────────────────────────
st.markdown("## 📊 Historical Evaluation Results")
st.caption("These scores are from the actual training run in `Analysis/POS-features_Exp/Exp1.ipynb`.")

pos_results = pd.DataFrame([
    {"Experiment": "TF-IDF Only", "Accuracy": 0.6616, "Macro Precision": 0.7390,
     "Macro Recall": 0.7564, "Macro F1": 0.7455},
    {"Experiment": "TF-IDF + POS", "Accuracy": 0.6572, "Macro Precision": 0.7373,
     "Macro Recall": 0.7621, "Macro F1": 0.7475},
])

# Metrics cards
m1, m2, m3, m4 = st.columns(4)
metrics = [
    ("Accuracy", "TF-IDF Only: 66.16%", "TF-IDF+POS: 65.72%"),
    ("Macro Precision", "TF-IDF Only: 73.90%", "TF-IDF+POS: 73.73%"),
    ("Macro Recall", "TF-IDF Only: 75.64%", "TF-IDF+POS: 76.21%"),
    ("Macro F1", "TF-IDF Only: 74.55%", "TF-IDF+POS: 74.75%"),
]
for col, (name, orig, clean) in zip([m1, m2, m3, m4], metrics):
    with col:
        st.metric(name, "", help=f"{orig} | {clean}")

fig_pos = pos_comparison_bar(pos_results)
st.plotly_chart(fig_pos, use_container_width=True)

# Graph Explanation
st.markdown("""
<div style="background: rgba(255,255,255,0.04); border-left: 3px solid #f97316; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-bottom: 1.2rem; font-size: 0.88rem; color: rgba(255,255,255,0.85);">
  <b>📊 How to Read the POS Comparison Bar Graph:</b><br>
  • <b>Blue Bars (TF-IDF Only):</b> Represents the baseline Logistic Regression model trained solely on word unigram and bigram frequency-inverse document frequency features.<br>
  • <b>Orange Bars (TF-IDF + POS):</b> Represents the augmented pipeline where normalized Part-of-Speech tag frequency distributions are horizontally concatenated with TF-IDF features.<br>
  • <b>Metric-by-Metric Breakdown:</b>
    <ul>
      <li><b>Accuracy (66.16% vs 65.72%):</b> Slight -0.44% decrease when adding POS tags, as POS features slightly increased variance on short utterances.</li>
      <li><b>Macro Precision (73.90% vs 73.73%):</b> Marginal -0.17% shift, reflecting occasional false-positive emotion assignments from noisy POS tags.</li>
      <li><b>Macro Recall (75.64% vs 76.21%):</b> <b>+0.57% improvement</b>. POS features helped the model retrieve emotion-laden utterances that used unconventional or rare slang vocabulary by recognizing adjective/verb syntactic structures.</li>
      <li><b>Macro F1 (74.55% vs 74.75%):</b> Slight overall net gain of <b>+0.20%</b>, balancing precision and recall.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# Detailed table
st.markdown("#### 📋 Experimental Evaluation Metrics Summary")
st.dataframe(
    pos_results.round(4),
    use_container_width=True,
    hide_index=True,
)

st.markdown("""
<div style="background: rgba(255,255,255,0.04); border-left: 3px solid #6366f1; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-top: 0.5rem; margin-bottom: 1.5rem; font-size: 0.88rem; color: rgba(255,255,255,0.85);">
  <b>📌 Research Finding & Hypothesis Verdict:</b><br>
  The hypothesis was that syntactic category distributions (e.g., density of adjectives and interjections) would strongly signal emotion in code-mixed dialogues. 
  However, the results show that adding NLTK English POS features yielded only marginal change (F1: 74.55% → 74.75%). 
  Because <code>nltk.pos_tag</code> was trained on standard English Penn Treebank text, it mislabels non-English Assamese script tokens as foreign nouns or symbols, 
  which dilutes the syntactic discriminative power compared to deep contextual embeddings (BiLSTM).
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ── Pipeline Explanation ──────────────────────────────────────────────────────
st.markdown("## 🔧 Pipeline Architecture")
col_a, col_b = st.columns(2, gap="large")

with col_a:
    st.markdown("""
    <div class="pipeline-card">
      <h3>🔷 Pipeline A — TF-IDF Only</h3>
      <ol>
        <li>Raw <code>sentence</code> text input</li>
        <li><code>TfidfVectorizer(token_pattern=r"(?u)\\b\\w+\\b", ngram_range=(1,2), max_features=10000)</code></li>
        <li>Sparse TF-IDF matrix → Logistic Regression</li>
        <li><code>LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)</code></li>
      </ol>
      <p><b>Feature dimension:</b> up to 10 000 TF-IDF features</p>
    </div>""", unsafe_allow_html=True)

with col_b:
    st.markdown("""
    <div class="pipeline-card">
      <h3>🔶 Pipeline B — TF-IDF + POS</h3>
      <ol>
        <li>Raw <code>sentence</code> text input</li>
        <li>Same TF-IDF as Pipeline A</li>
        <li><b>POS extraction</b>: <code>TweetTokenizer()</code> → <code>nltk.pos_tag()</code> → count each tag, normalize by token count → <code>{"POS_" + tag: normalized_count}</code></li>
        <li><code>DictVectorizer().transform(pos_dicts)</code></li>
        <li><code>scipy.sparse.hstack([tfidf_features, pos_features]).tocsr()</code></li>
        <li>Combined sparse matrix → same Logistic Regression</li>
      </ol>
      <p><b>Feature dimension:</b> TF-IDF (up to 10 000) + POS tags (~36 Penn Treebank tags)</p>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Live Inference Section ────────────────────────────────────────────────────
st.markdown("## 🔮 Live Side-by-Side Prediction")

if not inference_ready:
    missing_msg = []
    if not tfidf_ready:
        missing_msg.append(f"**TF-IDF Only model** — {tfidf_reason}")
    if not pos_ready:
        missing_msg.append(f"**TF-IDF + POS model** — {pos_reason}")

    st.markdown(f"""
    <div class="pending-badge">
      ⏳ <b>POS Experiment — Pending Artifact Recovery</b><br><br>
      The following artifacts are missing:<br>
      {'<br>'.join(f'• {m}' for m in missing_msg)}<br><br>
      <b>Recovery:</b> Add the save snippet from the Artifact Inventory to the end of
      <code>Analysis/POS-features_Exp/Exp1.ipynb</code>, re-run it, and place the files in
      <code>saved_models/pos_experiment/</code>. This section will activate automatically.
    </div>""", unsafe_allow_html=True)

    st.info("Historical results above are from the actual notebook execution and are fully accurate.")
else:
    st.success("✅ POS experiment artifacts detected. Live prediction is enabled.")

    user_text = st.text_area(
        "Enter a sentence to compare both pipelines:",
        height=100,
        placeholder="Enter Assamese or Assamese–English text…",
        key="pos_text",
    )
    run_pos_btn = st.button("🔬 Run POS Comparison", type="primary")

    if run_pos_btn:
        if not user_text.strip():
            st.error("⚠️ Please enter a sentence.")
        else:
            with st.spinner("Running both pipelines…"):
                try:
                    arts_tfidf = load_artifacts(POS_TFIDF_NAME)
                    arts_pos = load_artifacts(POS_COMBINED_NAME)

                    res_a = predict_pos_tfidf_only(user_text, arts_tfidf)
                    res_b = predict_pos_tfidf_plus_pos(user_text, arts_pos)

                    c1, c2 = st.columns(2, gap="large")
                    with c1:
                        st.markdown("### 🔷 TF-IDF Only")
                        emoji_a = EMOTION_EMOJIS.get(res_a["label"], "🎭")
                        st.markdown(f"""
                        <div class="result-side">
                          <div style="font-size:2.5rem">{emoji_a}</div>
                          <div class="label">{res_a['label'].capitalize()}</div>
                        </div>""", unsafe_allow_html=True)
                        if res_a["probabilities"]:
                            fig_a = probability_bar(res_a["probabilities"], res_a["label"])
                            st.plotly_chart(fig_a, use_container_width=True, key="pos_fig_a")

                    with c2:
                        st.markdown("### 🔶 TF-IDF + POS")
                        emoji_b = EMOTION_EMOJIS.get(res_b["label"], "🎭")
                        st.markdown(f"""
                        <div class="result-side">
                          <div style="font-size:2.5rem">{emoji_b}</div>
                          <div class="label">{res_b['label'].capitalize()}</div>
                        </div>""", unsafe_allow_html=True)
                        if res_b["probabilities"]:
                            fig_b = probability_bar(res_b["probabilities"], res_b["label"])
                            st.plotly_chart(fig_b, use_container_width=True, key="pos_fig_b")

                    if res_a["label"] == res_b["label"]:
                        st.success(f"✅ Both pipelines agree: **{res_a['label'].capitalize()}**")
                    else:
                        st.warning(
                            f"⚠️ Pipelines disagree — TF-IDF Only: **{res_a['label']}**, "
                            f"TF-IDF + POS: **{res_b['label']}**"
                        )

                    # POS tags breakdown
                    with st.expander("🔍 POS Tags Extracted for this Sentence"):
                        from utils.inference import _extract_pos_features
                        pos_feats = _extract_pos_features(user_text)
                        if pos_feats:
                            df_pos = pd.DataFrame(
                                list(pos_feats.items()),
                                columns=["POS Tag", "Normalized Count"],
                            ).sort_values("Normalized Count", ascending=False)
                            st.dataframe(df_pos, use_container_width=True, hide_index=True)
                            st.caption(
                                "Tags are from NLTK's English averaged perceptron tagger "
                                "(Penn Treebank tagset). Assamese tokens may receive imperfect tags."
                            )
                        else:
                            st.info("No POS features extracted.")

                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    st.exception(e)
