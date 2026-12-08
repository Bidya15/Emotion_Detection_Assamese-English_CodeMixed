"""
pages/2_Model_Comparison.py
Run the same sentence through all available models and compare results.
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
    list_ready_models,
    EMOTION_EMOJIS,
)
from utils.inference import run_inference

st.set_page_config(
    page_title="Multi-Model Comparison",
    page_icon="⚖️",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
.page-header {
    background: linear-gradient(90deg, #11998e, #38ef7d);
    border-radius: 14px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
}
.page-header h1 { color: #fff; margin: 0; font-size: 1.9rem; font-weight: 800; }
.page-header p { color: rgba(255,255,255,0.85); margin: 0.3rem 0 0; }
.result-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
    transition: transform 0.15s ease;
}
.result-card:hover { transform: translateY(-2px); }
.result-card.top {
    background: rgba(99,102,241,0.18);
    border-color: rgba(99,102,241,0.5);
}
.model-name { font-size: 0.88rem; color: #94a3b8; margin-bottom: 0.3rem; }
.emotion-label { font-size: 1.25rem; font-weight: 700; color: #e2e8f0; }
.score-text { font-size: 0.8rem; color: #a78bfa; }
.not-ready { color: #f87171; font-size: 0.82rem; opacity: 0.7; }
section[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="page-header">
  <h1>⚖️ Multi-Model Comparison</h1>
  <p>Run the same sentence through all available models and compare predicted emotions and confidence scores.</p>
</div>
""", unsafe_allow_html=True)

registry = load_registry()
all_model_names = list(registry["models"].keys())
ready_models = list_ready_models()

# ── Input ────────────────────────────────────────────────────────────────────
user_text = st.text_area(
    "Enter a sentence to compare across all models:",
    height=100,
    placeholder="মই আজি বহুত খুশি হৈছো — or any Assamese–English sentence",
    key="comp_text",
)

model_filter = st.multiselect(
    "Select which models to include (default: all ready models):",
    options=ready_models if ready_models else all_model_names,
    default=ready_models if ready_models else [],
    key="model_filter",
)

run_btn = st.button("🚀 Compare Models", type="primary")

st.markdown("---")

if run_btn:
    if not user_text.strip():
        st.error("⚠️ Please enter a sentence.")
    elif not model_filter:
        st.error("⚠️ Select at least one model.")
    else:
        results = []

        progress = st.progress(0, text="Running models…")
        for i, model_name in enumerate(model_filter):
            ok, reason = artifact_ready(model_name)
            if not ok:
                results.append({
                    "Model": model_name,
                    "Predicted Emotion": None,
                    "Top Probability": None,
                    "Score Type": None,
                    "Pipeline": registry["models"][model_name]["dataset"],
                    "Ready": False,
                    "Reason": reason,
                })
                progress.progress((i + 1) / len(model_filter))
                continue

            try:
                artifacts = load_artifacts(model_name)
                result = run_inference(model_name, user_text, artifacts)
                emotion = result["label"]

                top_prob = None
                score_type = None

                if result["probabilities"]:
                    top_prob = result["probabilities"].get(emotion, None)
                    score_type = "Probability"
                elif result["decision_scores"]:
                    top_prob = result["decision_scores"].get(emotion, None)
                    score_type = "Decision Score"

                results.append({
                    "Model": model_name,
                    "Predicted Emotion": emotion,
                    "Top Probability": top_prob,
                    "Score Type": score_type,
                    "Pipeline": registry["models"][model_name]["dataset"],
                    "Ready": True,
                    "Reason": "",
                })
            except Exception as e:
                results.append({
                    "Model": model_name,
                    "Predicted Emotion": None,
                    "Top Probability": None,
                    "Score Type": None,
                    "Pipeline": registry["models"][model_name]["dataset"],
                    "Ready": False,
                    "Reason": str(e),
                })
            progress.progress((i + 1) / len(model_filter))

        progress.empty()

        ready_results = [r for r in results if r["Ready"]]
        failed_results = [r for r in results if not r["Ready"]]

        if ready_results:
            st.markdown(f"### Results for: *{user_text[:80]}…*" if len(user_text) > 80
                        else f"### Results for: *{user_text}*")

            # Emotion agreement summary
            emotions_predicted = [r["Predicted Emotion"] for r in ready_results]
            from collections import Counter
            vote = Counter(emotions_predicted).most_common(1)[0]
            st.success(f"**Model Consensus:** {EMOTION_EMOJIS.get(vote[0], '🎭')} **{vote[0].capitalize()}** "
                       f"— agreed by {vote[1]}/{len(ready_results)} models")

            st.markdown("<br>", unsafe_allow_html=True)

            # Display cards in grid
            cols = st.columns(3)
            for j, r in enumerate(sorted(ready_results,
                                          key=lambda x: x["Top Probability"] or 0,
                                          reverse=True)):
                with cols[j % 3]:
                    prob_str = ""
                    if r["Top Probability"] is not None:
                        if r["Score Type"] == "Probability":
                            prob_str = f"Confidence: <b>{r['Top Probability']:.1%}</b>"
                        else:
                            prob_str = f"Decision Score: <b>{r['Top Probability']:.3f}</b> *(not a probability)*"

                    emoji = EMOTION_EMOJIS.get(r["Predicted Emotion"], "🎭")
                    card_cls = "result-card top" if j == 0 else "result-card"
                    st.markdown(f"""
                    <div class="{card_cls}">
                      <div class="model-name">{r['Model']}</div>
                      <div class="emotion-label">{emoji} {r['Predicted Emotion'].capitalize()}</div>
                      <div class="score-text">{prob_str}</div>
                      <div class="score-text" style="color:#64748b">Pipeline: {r['Pipeline']}</div>
                    </div>""", unsafe_allow_html=True)

            # Summary table
            st.markdown("#### 📋 Model Predictions Summary Table")
            df_display = pd.DataFrame([
                {
                    "Model": r["Model"],
                    "Predicted": f"{EMOTION_EMOJIS.get(r['Predicted Emotion'], '')} {r['Predicted Emotion'].capitalize()}",
                    "Score": f"{r['Top Probability']:.4f}" if r["Top Probability"] is not None else "—",
                    "Score Type": r["Score Type"] or "—",
                    "Pipeline": r["Pipeline"].capitalize(),
                }
                for r in ready_results
            ])
            st.dataframe(df_display, use_container_width=True, hide_index=True)
            
            # Detailed Table Explanation
            st.markdown("""
            <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #10b981; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-bottom: 1.5rem; font-size: 0.88rem; color: rgba(255,255,255,0.8);">
              <b>📌 How to Interpret the Summary Table:</b><br>
              • <b>Model:</b> Specifies the classifier architecture and dataset variant.<br>
              • <b>Predicted:</b> The winning emotion class that received the maximum likelihood score $\\arg\\max_k P(Y=k|X)$.<br>
              • <b>Score:</b> Normalized confidence probability $[0.0, 1.0]$ for models supporting <code>predict_proba</code> (MNB, LR, RF, RNN, LSTM, BiLSTM), or hyperplane distance for SVM.<br>
              • <b>Pipeline:</b> Indicates whether features were extracted from raw social text (Original) or normalized tokens (Cleaned).
            </div>
            """, unsafe_allow_html=True)

            # Probability comparison chart
            prob_results = [r for r in ready_results if r["Score Type"] == "Probability"]
            if len(prob_results) >= 2:
                st.markdown("#### 📊 Cross-Model Class Probability Distribution")
                fig = go.Figure()
                for r in prob_results:
                    artifacts = load_artifacts(r["Model"])
                    result_detail = run_inference(r["Model"], user_text, artifacts)
                    probs = result_detail["probabilities"]
                    labels_list = list(probs.keys())
                    values_list = list(probs.values())
                    fig.add_trace(go.Bar(
                        name=r["Model"],
                        x=labels_list,
                        y=values_list,
                    ))
                fig.update_layout(
                    barmode="group",
                    template="plotly_dark",
                    title="Class Probability Comparison Across Models",
                    yaxis_title="Predicted Probability",
                    height=440,
                    xaxis=dict(tickangle=-25),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig, use_container_width=True)

                # Detailed Graph Description
                st.markdown("""
                <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #6366f1; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-top: 0.8rem; font-size: 0.88rem; color: rgba(255,255,255,0.8);">
                  <b>📈 Graph Analysis & Architectural Comparison:</b><br>
                  • <b>Grouped Bars per Emotion:</b> Each cluster of colored bars represents how strongly different models attribute the input sentence to that specific emotion class.<br>
                  • <b>Sequence Models (BiLSTM / LSTM / RNN) vs. N-gram Models (LR / MNB / RF):</b> Deep sequence models capture contextual word order and syntax, often resulting in peakier, more confident probability spikes. In contrast, TF-IDF models assess bag-of-words n-gram overlap, which can distribute probability mass more diffusely across related sentiment classes (such as joy and trust).<br>
                  • <b>Divergence Cues:</b> If models diverge between two emotions (e.g. sadness vs anger), inspect secondary sentiment cues in the sentence, such as negative valence words paired with punctuation or code-switched exclamation marks.
                </div>
                """, unsafe_allow_html=True)


        if failed_results:
            with st.expander(f"⚠️ {len(failed_results)} model(s) could not run"):
                for r in failed_results:
                    st.markdown(f"**{r['Model']}**: {r['Reason']}")

        if not ready_results and not model_filter:
            st.info("No models are currently ready for inference. Please add trained model files to `saved_models/`.")

elif not ready_models:
    st.markdown("""
    ### ⚠️ No Models Ready for Inference

    The Model Comparison page requires at least one trained model saved in `saved_models/`.

    **To enable this page**, re-run your training notebooks with the save commands from the
    Artifact Inventory document. Once artifacts are saved, this page will detect them automatically.

    The **Performance Dashboard** and **Research Insights** pages work now using saved CSV files.
    """)
