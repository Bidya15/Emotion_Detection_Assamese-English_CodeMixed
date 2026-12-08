"""POS feature ablation and live text-feature inspection view."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.charts import apply_chart_style
from utils.data import SURFACE_FEATURE_NAMES, extract_surface_clues, saved_models_for, score_data_from_result
from utils.inference import run_inference
from utils.model_loader import load_artifacts

# Saved results from Analysis/POS-features_Exp/Exp1.ipynb (4,514 train / 1,129 test)
EXP1_BENCHMARK = pd.DataFrame([
    {"Experiment": "TF-IDF Only", "Accuracy": 0.6616, "Macro Precision": 0.7390, "Macro Recall": 0.7564, "Macro F1": 0.7455},
    {"Experiment": "TF-IDF + POS", "Accuracy": 0.6572, "Macro Precision": 0.7373, "Macro Recall": 0.7621, "Macro F1": 0.7475},
])


def render_pos_features() -> None:
    st.markdown(
        """
        <div class="page-header">
            <div class="page-kicker">Feature Ablation</div>
            <h1>POS Tags &amp; Linguistic Feature Inspection</h1>
            <p>
                Compare Logistic Regression trained with TF-IDF features alone versus TF-IDF combined
                with normalized NLTK part-of-speech tag ratios (<code>Exp1.ipynb</code>).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Saved ablation benchmark (Exp1.ipynb)")
    b_left, b_right = st.columns([1.1, 1.3], gap="large")
    with b_left:
        st.dataframe(EXP1_BENCHMARK.round(4), use_container_width=True, hide_index=True)
        st.caption(
            "Evaluated on an 80/20 stratified split of assamese_corrected_dataset.csv (4,514 train, 1,129 test). "
            "Adding English Penn Treebank POS tags nudges Macro F1 from 0.7455 to 0.7475 (+0.0020) while slightly "
            "lowering accuracy (-0.44 pp), largely because NLTK's English tagger assigns approximate tags to Assamese tokens."
        )
    with b_right:
        melted = EXP1_BENCHMARK.melt(id_vars="Experiment", var_name="Metric", value_name="Score")
        fig_bench = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Experiment",
            barmode="group",
            color_discrete_map={"TF-IDF Only": "#2563eb", "TF-IDF + POS": "#0f766e"},
            title="TF-IDF Only vs. TF-IDF + POS (test split)",
        )
        fig_bench.update_yaxes(range=[0, 1.0])
        st.plotly_chart(apply_chart_style(fig_bench, height=320), use_container_width=True)

    st.divider()
    st.subheader("Inspect a sentence live")
    text = st.text_area(
        "Input sentence",
        "আজি মনটো বহুত বেয়া লাগিছে, feeling very sad",
        height=90,
    )
    pos_models, missing_pos = saved_models_for("original", {"sklearn_pos"})
    if missing_pos:
        st.caption("Unavailable POS models: " + "; ".join(f"{n} ({r})" for n, r in missing_pos))

    if not st.button("Analyze Features & Predict", type="primary"):
        return

    if not text.strip():
        st.warning("Please enter a sentence.")
        return

    feat_vec = extract_surface_clues(text)
    feat_df = pd.DataFrame([feat_vec], columns=[f.replace("_", " ").title() for f in SURFACE_FEATURE_NAMES])
    st.markdown("**Surface & script-mix indicators**")
    st.dataframe(feat_df.round(3), use_container_width=True, hide_index=True)
    st.caption("Lightweight script and lexical indicators for inspection. The saved POS model uses TweetTokenizer + nltk.pos_tag + DictVectorizer.")

    if not pos_models:
        st.error("No saved POS experiment models were found.")
        return

    pred_rows, prob_rows = [], []
    with st.spinner("Running TF-IDF Only and TF-IDF + POS models..."):
        for model_name, _ in pos_models:
            try:
                artifacts = load_artifacts(model_name)
                if artifacts is None:
                    continue
                res = run_inference(model_name, text, artifacts)
                label = str(res["label"])
                _, _, kind = score_data_from_result(res)
                score_map = res.get("probabilities") or {}
                top_score = float(score_map.get(label, 0.0))
                short_name = "TF-IDF Only" if "Only" in model_name else "TF-IDF + POS"
                pred_rows.append({
                    "Model": short_name,
                    "Predicted emotion": label,
                    "Top probability": f"{top_score:.1%}" if kind == "probability" else f"{top_score:.3f}",
                })
                if res.get("probabilities"):
                    for emo, prob in res["probabilities"].items():
                        prob_rows.append({"Emotion": emo, "Model": short_name, "Probability": prob})
            except Exception as exc:
                st.warning(f"{model_name} failed: {exc}")

    if pred_rows:
        st.markdown("**Live model predictions**")
        st.dataframe(pd.DataFrame(pred_rows), use_container_width=True, hide_index=True)
        if prob_rows:
            prob_df = pd.DataFrame(prob_rows)
            fig_prob = px.bar(
                prob_df,
                x="Emotion",
                y="Probability",
                color="Model",
                barmode="group",
                color_discrete_map={"TF-IDF Only": "#2563eb", "TF-IDF + POS": "#0f766e"},
                title="Class probability comparison",
            )
            fig_prob.update_yaxes(tickformat=".0%")
            st.plotly_chart(apply_chart_style(fig_prob, height=340), use_container_width=True)

