"""Multi-model consensus comparison view."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.charts import EMOTION_COLORS, apply_chart_style
from utils.data import saved_models_for, score_data_from_result
from utils.inference import run_inference
from utils.model_loader import load_artifacts


def render_compare() -> None:
    st.markdown(
        """
        <div class="page-header">
            <div class="page-kicker">Multi-Model Agreement</div>
            <h1>Compare All Model Predictions</h1>
            <p>
                Run the same sentence across every available classical and deep-learning model
                to inspect consensus and disagreements.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([2.5, 1], gap="large")
    with col_left:
        text = st.text_area(
            "Input sentence",
            "ৰাতি অকলে থাকিবলৈ মোৰ ভয় লাগে, so scared",
            height=100,
        )
    with col_right:
        variant = st.radio("Model training set", ["Cleaned", "Original"], horizontal=True, key="compare_variant")
        run_all = st.button("Compare All Models", type="primary", use_container_width=True)

    dataset_key = "original" if variant == "Original" else "cleaned"
    ready_models, missing_models = saved_models_for(dataset_key, {"sklearn", "sklearn_svm", "keras"})
    if missing_models:
        st.caption("Unavailable models: " + "; ".join(f"{m} ({r})" for m, r in missing_models))

    if not run_all:
        return

    if not text.strip():
        st.warning("Please enter a sentence to compare.")
        return
    if not ready_models:
        st.error(f"No saved {variant.lower()} models are ready.")
        return

    rows, failed = [], []
    with st.spinner("Running all saved models..."):
        for model_name, _ in ready_models:
            try:
                artifacts = load_artifacts(model_name)
                if artifacts is None:
                    failed.append(model_name)
                    continue
                result = run_inference(model_name, text, artifacts)
                label = str(result["label"])
                _, _, kind = score_data_from_result(result)
                score_map = result.get("probabilities") or result.get("decision_scores") or {}
                top_score = float(score_map.get(label, 0.0))
                rows.append({
                    "Model": model_name,
                    "Predicted emotion": label,
                    "Top score": f"{top_score:.1%}" if kind == "probability" else f"{top_score:+.3f}",
                    "Score scale": "Probability" if kind == "probability" else "SVM margin",
                })
            except Exception as exc:
                failed.append(f"{model_name}: {exc}")

    if failed:
        st.warning("Some models could not run: " + "; ".join(failed))

    if rows:
        results_df = pd.DataFrame(rows)
        votes = results_df["Predicted emotion"].value_counts().rename_axis("Emotion").reset_index(name="Votes")
        top_emotion = votes.iloc[0]["Emotion"]
        agreement = float(votes.iloc[0]["Votes"] / len(results_df) * 100)

        left, right = st.columns([1.45, 1], gap="large")
        with left:
            st.metric("Majority vote", f"{top_emotion.capitalize()} ({agreement:.0f}% of models)")
            st.dataframe(results_df, use_container_width=True, hide_index=True)
            st.caption("Probabilities and LinearSVC decision margins use different scales and should not be compared numerically.")

        with right:
            fig_votes = px.bar(
                votes.sort_values("Votes", ascending=True),
                x="Votes",
                y="Emotion",
                orientation="h",
                color="Emotion",
                color_discrete_map={e: EMOTION_COLORS.get(e.lower(), "#2563eb") for e in votes["Emotion"]},
                title="Vote count by emotion",
                text="Votes",
            )
            fig_votes.update_traces(textposition="outside")
            fig_votes.update_layout(showlegend=False)
            fig_votes.update_yaxes(showgrid=False)
            st.plotly_chart(apply_chart_style(fig_votes, height=320), use_container_width=True)

