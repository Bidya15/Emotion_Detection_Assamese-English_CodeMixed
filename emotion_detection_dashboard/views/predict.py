"""Single-model live emotion prediction view."""

from __future__ import annotations

import streamlit as st

from utils.charts import EMOTION_COLORS, score_breakdown_bar
from utils.data import saved_models_for, score_data_from_result
from utils.inference import run_inference
from utils.model_loader import load_artifacts

SAMPLE_SENTENCES = [
    "এই খবৰটো শুনি মই বহুত খুশী, best day ever",
    "মই সৰুকৈ কলেও hear কৰিম নহয়",
    "আজি মনটো বহুত বেয়া লাগিছে, feeling very sad",
    "ৰাতি অকলে থাকিবলৈ মোৰ ভয় লাগে, so scared",
    "odishaত titliত নিহতৰ পৰিয়ালক সাহায্য দিয়া হ'ব",
    "moi aji bohut khushi, best day ever!",
]


def render_predict() -> None:
    st.markdown(
        """
        <div class="page-header">
            <div class="page-kicker">Single-Model Inference</div>
            <h1>Predict Emotion for a Sentence</h1>
            <p>
                Enter an Assamese-English code-mixed sentence (in Assamese script or Romanized text)
                and inspect the predicted emotion alongside scores for all nine classes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_input, col_cfg = st.columns([2, 1], gap="large")
    with col_input:
        chosen_sample = st.selectbox(
            "Sample sentences",
            ["-- Enter your own sentence below --"] + SAMPLE_SENTENCES,
        )
        default_text = SAMPLE_SENTENCES[0] if chosen_sample.startswith("--") else chosen_sample
        text = st.text_area("Input sentence", default_text, height=125)

    with col_cfg:
        variant = st.radio(
            "Model training set",
            ["Cleaned", "Original"],
            horizontal=True,
            help="Choose models trained on the cleaned/corrected corpus or the original corpus.",
        )
        dataset_key = "original" if variant == "Original" else "cleaned"
        ready_models, missing_models = saved_models_for(dataset_key, {"sklearn", "sklearn_svm", "keras"})

        predict_clicked = False
        selected_model = None
        if ready_models:
            model_names = [m_name for m_name, _ in ready_models]
            selected_model = st.selectbox("Model", model_names)
            predict_clicked = st.button("Run Prediction", type="primary", use_container_width=True)
        else:
            st.error(f"No saved {variant.lower()} models are available. Check saved_models/ and model_registry.json.")

    if missing_models:
        st.caption("Unavailable models: " + "; ".join(f"{m} ({r})" for m, r in missing_models))

    if predict_clicked and selected_model:
        if not text.strip():
            st.warning("Please enter a sentence before running inference.")
            return

        try:
            with st.spinner(f"Loading and running {selected_model}..."):
                artifacts = load_artifacts(selected_model)
                if artifacts is None:
                    st.error(f"Could not load saved artifacts for {selected_model}.")
                    return
                result = run_inference(selected_model, text, artifacts)

            labels, scores, kind = score_data_from_result(result)
            predicted = str(result["label"])
            accent = EMOTION_COLORS.get(predicted.lower(), "#2563eb")
            score_map = result.get("probabilities") or result.get("decision_scores") or {}
            top_score = float(score_map.get(predicted, 0.0))
            score_text = (
                f"{top_score:.1%} estimated probability"
                if kind == "probability"
                else f"Decision margin: {top_score:+.3f} (not a probability)"
            )

            res_left, res_right = st.columns([1, 1.5], gap="large")
            with res_left:
                st.markdown(
                    f"""
                    <div class="result-panel" style="border-left: 5px solid {accent};">
                        <div class="result-kicker">Predicted emotion</div>
                        <div class="result-label">{predicted.capitalize()}</div>
                        <div class="result-score">{score_text}</div>
                        <div class="result-meta">Model: {selected_model}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Note: Because ~95% of the training corpus uses Assamese Unicode script mixed with English, "
                    "Assamese-script inputs typically match the training vocabulary better than Romanized spelling."
                )

            with res_right:
                st.plotly_chart(score_breakdown_bar(labels, scores, kind), use_container_width=True)

        except Exception as exc:
            st.error(f"Inference failed for {selected_model}: {exc}")

