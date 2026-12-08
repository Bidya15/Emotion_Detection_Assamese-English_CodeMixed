"""Overview and dataset comparison view."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.charts import DATASET_COLORS, apply_chart_style
from utils.data import build_dataset_comparison, saved_models_for


def render_home(
    df: pd.DataFrame,
    raw_df: pd.DataFrame,
    dataset_name: str,
    text_col: str,
    emotion_col: str,
    data_dir: Optional[Path],
) -> None:
    st.markdown(
        """
        <div class="page-header">
            <div class="page-kicker">Assamese-English Code-Mixed NLP</div>
            <h1>Emotion Detection Project Overview</h1>
            <p>
                Explore the original and cleaned datasets, inspect class balance and text lengths,
                run inference with saved models, and review model benchmarks and error patterns.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    counts = df["emotion"].astype(str).value_counts()
    class_profile = counts.rename("Samples").to_frame()
    class_profile["Share (%)"] = (class_profile["Samples"] / len(df) * 100).round(1)
    class_profile.index.name = "Emotion"
    class_profile = class_profile.reset_index()

    text_lengths = df["text"].astype(str).str.split().str.len()
    duplicate_texts = int(df["text"].astype(str).str.strip().str.lower().duplicated().sum())
    missing_selected = int(raw_df[[text_col, emotion_col]].isna().sum().sum())

    orig_ready, _ = saved_models_for("original", {"sklearn", "sklearn_svm", "keras"})
    clean_ready, _ = saved_models_for("cleaned", {"sklearn", "sklearn_svm", "keras"})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows in selected data", f"{len(df):,}", help="Rows after dropping missing text or emotion labels.")
    c2.metric("Emotion classes", f"{len(counts)}", help="Distinct emotion labels present in the selected file.")
    c3.metric("Repeated text rows", f"{duplicate_texts:,}", help="Rows whose lowercased, trimmed text appeared earlier in the file.")
    c4.metric(
        "Saved models ready",
        f"{len(orig_ready) + len(clean_ready)}",
        help=f"{len(orig_ready)} original-text models and {len(clean_ready)} cleaned-text models ready for inference.",
    )

    st.caption(
        f"Active source: **{dataset_name}** (`{text_col}` -> `{emotion_col}`). "
        f"Dropped {missing_selected:,} missing cells. Mean length: {text_lengths.mean():.1f} tokens "
        f"(median {text_lengths.median():.0f})."
    )

    st.subheader("Class distribution in selected dataset")
    col_left, col_right = st.columns([1.25, 1])
    with col_left:
        fig_profile = px.bar(
            class_profile.sort_values("Samples", ascending=True),
            x="Samples",
            y="Emotion",
            orientation="h",
            text="Samples",
            color_discrete_sequence=["#2563eb"],
            labels={"Samples": "Sentence count", "Emotion": "Emotion"},
            title=f"Samples per emotion ({dataset_name})",
        )
        fig_profile.update_traces(textposition="outside")
        fig_profile.update_yaxes(showgrid=False)
        st.plotly_chart(apply_chart_style(fig_profile, height=380), use_container_width=True)

    with col_right:
        st.markdown("**Counts and percentage share**")
        st.dataframe(class_profile, use_container_width=True, hide_index=True)

        length_summary = pd.DataFrame({
            "Token length statistic": ["Mean", "Median", "Minimum", "Maximum"],
            "Whitespace tokens": [
                round(float(text_lengths.mean()), 1),
                int(text_lengths.median()),
                int(text_lengths.min()),
                int(text_lengths.max()),
            ],
        })
        st.markdown("**Sentence length summary**")
        st.dataframe(length_summary, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Original vs. cleaned dataset comparison")
    comp = build_dataset_comparison(data_dir)
    if comp is not None:
        comp_table, orig_total, clean_total, orig_col, clean_col = comp
        m1, m2, m3 = st.columns(3)
        m1.metric("Original dataset rows", f"{orig_total:,}", help=f"Assamese_Emotion_Detection.csv ({orig_col})")
        m2.metric("Cleaned dataset rows", f"{clean_total:,}", help=f"assamese_cleaned_only.csv ({clean_col})")
        m3.metric("Row reduction", f"{clean_total - orig_total:,}", help="Difference between cleaned and original row counts.")

        melted = comp_table.melt(
            id_vars="Emotion",
            value_vars=["Original share (%)", "Cleaned share (%)"],
            var_name="Dataset",
            value_name="Share (%)",
        )
        melted["Dataset"] = melted["Dataset"].replace({
            "Original share (%)": "Original",
            "Cleaned share (%)": "Cleaned",
        })
        fig_comp = px.bar(
            melted,
            x="Emotion",
            y="Share (%)",
            color="Dataset",
            barmode="group",
            color_discrete_map=DATASET_COLORS,
            title="Class share (%) before vs. after cleaning",
        )
        st.plotly_chart(apply_chart_style(fig_comp, height=370), use_container_width=True)
        st.dataframe(comp_table, use_container_width=True, hide_index=True)
        st.caption(
            "The original 10,000-row corpus is evenly balanced (~1,111 rows per class) but contains 4,367 exact duplicate "
            "(sentence, emotion) pairs. After cleaning and deduplication down to 5,643 rows, minority classes such as "
            "surprise (170), disgust (244), and fear (273) have substantially fewer samples."
        )
    else:
        st.info("Place both `Assamese_Emotion_Detection.csv` and `assamese_cleaned_only.csv` in `Data/` to compare them.")

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="section-card">
                <h4>How the pipeline works</h4>
                <ul>
                    <li><strong>Two corpus variants:</strong> Models are trained separately on the raw original sentences and the cleaned/corrected Assamese-English sentences.</li>
                    <li><strong>Saved inference artifacts:</strong> The prediction pages load pre-trained scikit-learn, LinearSVC, and TensorFlow/Keras models cached from <code>saved_models/</code> without retraining on submit.</li>
                    <li><strong>Feature representations:</strong> Classical baselines use word/bigram TF-IDF (plus NLTK POS tags in the ablation study); neural models use padded token sequences with 128-d embeddings.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="section-card">
                <h4>Model families evaluated</h4>
                <ul>
                    <li><strong>Multinomial Naive Bayes</strong> — Fast probabilistic baseline over TF-IDF counts.</li>
                    <li><strong>Logistic Regression</strong> — Regularized linear classifier with class-balanced weighting.</li>
                    <li><strong>Random Forest</strong> — 100-tree ensemble baseline over TF-IDF features.</li>
                    <li><strong>Linear SVM (LinearSVC)</strong> — Margin-based classifier outputting decision scores.</li>
                    <li><strong>SimpleRNN, LSTM, and BiLSTM</strong> — Sequence models over padded word indices.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

