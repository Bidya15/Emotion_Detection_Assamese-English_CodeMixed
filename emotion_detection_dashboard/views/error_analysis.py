"""Error analysis and misclassification explorer view."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix

from utils.charts import DATASET_COLORS, EMOTION_COLORS, apply_chart_style, confusion_heatmap
from utils.data import PROJECT_ROOT


def _summarize_paired(frame: pd.DataFrame, orig_col: str, clean_col: str, name: str) -> dict:
    orig_ok = frame[orig_col].astype(str).str.lower().eq("true")
    clean_ok = frame[clean_col].astype(str).str.lower().eq("true")
    return {
        "Cohort file": name,
        "Paired rows": len(frame),
        "Both correct": int((orig_ok & clean_ok).sum()),
        "Both incorrect": int((~orig_ok & ~clean_ok).sum()),
        "Cleaning/correction helped": int((~orig_ok & clean_ok).sum()),
        "Cleaning/correction hurt": int((orig_ok & ~clean_ok).sum()),
        "Original (%)": round(float(orig_ok.mean() * 100), 1),
        "Cleaned/corrected (%)": round(float(clean_ok.mean() * 100), 1),
    }


def render_error_analysis(df: pd.DataFrame) -> None:
    st.markdown(
        """
        <div class="page-header">
            <div class="page-kicker">Qualitative Diagnostics</div>
            <h1>Error Analysis &amp; Confusion Patterns</h1>
            <p>
                Inspect where BiLSTM predictions fail, filter misclassified sentences by emotion or text,
                and review paired outcomes before and after text cleaning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    counts = df["emotion"].astype(str).value_counts()
    col_dist, col_cm = st.columns([1, 1.35], gap="large")

    with col_dist:
        dist_df = counts.reset_index()
        dist_df.columns = ["Emotion", "Count"]
        fig_dist = px.bar(
            dist_df,
            x="Emotion",
            y="Count",
            color="Emotion",
            color_discrete_map={lbl: EMOTION_COLORS.get(lbl.lower(), "#2563eb") for lbl in dist_df["Emotion"]},
            title="Selected dataset class balance",
        )
        fig_dist.update_layout(showlegend=False)
        st.plotly_chart(apply_chart_style(fig_dist, height=360), use_container_width=True)

    with col_cm:
        saved_variant = st.radio("Saved BiLSTM test predictions", ["Cleaned", "Original"], horizontal=True, key="err_variant")
        pred_path = (
            PROJECT_ROOT
            / ("Emotion_Detection_Ass-Eng_Original_dataset" if saved_variant == "Original" else "Emotion_Detection_Ass-Eng_Cleaned_dataset")
            / ("original_test_predictions.csv" if saved_variant == "Original" else "cleaned_test_predictions.csv")
        )
        saved_preds = pd.DataFrame()
        if pred_path.exists():
            saved_preds = pd.read_csv(pred_path)
            cm_labels = sorted(set(saved_preds["actual_emotion"].astype(str)) | set(saved_preds["predicted_emotion"].astype(str)))
            cm = confusion_matrix(saved_preds["actual_emotion"].astype(str), saved_preds["predicted_emotion"].astype(str), labels=cm_labels)
            st.plotly_chart(confusion_heatmap(cm, cm_labels, f"{saved_variant} BiLSTM confusion matrix"), use_container_width=True)
        else:
            st.warning(f"Could not find {pred_path.name}.")

    if not saved_preds.empty:
        st.subheader(f"Misclassified sentences ({saved_variant} BiLSTM)")
        errors = saved_preds[saved_preds["actual_emotion"].astype(str) != saved_preds["predicted_emotion"].astype(str)].copy()
        st.caption(f"{len(errors):,} incorrect predictions out of {len(saved_preds):,} test rows ({len(errors)/len(saved_preds):.1%} error rate).")

        pair_counts = (
            errors.groupby(["actual_emotion", "predicted_emotion"])
            .size()
            .reset_index(name="Count")
            .sort_values("Count", ascending=False)
        )
        pair_counts["Confusion pair"] = pair_counts["actual_emotion"] + " -> " + pair_counts["predicted_emotion"]

        p_left, p_right = st.columns([1.15, 1], gap="large")
        with p_left:
            top_pairs = pair_counts.head(10).sort_values("Count", ascending=True)
            fig_pairs = px.bar(
                top_pairs,
                x="Count",
                y="Confusion pair",
                orientation="h",
                text="Count",
                color_discrete_sequence=["#dc2626"],
                title="Top 10 confusion pairs",
            )
            fig_pairs.update_traces(textposition="outside")
            fig_pairs.update_yaxes(showgrid=False)
            st.plotly_chart(apply_chart_style(fig_pairs, height=340), use_container_width=True)
        with p_right:
            st.markdown("**All confusion pair counts**")
            st.dataframe(pair_counts[["actual_emotion", "predicted_emotion", "Count"]], use_container_width=True, hide_index=True)

        f1, f2, f3 = st.columns(3)
        actual_filter = f1.selectbox("Filter by actual emotion", ["All"] + sorted(errors["actual_emotion"].astype(str).unique()))
        pred_filter = f2.selectbox("Filter by predicted emotion", ["All"] + sorted(errors["predicted_emotion"].astype(str).unique()))
        query = f3.text_input("Search sentence text", "")

        filtered = errors
        if actual_filter != "All":
            filtered = filtered[filtered["actual_emotion"].astype(str) == actual_filter]
        if pred_filter != "All":
            filtered = filtered[filtered["predicted_emotion"].astype(str) == pred_filter]
        if query.strip():
            filtered = filtered[filtered["sentence"].astype(str).str.contains(query.strip(), case=False, na=False)]

        st.dataframe(filtered[["sentence", "actual_emotion", "predicted_emotion"]].head(150), use_container_width=True, hide_index=True)
        st.caption(f"Showing up to 150 of {len(filtered):,} matching misclassified sentences.")

    st.divider()
    st.subheader("Paired original vs. cleaned/corrected outcomes")
    error_dir = PROJECT_ROOT / "Analysis" / "Error_Analysis"
    overlap_path = error_dir / "error_overlap_all.csv"
    controlled_err_path = PROJECT_ROOT / "Models" / "bilstm_prediction_error_analysis.csv"

    outcome_rows = []
    if controlled_err_path.exists():
        ctrl_err = pd.read_csv(controlled_err_path)
        outcome_rows.append(_summarize_paired(ctrl_err, "original_correct", "corrected_correct", "Models/bilstm_prediction_error_analysis.csv (same split)"))
    if overlap_path.exists():
        overlap_df = pd.read_csv(overlap_path)
        outcome_rows.append(_summarize_paired(overlap_df, "original_correct", "cleaned_correct", "Analysis/Error_Analysis/error_overlap_all.csv"))

    if outcome_rows:
        outcomes_df = pd.DataFrame(outcome_rows)
        st.dataframe(outcomes_df, use_container_width=True, hide_index=True)
        st.caption(
            "In the controlled same-split comparison (1,129 rows from Models/BiLSTM.ipynb), text correction lifted "
            "accuracy from 72.5% to 76.4%. In the post-hoc 292-row deduplicated overlap across separate notebook runs "
            "(error_overlap_all.csv), cleaning fixed 39 mistakes and introduced 42."
        )

        if controlled_err_path.exists():
            with st.expander("Browse paired same-split examples (Models/bilstm_prediction_error_analysis.csv)"):
                outcome_filter = st.selectbox(
                    "Outcome category",
                    ["Correction helped", "Correction hurt", "Both incorrect", "Both correct"],
                )
                sub = ctrl_err[ctrl_err["outcome"] == outcome_filter][
                    ["original_text", "corrected_text", "actual_emotion", "predicted_original", "predicted_corrected"]
                ]
                st.caption(f"{len(sub):,} rows in `{outcome_filter}`.")
                st.dataframe(sub.head(100), use_container_width=True, hide_index=True)
    else:
        st.info("Paired error-analysis CSVs were not found.")

