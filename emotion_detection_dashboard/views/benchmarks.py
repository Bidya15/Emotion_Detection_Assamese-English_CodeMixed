"""Saved model evaluation benchmarks view."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from utils.charts import DATASET_COLORS, apply_chart_style, confusion_heatmap
from utils.data import PROJECT_ROOT


def render_benchmarks() -> None:
    st.markdown(
        """
        <div class="page-header">
            <div class="page-kicker">Evaluation Results</div>
            <h1>Model Benchmarks &amp; Controlled Comparisons</h1>
            <p>
                Review exported evaluation metrics from the training notebooks alongside the controlled
                paired BiLSTM experiment (<code>Models/BiLSTM.ipynb</code>).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Controlled BiLSTM evaluation (Models/BiLSTM.ipynb)
    controlled_path = PROJECT_ROOT / "Models" / "bilstm_original_vs_corrected_results.csv"
    st.subheader("Controlled paired BiLSTM evaluation (Models/BiLSTM.ipynb)")
    if controlled_path.exists():
        ctrl_df = pd.read_csv(controlled_path)
        c1, c2 = st.columns([1.15, 1.25], gap="large")
        with c1:
            st.dataframe(ctrl_df.round(4), use_container_width=True, hide_index=True)
            st.caption(
                "Evaluated on the exact same 1,129 test rows (80/20 stratified split of assamese_corrected_dataset.csv, "
                "seed=42) comparing raw `sentence` vs. `corrected_sentences`. Under identical splits, text correction "
                "improves BiLSTM accuracy from 72.45% to 76.35% (+3.90 pp) and Macro F1 from 0.7916 to 0.8394 (+0.0478)."
            )
        with c2:
            melted_ctrl = ctrl_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig_ctrl = px.bar(
                melted_ctrl,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                color_discrete_map={"Original text BiLSTM": "#2563eb", "Corrected text BiLSTM": "#0f766e"},
                title="Same-split BiLSTM: original vs. corrected text",
            )
            fig_ctrl.update_yaxes(range=[0, 1.0])
            st.plotly_chart(apply_chart_style(fig_ctrl, height=310), use_container_width=True)
    else:
        st.info("`Models/bilstm_original_vs_corrected_results.csv` was not found.")

    st.divider()

    # 2. Notebook summary CSVs across all 7 models
    st.subheader("All-model notebook summary (original vs. cleaned corpora)")
    st.warning(
        "Important methodological note: the 10,000-row original dataset contains 4,367 duplicate (sentence, emotion) rows. "
        "Notebooks that split before deduplicating (Original RNN, LSTM, BiLSTM, LR, MNB) inflate scores due to train-test overlap, "
        "whereas the cleaned corpus (5,643 rows) is smaller and imbalanced. Compare these historical CSVs with that context."
    )

    orig_res_path = PROJECT_ROOT / "Emotion_Detection_Ass-Eng_Original_dataset" / "model_comparison_summary.csv"
    clean_res_path = PROJECT_ROOT / "Emotion_Detection_Ass-Eng_Cleaned_dataset" / "model_results1.csv"
    orig_pred_path = PROJECT_ROOT / "Emotion_Detection_Ass-Eng_Original_dataset" / "original_test_predictions.csv"
    clean_pred_path = PROJECT_ROOT / "Emotion_Detection_Ass-Eng_Cleaned_dataset" / "cleaned_test_predictions.csv"

    orig_hist = pd.DataFrame()
    clean_hist = pd.DataFrame()

    if orig_res_path.exists() and clean_res_path.exists():
        orig_hist = pd.read_csv(orig_res_path)
        clean_raw = pd.read_csv(clean_res_path)
        score_cols = ["Accuracy", "Precision", "Recall", "Macro F1"]

        for frame in (orig_hist, clean_raw):
            for col in score_cols:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")

        orig_hist["Dataset"] = "Original"
        clean_hist = clean_raw.groupby("Model", as_index=False)[score_cols].max()
        clean_hist["Dataset"] = "Cleaned"

        combined = pd.concat([orig_hist, clean_hist], ignore_index=True)
        metric = st.selectbox("Compare models by metric", score_cols, index=3)

        fig_hist = px.bar(
            combined,
            x="Model",
            y=metric,
            color="Dataset",
            barmode="group",
            color_discrete_map=DATASET_COLORS,
            title=f"{metric} by model and dataset (notebook exports)",
        )
        fig_hist.update_yaxes(range=[0, 1.05])
        st.plotly_chart(apply_chart_style(fig_hist, height=400), use_container_width=True)

        merged = orig_hist[["Model", *score_cols]].merge(
            clean_hist[["Model", *score_cols]],
            on="Model",
            how="outer",
            suffixes=(" (Original)", " (Cleaned)"),
        )
        for m in score_cols:
            merged[f"{m} diff"] = merged[f"{m} (Cleaned)"] - merged[f"{m} (Original)"]
        st.dataframe(merged.round(4), use_container_width=True, hide_index=True)

        with st.expander("View unaggregated rows from cleaned model_results1.csv"):
            clean_raw_disp = clean_raw.copy()
            clean_raw_disp["Run"] = clean_raw_disp.groupby("Model").cumcount() + 1
            st.dataframe(clean_raw_disp[["Model", "Run", *score_cols]].round(4), use_container_width=True, hide_index=True)
            st.caption("Notice that cleaned LSTM collapsed to 0.1476 accuracy (0.0698 Macro F1), and Random Forest in the original summary matches Logistic Regression due to notebook export overlap.")
    else:
        st.warning("Historical summary CSVs were not found in the expected dataset folders.")

    st.divider()

    # 3. Per-class BiLSTM metrics from saved test prediction CSVs
    st.subheader("Per-emotion BiLSTM breakdown (from saved test predictions)")
    if orig_pred_path.exists() and clean_pred_path.exists():
        pred_frames = {
            "Original": pd.read_csv(orig_pred_path),
            "Cleaned": pd.read_csv(clean_pred_path),
        }
        labels = sorted(set().union(*[
            set(df["actual_emotion"].astype(str)) | set(df["predicted_emotion"].astype(str))
            for df in pred_frames.values()
        ]))

        overall_rows, class_tables = [], {}
        for name, df in pred_frames.items():
            y_true = df["actual_emotion"].astype(str)
            y_pred = df["predicted_emotion"].astype(str)
            acc = float((y_true == y_pred).mean())
            overall_rows.append({
                "Dataset": name,
                "Test rows": len(df),
                "Correct": int((y_true == y_pred).sum()),
                "Accuracy": f"{acc:.1%}",
            })
            p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
            class_tables[name] = pd.DataFrame({
                "Emotion": labels,
                f"{name} support": sup,
                f"{name} precision": p,
                f"{name} recall": r,
                f"{name} F1": f1,
            })

        st.dataframe(pd.DataFrame(overall_rows), use_container_width=True, hide_index=True)

        merged_cls = class_tables["Original"].merge(class_tables["Cleaned"], on="Emotion")
        f1_long = merged_cls.melt(id_vars="Emotion", value_vars=["Original F1", "Cleaned F1"], var_name="Dataset", value_name="F1")
        f1_long["Dataset"] = f1_long["Dataset"].str.replace(" F1", "", regex=False)

        fig_f1 = px.bar(
            f1_long,
            x="Emotion",
            y="F1",
            color="Dataset",
            barmode="group",
            color_discrete_map=DATASET_COLORS,
            title="BiLSTM F1 score per emotion (recomputed from saved predictions)",
        )
        fig_f1.update_yaxes(range=[0, 1.05])
        st.plotly_chart(apply_chart_style(fig_f1, height=370), use_container_width=True)
        st.dataframe(merged_cls.round(3), use_container_width=True, hide_index=True)

        with st.expander("Confusion matrices (Original vs. Cleaned BiLSTM test predictions)"):
            m_left, m_right = st.columns(2)
            for col, name in zip((m_left, m_right), ("Original", "Cleaned")):
                df = pred_frames[name]
                cm = confusion_matrix(df["actual_emotion"].astype(str), df["predicted_emotion"].astype(str), labels=labels)
                with col:
                    st.plotly_chart(confusion_heatmap(cm, labels, f"{name} BiLSTM"), use_container_width=True)
    else:
        st.info("Saved BiLSTM test prediction CSVs were not found.")

