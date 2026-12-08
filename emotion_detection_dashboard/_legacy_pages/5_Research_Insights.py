"""
pages/5_Research_Insights.py
Dataset distribution, confusion matrices, error analysis,
misclassified examples, and original vs. cleaned comparison.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

from utils.charts import emotion_distribution_pie, PLOTLY_TEMPLATE, EMOTION_COLORS

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR = Path(__file__).parent.parent.parent / "Data"

st.set_page_config(
    page_title="Research Insights",
    page_icon="📚",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
.page-header {
    background: linear-gradient(90deg, #43e97b, #38f9d7);
    border-radius: 14px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
}
.page-header h1 { color: #0f172a; margin: 0; font-size: 1.9rem; font-weight: 800; }
.page-header p { color: rgba(15,23,42,0.75); margin: 0.3rem 0 0; }
.insight-card {
    background: rgba(255,255,255,0.05);
    border-left: 4px solid #6366f1;
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    color: rgba(255,255,255,0.82);
    font-size: 0.9rem;
}
section[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="page-header">
  <h1>📚 Research Insights</h1>
  <p>Dataset distributions, error analysis, misclassified examples, and research findings.</p>
</div>
""", unsafe_allow_html=True)


# ── Data loaders ──────────────────────────────────────────────────────────────
@st.cache_data
def load_csv_safe(path: Path):
    if not path.exists():
        return None
    return pd.read_csv(path)


orig_preds = load_csv_safe(RESULTS_DIR / "original_test_predictions.csv")
clean_preds = load_csv_safe(RESULTS_DIR / "cleaned_test_predictions.csv")
orig_misc = load_csv_safe(RESULTS_DIR / "original_misclassified.csv")
clean_misc = load_csv_safe(RESULTS_DIR / "cleaned_misclassified.csv")
both_wrong = load_csv_safe(RESULTS_DIR / "both_models_incorrect.csv")
both_right = load_csv_safe(RESULTS_DIR / "both_models_correct.csv")
helped = load_csv_safe(RESULTS_DIR / "cleaning_helped.csv")
hurt = load_csv_safe(RESULTS_DIR / "cleaning_hurt.csv")
overlap = load_csv_safe(RESULTS_DIR / "original_vs_cleaned_error_comparison.csv")


tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dataset Distribution",
    "❌ Error Analysis",
    "🔍 Misclassified Examples",
    "🔬 Cleaning Impact",
])


# ══════════════════════════════════════════════════════
with tab1:
    st.markdown("### 📊 Emotion Class Distribution")

    # Known original distribution (from RNN notebook output)
    orig_dist = pd.DataFrame({
        "emotion": ["anger", "anticipation", "disgust", "fear", "joy", "neutral",
                    "sadness", "surprise", "trust"],
        "count_original": [1111, 343, 243, 268, 1112, 686, 1110, 166, 594],
        "count_cleaned": [1111, 49, 24, 34, 1112, 507, 1110, 17, 260],
    })

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Original Dataset (10 000 → 5 633 unique)")
        fig_orig = px.bar(
            orig_dist, x="emotion", y="count_original",
            color="emotion",
            color_discrete_map=EMOTION_COLORS,
            template=PLOTLY_TEMPLATE,
            title="Original Dataset — Emotion Distribution",
            labels={"count_original": "Count", "emotion": "Emotion"},
        )
        fig_orig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_orig, use_container_width=True)

    with col_b:
        st.markdown("#### Cleaned Dataset (5 643 → 4 224 after dedup)")
        fig_clean = px.bar(
            orig_dist, x="emotion", y="count_cleaned",
            color="emotion",
            color_discrete_map=EMOTION_COLORS,
            template=PLOTLY_TEMPLATE,
            title="Cleaned Dataset — Emotion Distribution",
            labels={"count_cleaned": "Count", "emotion": "Emotion"},
        )
        fig_clean.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_clean, use_container_width=True)

    st.markdown("""
    <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #43e97b; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-top: 0.8rem; margin-bottom: 1.2rem; font-size: 0.88rem; color: rgba(255,255,255,0.85);">
      <b>📊 Understanding the Dataset Distribution Graphs:</b><br>
      • <b>Original Dataset (Left):</b> The raw corpus comprises 10,000 sentences (5,633 unique after dedup). Notice the strong tri-cluster of <b>Anger (1,111)</b>, <b>Joy (1,112)</b>, and <b>Sadness (1,110)</b>, followed by <b>Neutral (686)</b> and <b>Trust (594)</b>. 
        Minority classes like <b>Anticipation (343)</b>, <b>Fear (268)</b>, <b>Disgust (243)</b>, and <b>Surprise (166)</b> reflect the natural rarity of these emotions in daily social media discussions.<br>
      • <b>Cleaned Dataset (Right):</b> In the manually reviewed and cleaned dataset (5,643 total, 4,224 unique), redundant and noisy sentences were culled. This significantly compressed the minority classes (anticipation: 49, disgust: 24, surprise: 17), creating an acute class-imbalance challenge that required deep sequence modeling (BiLSTM) rather than naive counting.
    </div>
    """, unsafe_allow_html=True)

    # Distribution table
    st.markdown("#### 📋 Emotion Sample Counts Comparison Table")
    st.dataframe(orig_dist, use_container_width=True, hide_index=True)

    st.markdown("""
    <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #6366f1; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-top: 0.5rem; margin-bottom: 1.5rem; font-size: 0.88rem; color: rgba(255,255,255,0.85);">
      <b>📌 Table Guide:</b><br>
      • <code>count_original</code>: Raw frequency in the initial web-scraped dataset.<br>
      • <code>count_cleaned</code>: Post-cleaning sample frequency after removing duplicates, ambiguous tokens, and correcting grammatical alignments.
    </div>
    """, unsafe_allow_html=True)

    # If original test predictions available, show actual distribution
    if orig_preds is not None:
        st.markdown("---")
        st.markdown("#### 🥧 Original Test Set — Distribution of Predictions")
        pred_cols = [c for c in orig_preds.columns
                     if "pred" in c.lower() or "true" in c.lower() or "label" in c.lower()]
        if pred_cols:
            true_col = next((c for c in pred_cols if "true" in c.lower()), pred_cols[0])
            val_counts = orig_preds[true_col].value_counts().reset_index()
            val_counts.columns = ["Emotion", "Count"]
            fig_pie = emotion_distribution_pie(orig_preds, true_col)
            st.plotly_chart(fig_pie, use_container_width=True)
            
            st.markdown("""
            <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #38bdf8; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-top: 0.5rem; margin-bottom: 1.5rem; font-size: 0.88rem; color: rgba(255,255,255,0.85);">
              <b>🥧 Pie Chart Breakdown:</b> Displays the stratified 15% test partition evaluated during model benchmarking. 
              The proportional slices mirror the training set distribution, ensuring that macro-averaged evaluation metrics accurately reflect model generalization.
            </div>
            """, unsafe_allow_html=True)



# ══════════════════════════════════════════════════════
with tab2:
    st.markdown("### ❌ Error Analysis")
    st.caption("Analysis of misclassification patterns on the test set.")

    if orig_preds is not None:
        pred_cols = [c for c in orig_preds.columns
                     if "pred" in c.lower() or "true" in c.lower() or "label" in c.lower()]
        text_cols = [c for c in orig_preds.columns
                     if "sentence" in c.lower() or "text" in c.lower() or "sentence" in c.lower()]

        if len(pred_cols) >= 2:
            true_col = next((c for c in pred_cols if "true" in c.lower()), pred_cols[0])
            pred_col = next((c for c in pred_cols if "pred" in c.lower()), pred_cols[1])

            st.markdown("#### Confusion Matrix (from test predictions)")
            labels = sorted(orig_preds[true_col].unique().tolist())
            cm = pd.crosstab(orig_preds[true_col], orig_preds[pred_col],
                             rownames=["Actual"], colnames=["Predicted"])
            # Align to label order
            cm = cm.reindex(index=labels, columns=labels, fill_value=0)

            cm_arr = cm.values.astype(float)
            norm = cm_arr / (cm_arr.sum(axis=1, keepdims=True) + 1e-10)

            fig_cm = go.Figure(go.Heatmap(
                z=norm,
                x=labels,
                y=labels,
                colorscale="Viridis",
                text=cm_arr.astype(int),
                texttemplate="%{text}",
                colorbar=dict(title="Normalized"),
            ))
            fig_cm.update_layout(
                template=PLOTLY_TEMPLATE,
                title="Confusion Matrix — Original Dataset (BiLSTM predictions)",
                xaxis_title="Predicted Emotion",
                yaxis_title="Actual Emotion",
                height=540,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

            st.markdown("""
            <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #6366f1; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-top: 0.8rem; margin-bottom: 1.5rem; font-size: 0.88rem; color: rgba(255,255,255,0.85);">
              <b>🎯 How to Read the Normalized Confusion Matrix Heatmap:</b><br>
              • <b>Axes:</b> The vertical Y-axis lists the <b>Actual (Ground Truth)</b> emotion labels; the horizontal X-axis indicates the <b>Model's Predicted</b> classes.<br>
              • <b>Diagonal Cells ($Actual = Predicted$):</b> High values (bright yellow/green) along the main downward diagonal indicate correct predictions. The integer overlaid inside each cell is the raw count of test samples, while the color scale reflects recall normalization $\\frac{C_{i,j}}{\\sum_k C_{i,k}}$.<br>
              • <b>Off-Diagonal Confusion Clusters:</b>
                <ul>
                  <li><b>Anger ↔ Disgust:</b> Notable off-diagonal dispersion because grievances in code-mixed political posts frequently express both repulsive disgust and aggressive anger simultaneously.</li>
                  <li><b>Joy ↔ Trust:</b> Strong mutual confusion due to shared congratulatory Assamese expressions like <i>ধন্যবাদ</i> (thank you) paired with English positive adjectives (<i>good, great</i>).</li>
                  <li><b>Neutral Dispersion:</b> Factual news headlines without explicit exclamation marks or emotional adjectives tend to leak across weak emotional boundaries.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    if orig_misc is not None:
        st.markdown("---")
        st.markdown("#### 📊 Misclassification Rate by Emotion")
        total_col = [c for c in orig_misc.columns if "total" in c.lower()]
        misc_col = [c for c in orig_misc.columns if "wrong" in c.lower() or "incorrect" in c.lower()]
        emotion_col = [c for c in orig_misc.columns if "emotion" in c.lower() or "label" in c.lower() or "true" in c.lower()]

        if emotion_col:
            misc_count = orig_misc[emotion_col[0]].value_counts().reset_index()
            misc_count.columns = ["Emotion", "Misclassified Count"]
            fig_misc = px.bar(
                misc_count, x="Emotion", y="Misclassified Count",
                color="Emotion",
                color_discrete_map=EMOTION_COLORS,
                template=PLOTLY_TEMPLATE,
                title="Misclassified Test Samples per Emotion Category",
            )
            fig_misc.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig_misc, use_container_width=True)

            st.markdown("""
            <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #ef4444; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-top: 0.5rem; margin-bottom: 1.5rem; font-size: 0.88rem; color: rgba(255,255,255,0.85);">
              <b>📉 Error Rate Breakdown:</b> Higher misclassification counts for dominant classes (Anger, Joy, Sadness) are proportional to their larger representation in the test set. 
              However, when evaluated by percentage error rate, subtle minority emotions (Anticipation and Fear) exhibit higher vulnerability to boundary confusion.
            </div>
            """, unsafe_allow_html=True)

    if both_wrong is not None:
        st.markdown("---")
        st.markdown(f"#### ⚠️ Both Pipelines Incorrect — {len(both_wrong)} Severe Error Cases")
        st.caption("Sentences where both Original and Cleaned models failed, representing inherently ambiguous or challenging linguistic samples.")
        show_cols = [c for c in both_wrong.columns if c != "Unnamed: 0"][:6]
        st.dataframe(both_wrong[show_cols].head(20), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🔍 Misclassified Sentence Examples Explorer")
    st.caption("Inspect specific code-mixed sentences that triggered classification errors.")

    dataset_choice = st.radio(
        "Choose evaluation corpus:",
        ["Original", "Cleaned"],
        horizontal=True,
        key="misc_dataset",
    )
    misc_df = orig_misc if dataset_choice == "Original" else clean_misc

    if misc_df is not None:
        # Filter controls
        emotion_cols = [c for c in misc_df.columns
                        if "true" in c.lower() or "actual" in c.lower() or "label" in c.lower()]
        if emotion_cols:
            ec = emotion_cols[0]
            unique_emotions = sorted(misc_df[ec].dropna().unique().tolist())
            filter_emotion = st.multiselect(
                "Filter by Ground-Truth (True) Emotion:",
                unique_emotions,
                default=[],
                key="misc_filter",
            )
            filtered = misc_df[misc_df[ec].isin(filter_emotion)] if filter_emotion else misc_df
        else:
            filtered = misc_df

        n_show = st.slider("Number of examples to display:", 5, 50, 15, key="misc_n")
        show_cols = [c for c in filtered.columns if c != "Unnamed: 0"]

        # Avoid showing identifying info — drop index-like columns
        show_cols = [c for c in show_cols
                     if not any(x in c.lower() for x in ["index", "idx", "id"])][:8]
        st.dataframe(filtered[show_cols].head(n_show), use_container_width=True, hide_index=True)
        st.caption(f"Displaying {min(n_show, len(filtered))} of {len(filtered)} misclassified samples.")

        st.markdown("""
        <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #a855f7; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-top: 0.8rem; margin-bottom: 1.5rem; font-size: 0.88rem; color: rgba(255,255,255,0.85);">
          <b>🔍 Linguistic Insights from Misclassified Examples:</b><br>
          • <b>Code-Switching at Clause Boundaries:</b> When a speaker begins an utterance in Assamese expressing frustration but concludes in English with a polite sign-off (e.g. <i>"no problem"</i>), models frequently predict the sentiment of the terminal English phrase.<br>
          • <b>Implicit Sarcasm:</b> Assamese rhetorical particles like <i>-হে</i> or <i>-চোন</i> invert sentence valence into ironic mockery, which models lacking deep pragmatic context misread as positive.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info(f"Misclassified CSV for {dataset_choice} dataset not found in results folder.")


# ══════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🔬 Comparative Impact of Text Cleaning")
    st.caption("Granular sample-level analysis isolating the exact cases where text cleaning helped vs where it hurt.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"#### ✅ Cleaning Helped — {len(helped) if helped is not None else 0} Samples")
        if helped is not None:
            show_cols_h = [c for c in helped.columns
                           if c != "Unnamed: 0" and "id" not in c.lower()][:6]
            st.dataframe(helped[show_cols_h].head(15), use_container_width=True, hide_index=True)
            st.markdown("""
            <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #10b981; padding: 0.6rem 1rem; border-radius: 0 8px 8px 0; font-size: 0.85rem; color: rgba(255,255,255,0.8);">
              <b>Why Cleaning Helped:</b> Normalized vernacular spellings (e.g., standardizing <code>হ'ল</code> from <code>হল</code>) 
              allowed the embedding layer to recognize key sentiment verbs that were previously treated as out-of-vocabulary <code>&lt;OOV&gt;</code> tokens.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("`cleaning_helped.csv` not found.")

    with col2:
        st.markdown(f"#### ❌ Cleaning Hurt — {len(hurt) if hurt is not None else 0} Samples")
        if hurt is not None:
            show_cols_hurt = [c for c in hurt.columns
                              if c != "Unnamed: 0" and "id" not in c.lower()][:6]
            st.dataframe(hurt[show_cols_hurt].head(15), use_container_width=True, hide_index=True)
            st.markdown("""
            <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #ef4444; padding: 0.6rem 1rem; border-radius: 0 8px 8px 0; font-size: 0.85rem; color: rgba(255,255,255,0.8);">
              <b>Why Cleaning Hurt:</b> Over-aggressive token stripping occasionally purged informal punctuation (e.g. repeated question marks or emojis) 
              that served as critical emotional intensity signals in raw text.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("`cleaning_hurt.csv` not found.")

    st.markdown("---")
    st.markdown("#### 📋 Full Error Overlap Analysis Table")
    if overlap is not None:
        st.caption(f"Total samples evaluated in overlap analysis: {len(overlap)}")
        ov_cols = [c for c in overlap.columns if c != "Unnamed: 0"][:8]
        st.dataframe(overlap[ov_cols].head(30), use_container_width=True, hide_index=True)
        
        st.markdown("""
        <div style="background: rgba(255,255,255,0.04); border-left: 3px solid #38bdf8; padding: 0.8rem 1.2rem; border-radius: 0 10px 10px 0; margin-top: 0.5rem; margin-bottom: 1.5rem; font-size: 0.88rem; color: rgba(255,255,255,0.85);">
          <b>📋 Table Interpretation:</b> This cross-sectional table compares test predictions sample by sample across both pipelines. 
          It tracks true labels, original predictions, cleaned predictions, and whether the cleaning transformation altered the classification outcome.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("`original_vs_cleaned_error_comparison.csv` not found.")


    # Research findings summary
    st.markdown("---")
    st.markdown("### 📖 Final Research Findings")
    st.markdown("""
    <div class="insight-card">
      <b>1. Deep Learning Dominates:</b> BiLSTM achieves 88.4% accuracy on the original dataset,
      significantly outperforming all traditional ML models. RNN (82.1%) also surpasses LR and RF.
    </div>
    <div class="insight-card">
      <b>2. TF-IDF Baseline is Competitive:</b> Logistic Regression (76.5%) and Random Forest (76.5%)
      achieve reasonable results with simple TF-IDF features, validating the discriminative power
      of n-gram patterns in code-mixed text.
    </div>
    <div class="insight-card">
      <b>3. Cleaning Has Mixed Effects:</b> Text cleaning improved BiLSTM's precision and F1, but
      severely degraded LSTM performance. The reduced and imbalanced cleaned dataset size is the
      primary cause of degradation in most models.
    </div>
    <div class="insight-card">
      <b>4. POS Features Provide Marginal Benefit:</b> Adding NLTK POS features to TF-IDF slightly
      improved Macro Recall (+0.57%) but slightly hurt Accuracy and Precision. The English POS
      tagger assigns imperfect tags to Assamese tokens, limiting discriminative power.
    </div>
    <div class="insight-card">
      <b>5. Confusion Classes:</b> Anger, joy, and sadness are frequently confused with each other
      and with neutral — consistent with the known difficulty of sentiment disambiguation in
      short code-mixed social media texts.
    </div>
    """, unsafe_allow_html=True)
