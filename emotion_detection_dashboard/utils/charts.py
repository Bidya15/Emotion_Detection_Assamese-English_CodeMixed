"""
utils/charts.py
Reusable Plotly chart builders used across dashboard pages.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd
# pyrefly: ignore[missing-import]
import plotly.express as px
# pyrefly: ignore[missing-import]
import plotly.graph_objects as go

# ── Palette ─────────────────────────────────────────────────────────────────
EMOTION_COLORS = {
    "anger": "#EF4444",
    "anticipation": "#F97316",
    "disgust": "#84CC16",
    "fear": "#6366F1",
    "joy": "#FBBF24",
    "neutral": "#94A3B8",
    "sadness": "#3B82F6",
    "surprise": "#EC4899",
    "trust": "#10B981",
}

MODEL_COLORS = {
    "BiLSTM (Original)": "#6366F1",
    "RNN (Original)": "#8B5CF6",
    "LSTM (Original)": "#A78BFA",
    "Logistic Regression (Original)": "#10B981",
    "Random Forest (Original)": "#059669",
    "Multinomial Naive Bayes (Original)": "#34D399",
    "SVM / LinearSVC (Original)": "#F59E0B",
    "BiLSTM (Cleaned)": "#EF4444",
    "RNN (Cleaned)": "#F87171",
    "LSTM (Cleaned)": "#FCA5A5",
    "Logistic Regression (Cleaned)": "#3B82F6",
    "Random Forest (Cleaned)": "#60A5FA",
    "Multinomial Naive Bayes (Cleaned)": "#93C5FD",
    "SVM / LinearSVC (Cleaned)": "#FBBF24",
}

PLOTLY_TEMPLATE = "plotly_dark"


def probability_bar(proba_dict: Dict[str, float], predicted: str) -> go.Figure:
    """Horizontal bar chart of class probabilities."""
    df = pd.DataFrame(
        {"Emotion": list(proba_dict.keys()), "Probability": list(proba_dict.values())}
    ).sort_values("Probability", ascending=True)

    colors = [
        "#6366F1" if e == predicted else EMOTION_COLORS.get(e, "#94A3B8")
        for e in df["Emotion"]
    ]

    fig = go.Figure(
        go.Bar(
            x=df["Probability"],
            y=df["Emotion"],
            orientation="h",
            marker_color=colors,
            text=[f"{p:.1%}" for p in df["Probability"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        xaxis_title="Probability",
        yaxis_title="Emotion",
        height=360,
        margin=dict(l=10, r=60, t=20, b=10),
        showlegend=False,
        xaxis=dict(range=[0, 1.05]),
    )
    return fig


def decision_score_bar(score_dict: Dict[str, float], predicted: str) -> go.Figure:
    """Horizontal bar chart for SVM decision scores (NOT probabilities)."""
    df = pd.DataFrame(
        {"Emotion": list(score_dict.keys()), "Decision Score": list(score_dict.values())}
    ).sort_values("Decision Score", ascending=True)

    colors = [
        "#F97316" if e == predicted else "#64748B"
        for e in df["Emotion"]
    ]

    fig = go.Figure(
        go.Bar(
            x=df["Decision Score"],
            y=df["Emotion"],
            orientation="h",
            marker_color=colors,
            text=[f"{s:.3f}" for s in df["Decision Score"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        xaxis_title="Decision Score (not a probability)",
        yaxis_title="Emotion",
        height=360,
        margin=dict(l=10, r=80, t=20, b=10),
        showlegend=False,
    )
    return fig


def model_comparison_bar(
    df: pd.DataFrame,
    metric: str = "Macro F1",
    title: str = "Model Comparison",
) -> go.Figure:
    """Grouped bar chart comparing models on a metric."""
    df_sorted = df.sort_values(metric, ascending=False).copy()
    colors = [MODEL_COLORS.get(m, "#94A3B8") for m in df_sorted["Model"]]

    fig = go.Figure(
        go.Bar(
            x=df_sorted["Model"],
            y=df_sorted[metric],
            marker_color=colors,
            text=[f"{v:.3f}" for v in df_sorted[metric]],
            textposition="outside",
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=title,
        xaxis_title="Model",
        yaxis_title=metric,
        height=420,
        margin=dict(l=10, r=10, t=50, b=120),
        xaxis=dict(tickangle=-30),
        yaxis=dict(range=[0, 1.05]),
    )
    return fig


def orig_vs_cleaned_grouped(df: pd.DataFrame, metric_prefix: str = "Accuracy") -> go.Figure:
    """Grouped bar chart for original vs cleaned comparison."""
    orig_col = f"Original — {metric_prefix}"
    clean_col = f"Cleaned — {metric_prefix}"

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Original",
        x=df["Model"],
        y=df[orig_col],
        marker_color="#6366F1",
        text=[f"{v:.3f}" for v in df[orig_col]],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Cleaned",
        x=df["Model"],
        y=df[clean_col],
        marker_color="#F97316",
        text=[f"{v:.3f}" for v in df[clean_col]],
        textposition="outside",
    ))
    fig.update_layout(
        barmode="group",
        template=PLOTLY_TEMPLATE,
        title=f"Original vs Cleaned — {metric_prefix}",
        yaxis_title=metric_prefix,
        height=440,
        margin=dict(l=10, r=10, t=50, b=120),
        xaxis=dict(tickangle=-30),
        yaxis=dict(range=[0, 1.1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def confusion_matrix_heatmap(
    cm: list,
    labels: list[str],
    title: str = "Confusion Matrix",
) -> go.Figure:
    """Annotated heatmap for a confusion matrix."""
    import numpy as np

    cm_arr = np.array(cm)
    normalized = cm_arr.astype(float) / (cm_arr.sum(axis=1, keepdims=True) + 1e-10)

    fig = go.Figure(
        go.Heatmap(
            z=normalized,
            x=labels,
            y=labels,
            colorscale="Viridis",
            text=cm_arr,
            texttemplate="%{text}",
            showscale=True,
            colorbar=dict(title="Normalized"),
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=520,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig


def emotion_distribution_pie(df: pd.DataFrame, emotion_col: str = "emotion") -> go.Figure:
    counts = df[emotion_col].value_counts().reset_index()
    counts.columns = ["Emotion", "Count"]
    colors = [EMOTION_COLORS.get(e, "#94A3B8") for e in counts["Emotion"]]

    fig = px.pie(
        counts,
        names="Emotion",
        values="Count",
        color_discrete_sequence=colors,
        hole=0.4,
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=400,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h"),
    )
    return fig


def pos_comparison_bar(pos_results: pd.DataFrame) -> go.Figure:
    """Bar chart comparing TF-IDF Only vs TF-IDF + POS across metrics."""
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    colors = {"TF-IDF Only": "#6366F1", "TF-IDF + POS": "#F97316"}

    fig = go.Figure()
    for _, row in pos_results.iterrows():
        fig.add_trace(go.Bar(
            name=row["Experiment"],
            x=metrics,
            y=[row[m] for m in metrics],
            marker_color=colors.get(row["Experiment"], "#94A3B8"),
            text=[f"{row[m]:.4f}" for m in metrics],
            textposition="outside",
        ))

    fig.update_layout(
        barmode="group",
        template=PLOTLY_TEMPLATE,
        title="POS Feature Experiment: TF-IDF Only vs TF-IDF + POS",
        yaxis_title="Score",
        height=420,
        yaxis=dict(range=[0, 1.0]),
        margin=dict(l=10, r=10, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig

def orig_vs_cleaned_grouped(df: pd.DataFrame, metric_prefix: str = "Accuracy") -> go.Figure:
    """Grouped bar chart for original vs cleaned comparison."""
    orig_col = f"Original — {metric_prefix}"
    clean_col = f"Cleaned — {metric_prefix}"

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Original",
        x=df["Model"],
        y=df[orig_col],
        marker_color="#6366F1",
        text=[f"{v:.3f}" for v in df[orig_col]],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Cleaned",
        x=df["Model"],
        y=df[clean_col],
        marker_color="#F97316",
        text=[f"{v:.3f}" for v in df[clean_col]],
        textposition="outside",
    ))
    fig.update_layout(
        barmode="group",
        template=PLOTLY_TEMPLATE,
        title=f"Original vs Cleaned — {metric_prefix}",
        yaxis_title=metric_prefix,
        height=440,
        margin=dict(l=10, r=10, t=50, b=120),
        xaxis=dict(tickangle=-30),
        yaxis=dict(range=[0, 1.1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def confusion_matrix_heatmap(
    cm: list,
    labels: list[str],
    title: str = "Confusion Matrix",
) -> go.Figure:
    """Annotated heatmap for a confusion matrix."""
    import numpy as np

    cm_arr = np.array(cm)
    normalized = cm_arr.astype(float) / (cm_arr.sum(axis=1, keepdims=True) + 1e-10)

    fig = go.Figure(
        go.Heatmap(
            z=normalized,
            x=labels,
            y=labels,
            colorscale="Viridis",
            text=cm_arr,
            texttemplate="%{text}",
            showscale=True,
            colorbar=dict(title="Normalized"),
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=520,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig


def emotion_distribution_pie(df: pd.DataFrame, emotion_col: str = "emotion") -> go.Figure:
    counts = df[emotion_col].value_counts().reset_index()
    counts.columns = ["Emotion", "Count"]
    colors = [EMOTION_COLORS.get(e, "#94A3B8") for e in counts["Emotion"]]

    fig = px.pie(
        counts,
        names="Emotion",
        values="Count",
        color_discrete_sequence=colors,
        hole=0.4,
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=400,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h"),
    )
    return fig


def pos_comparison_bar(pos_results: pd.DataFrame) -> go.Figure:
    """Bar chart comparing TF-IDF Only vs TF-IDF + POS across metrics."""
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    colors = {"TF-IDF Only": "#6366F1", "TF-IDF + POS": "#F97316"}

    fig = go.Figure()
    for _, row in pos_results.iterrows():
        fig.add_trace(go.Bar(
            name=row["Experiment"],
            x=metrics,
            y=[row[m] for m in metrics],
            marker_color=colors.get(row["Experiment"], "#94A3B8"),
            text=[f"{row[m]:.4f}" for m in metrics],
            textposition="outside",
        ))

    fig.update_layout(
        barmode="group",
        template=PLOTLY_TEMPLATE,
        title="POS Feature Experiment: TF-IDF Only vs TF-IDF + POS",
        yaxis_title="Score",
        height=420,
        yaxis=dict(range=[0, 1.0]),
        margin=dict(l=10, r=10, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
