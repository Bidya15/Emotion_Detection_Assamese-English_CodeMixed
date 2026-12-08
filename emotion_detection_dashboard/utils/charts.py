"""Plotly chart builders with a unified light academic theme."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

EMOTION_COLORS: Dict[str, str] = {
    "anger": "#dc2626",
    "anticipation": "#d97706",
    "disgust": "#65a30d",
    "fear": "#4f46e5",
    "joy": "#059669",
    "neutral": "#64748b",
    "sadness": "#2563eb",
    "surprise": "#9333ea",
    "trust": "#0d9488",
}

DATASET_COLORS: Dict[str, str] = {
    "Original": "#2563eb",
    "Cleaned": "#0f766e",
    "Corrected": "#0f766e",
}


def apply_chart_style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color="#1e293b", size=12),
        title_font=dict(size=14, color="#0f172a"),
        margin=dict(l=24, r=24, t=48, b=24),
        height=height,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9", linecolor="#cbd5e1", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9", linecolor="#cbd5e1", zeroline=False)
    return fig


def score_breakdown_bar(labels: List[str], scores: List[float], score_kind: str) -> go.Figure:
    df = pd.DataFrame({"Emotion": labels, "Score": scores}).sort_values("Score", ascending=True)
    colors = [EMOTION_COLORS.get(e.lower(), "#2563eb") for e in df["Emotion"]]
    title = "Estimated class probabilities" if score_kind == "probability" else "SVM decision scores (not probabilities)"

    fig = go.Figure(
        go.Bar(
            x=df["Score"],
            y=df["Emotion"],
            orientation="h",
            marker=dict(color=colors),
            text=[f"{s:.1%}" if score_kind == "probability" else f"{s:+.2f}" for s in df["Score"]],
            textposition="outside",
        )
    )
    fig.update_layout(title=title)
    fig.update_yaxes(showgrid=False)
    if score_kind == "probability":
        max_val = max(df["Score"].max(), 0.1)
        fig.update_xaxes(range=[0, min(1.12, max_val * 1.22)], tickformat=".0%")
    return apply_chart_style(fig, height=310)


def confusion_heatmap(cm: np.ndarray, labels: List[str], title: str) -> go.Figure:
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicted emotion", "y": "True emotion"},
        title=title,
    )
    fig.update_layout(coloraxis_showscale=False)
    return apply_chart_style(fig, height=430)
