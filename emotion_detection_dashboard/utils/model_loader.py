"""
utils/model_loader.py
Handles all model loading with st.cache_resource.
Reads artifact paths from model_registry.json.
"""

from __future__ import annotations

import json
import pickle
import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import streamlit as st

logger = logging.getLogger(__name__)

# ── Root of the dashboard project ──────────────────────────────────────────
DASHBOARD_ROOT = Path(__file__).parent.parent
REGISTRY_PATH = DASHBOARD_ROOT / "model_registry.json"

EMOTION_EMOJIS = {
    "anger": "😠",
    "anticipation": "🤔",
    "disgust": "🤢",
    "fear": "😨",
    "joy": "😊",
    "neutral": "😐",
    "sadness": "😢",
    "surprise": "😲",
    "trust": "🤝",
}


@st.cache_data
def load_registry() -> Dict:
    """Load model_registry.json from the dashboard root."""
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_label_classes() -> list[str]:
    registry = load_registry()
    return registry["label_classes"]


def artifact_ready(model_name: str) -> Tuple[bool, str]:
    """
    Returns (is_ready, reason_if_not).
    Checks all required artifact paths exist on disk.
    """
    registry = load_registry()
    models = registry.get("models", {})
    if model_name not in models:
        return False, f"Model '{model_name}' not found in registry."

    cfg = models[model_name]
    artifacts = cfg.get("artifacts", {})
    if not artifacts:
        return False, "No artifact paths registered."

    missing = []
    for key, rel_path in artifacts.items():
        full = DASHBOARD_ROOT / rel_path
        if not full.exists():
            missing.append(str(rel_path))

    if missing:
        return False, f"Missing files: {', '.join(missing)}"
    return True, ""


def list_ready_models() -> list[str]:
    """Return names of all models whose artifacts are on disk."""
    registry = load_registry()
    ready = []
    for name in registry.get("models", {}):
        ok, _ = artifact_ready(name)
        if ok:
            ready.append(name)
    return ready


# ── Individual loaders with cache ──────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _load_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def _load_keras_model(path: str):
    import tensorflow as tf  # noqa: PLC0415
    return tf.keras.models.load_model(path)


@st.cache_resource(show_spinner=False)
def _load_keras_tokenizer(path: str):
    # pyrefly: ignore[missing-import]
    from tensorflow.keras.preprocessing.text import tokenizer_from_json  # noqa: PLC0415
    with open(path, "r", encoding="utf-8") as f:
        return tokenizer_from_json(f.read())


def load_artifacts(model_name: str) -> Optional[Dict[str, Any]]:
    """
    Load all artifacts for a given model name.
    Returns a dict with keys: model, tfidf (optional), tokenizer (optional),
    dict_vectorizer (optional), config, type.
    Returns None if artifacts are missing.
    """
    ok, reason = artifact_ready(model_name)
    if not ok:
        return None

    registry = load_registry()
    cfg = registry["models"][model_name]
    artifacts = cfg["artifacts"]
    model_type = cfg["type"]
    loaded: Dict[str, Any] = {"config": cfg, "type": model_type}

    try:
        if model_type in ("sklearn", "sklearn_svm", "sklearn_pos"):
            loaded["model"] = _load_pickle(str(DASHBOARD_ROOT / artifacts["model"]))
            if "tfidf" in artifacts:
                loaded["tfidf"] = _load_pickle(str(DASHBOARD_ROOT / artifacts["tfidf"]))
            if "dict_vectorizer" in artifacts:
                loaded["dict_vectorizer"] = _load_pickle(
                    str(DASHBOARD_ROOT / artifacts["dict_vectorizer"])
                )

        elif model_type == "keras":
            loaded["model"] = _load_keras_model(str(DASHBOARD_ROOT / artifacts["model"]))
            if "tokenizer" in artifacts:
                loaded["tokenizer"] = _load_keras_tokenizer(
                    str(DASHBOARD_ROOT / artifacts["tokenizer"])
                )

    except Exception as exc:
        logger.exception("Failed to load artifact for %s: %s", model_name, exc)
        return None

    return loaded