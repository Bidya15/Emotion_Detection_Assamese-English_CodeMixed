"""Model artifact loading and registry helpers."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st

logger = logging.getLogger(__name__)

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = DASHBOARD_ROOT / "model_registry.json"


@st.cache_data
def load_registry() -> Dict[str, Any]:
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_label_classes() -> list[str]:
    return load_registry()["label_classes"]


def artifact_ready(model_name: str) -> Tuple[bool, str]:
    """Check whether every file listed for a model exists on disk."""
    models = load_registry().get("models", {})
    if model_name not in models:
        return False, f"Model '{model_name}' not found in registry."

    artifacts = models[model_name].get("artifacts", {})
    if not artifacts:
        return False, "No artifact paths registered."

    missing = [str(rel) for rel in artifacts.values() if not (DASHBOARD_ROOT / rel).exists()]
    if missing:
        return False, f"Missing files: {', '.join(missing)}"
    return True, ""


def list_ready_models() -> list[str]:
    registry = load_registry()
    return [name for name in registry.get("models", {}) if artifact_ready(name)[0]]


@st.cache_resource(show_spinner=False)
def _load_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def _load_keras_model(path: str):
    import tensorflow as tf
    return tf.keras.models.load_model(path)


@st.cache_resource(show_spinner=False)
def _load_keras_tokenizer(path: str):
    from tensorflow.keras.preprocessing.text import tokenizer_from_json
    with open(path, "r", encoding="utf-8") as f:
        return tokenizer_from_json(f.read())


def load_artifacts(model_name: str) -> Optional[Dict[str, Any]]:
    """Load cached model, vectorizer, or tokenizer artifacts for inference."""
    ok, _ = artifact_ready(model_name)
    if not ok:
        return None

    cfg = load_registry()["models"][model_name]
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
        logger.exception("Failed to load artifacts for %s: %s", model_name, exc)
        return None

    return loaded
