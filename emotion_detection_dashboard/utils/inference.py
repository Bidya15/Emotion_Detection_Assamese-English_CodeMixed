"""Inference pipelines matching the training setup for each model type."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

# Must match sklearn LabelEncoder alphabetical class order used during training
LABEL_CLASSES = [
    "anger", "anticipation", "disgust", "fear",
    "joy", "neutral", "sadness", "surprise", "trust",
]


def _validate_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input text is empty.")
    return cleaned


def predict_sklearn(text: str, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    text = _validate_text(text)
    X = artifacts["tfidf"].transform([text])
    model = artifacts["model"]

    pred_idx = model.predict(X)[0]
    label = LABEL_CLASSES[pred_idx]

    proba_dict = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        proba_dict = {cls: float(p) for cls, p in zip(LABEL_CLASSES, probs)}

    return {"label": label, "probabilities": proba_dict, "decision_scores": None}


def predict_svm(text: str, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    """Run LinearSVC inference; decision_scores are margins, not probabilities."""
    text = _validate_text(text)
    X = artifacts["tfidf"].transform([text])
    model = artifacts["model"]

    pred_idx = model.predict(X)[0]
    label = LABEL_CLASSES[pred_idx]

    decision = model.decision_function(X)[0]
    decision_dict = {cls: float(s) for cls, s in zip(LABEL_CLASSES, decision)}

    return {"label": label, "probabilities": None, "decision_scores": decision_dict}


def predict_keras(text: str, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    text = _validate_text(text)
    tokenizer = artifacts["tokenizer"]
    model = artifacts["model"]
    seq_params = artifacts["config"]["sequence_params"]

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(
        seq,
        maxlen=seq_params["max_length"],
        padding=seq_params.get("padding", "post"),
        truncating=seq_params.get("truncating", "post"),
    )

    probs = model.predict(padded, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    label = LABEL_CLASSES[pred_idx]
    proba_dict = {cls: float(p) for cls, p in zip(LABEL_CLASSES, probs)}

    return {"label": label, "probabilities": proba_dict, "decision_scores": None}


def _extract_pos_features(text: str) -> Dict[str, float]:
    """Replicate Exp1.ipynb POS feature extraction (TweetTokenizer + nltk.pos_tag)."""
    from nltk import pos_tag
    from nltk.tokenize import TweetTokenizer

    tokens = TweetTokenizer().tokenize(str(text))
    tagged = pos_tag(tokens)

    features: Dict[str, float] = {}
    for _, tag in tagged:
        key = "POS_" + tag
        features[key] = features.get(key, 0.0) + 1.0

    total = max(len(tagged), 1)
    return {k: v / total for k, v in features.items()}


def _resolve_label_and_probs(model: Any, X: Any) -> Dict[str, Any]:
    pred_idx = model.predict(X)[0]
    if hasattr(model, "classes_"):
        label = model.classes_[pred_idx] if isinstance(pred_idx, (int, np.integer)) else pred_idx
    else:
        label = pred_idx

    proba_dict = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        classes = model.classes_ if hasattr(model, "classes_") else LABEL_CLASSES
        proba_dict = {str(cls): float(p) for cls, p in zip(classes, probs)}

    return {"label": str(label), "probabilities": proba_dict, "decision_scores": None}


def predict_pos_tfidf_only(text: str, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    text = _validate_text(text)
    X = artifacts["tfidf"].transform([text])
    return _resolve_label_and_probs(artifacts["model"], X)


def predict_pos_tfidf_plus_pos(text: str, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    from scipy.sparse import hstack

    text = _validate_text(text)
    X_tfidf = artifacts["tfidf"].transform([text])
    X_pos = artifacts["dict_vectorizer"].transform([_extract_pos_features(text)])
    X_combined = hstack([X_tfidf, X_pos]).tocsr()
    return _resolve_label_and_probs(artifacts["model"], X_combined)


def run_inference(model_name: str, text: str, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    mtype = artifacts["type"]
    if mtype == "sklearn":
        return predict_sklearn(text, artifacts)
    if mtype == "sklearn_svm":
        return predict_svm(text, artifacts)
    if mtype == "keras":
        return predict_keras(text, artifacts)
    if mtype == "sklearn_pos":
        if "dict_vectorizer" in artifacts:
            return predict_pos_tfidf_plus_pos(text, artifacts)
        return predict_pos_tfidf_only(text, artifacts)
    raise ValueError(f"Unknown model type: {mtype}")
