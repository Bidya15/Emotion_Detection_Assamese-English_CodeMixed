"""
utils/inference.py
Exact reproduction of each training-time inference pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

# Label order must match training-time LabelEncoder.fit_transform
LABEL_CLASSES = [
    "anger", "anticipation", "disgust", "fear",
    "joy", "neutral", "sadness", "surprise", "trust",
]


def _validate_text(text: str) -> str:
    """Strip whitespace, handle empty input."""
    text = text.strip()
    if not text:
        raise ValueError("Input text is empty.")
    return text


# ── sklearn TF-IDF models ───────────────────────────────────────────────────

def predict_sklearn(
    text: str,
    artifacts: Dict[str, Any],
) -> Dict:
    """
    Inference for MNB, LR, RF.
    Applies: tfidf.transform → model.predict / predict_proba
    Returns: {"label": str, "probabilities": dict | None}
    """
    text = _validate_text(text)
    tfidf = artifacts["tfidf"]
    model = artifacts["model"]

    X = tfidf.transform([text])
    pred_idx = model.predict(X)[0]
    label = LABEL_CLASSES[pred_idx]

    proba_dict = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        proba_dict = {cls: float(p) for cls, p in zip(LABEL_CLASSES, probs)}

    return {"label": label, "probabilities": proba_dict, "decision_scores": None}


# ── SVM / LinearSVC (no predict_proba) ─────────────────────────────────────

def predict_svm(
    text: str,
    artifacts: Dict[str, Any],
) -> Dict:
    """
    Inference for LinearSVC.
    Returns decision_function scores — these are NOT probabilities.
    """
    text = _validate_text(text)
    tfidf = artifacts["tfidf"]
    model = artifacts["model"]

    X = tfidf.transform([text])
    pred_idx = model.predict(X)[0]
    label = LABEL_CLASSES[pred_idx]

    decision = model.decision_function(X)[0]  # shape: (n_classes,)
    decision_dict = {cls: float(s) for cls, s in zip(LABEL_CLASSES, decision)}

    return {"label": label, "probabilities": None, "decision_scores": decision_dict}


# ── Keras sequence models (RNN, LSTM, BiLSTM) ───────────────────────────────

def predict_keras(
    text: str,
    artifacts: Dict[str, Any],
) -> Dict:
    """
    Inference for RNN / LSTM / BiLSTM.
    Applies: tokenizer.texts_to_sequences → pad_sequences → model.predict → argmax
    """
    # pyrefly: ignore[missing-import]
    from tensorflow.keras.preprocessing.sequence import pad_sequences  # noqa: PLC0415

    text = _validate_text(text)
    tokenizer = artifacts["tokenizer"]
    model = artifacts["model"]
    seq_params = artifacts["config"]["sequence_params"]

    max_length = seq_params["max_length"]
    padding = seq_params.get("padding", "post")
    truncating = seq_params.get("truncating", "post")

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_length, padding=padding, truncating=truncating)

    preds = model.predict(padded, verbose=0)  # shape: (1, 9)
    probs = preds[0]
    pred_idx = int(np.argmax(probs))
    label = LABEL_CLASSES[pred_idx]
    proba_dict = {cls: float(p) for cls, p in zip(LABEL_CLASSES, probs)}

    return {"label": label, "probabilities": proba_dict, "decision_scores": None}


# ── POS-feature experiment (TF-IDF only and TF-IDF + POS) ──────────────────

def _ensure_nltk_pos_tagger() -> None:
    """Download NLTK POS tagger data if missing (needed on fresh cloud containers)."""
    import nltk  # noqa: PLC0415

    for resource, package in [
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


def _extract_pos_features(text: str) -> Dict[str, float]:
    """
    Exact replica of Exp1.ipynb extract_pos_features().
    Uses TweetTokenizer + nltk.pos_tag + normalized POS counts.
    """
    from nltk.tokenize import TweetTokenizer  # noqa: PLC0415
    from nltk import pos_tag  # noqa: PLC0415

    _ensure_nltk_pos_tagger()
    tokenizer = TweetTokenizer()
    tokens = tokenizer.tokenize(str(text))
    tagged = pos_tag(tokens)  # English averaged perceptron tagger

    features: Dict[str, float] = {}
    for _, tag in tagged:
        key = "POS_" + tag
        features[key] = features.get(key, 0) + 1

    total = max(len(tagged), 1)
    return {k: v / total for k, v in features.items()}


def predict_pos_tfidf_only(
    text: str,
    artifacts: Dict[str, Any],
) -> Dict:
    """TF-IDF only arm of the POS experiment."""
    text = _validate_text(text)
    tfidf = artifacts["tfidf"]
    model = artifacts["model"]

    X = tfidf.transform([text])
    pred_idx = model.predict(X)[0]

    # Model was trained with raw string labels — resolve via classes_
    if hasattr(model, "classes_"):
        label = model.classes_[pred_idx] if isinstance(pred_idx, (int, np.integer)) else pred_idx
    else:
        label = pred_idx

    proba_dict = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        classes = model.classes_ if hasattr(model, "classes_") else LABEL_CLASSES
        proba_dict = {cls: float(p) for cls, p in zip(classes, probs)}

    return {"label": str(label), "probabilities": proba_dict, "decision_scores": None}


def predict_pos_tfidf_plus_pos(
    text: str,
    artifacts: Dict[str, Any],
) -> Dict:
    """
    TF-IDF + POS arm of the POS experiment.
    Exactly replicates Exp1.ipynb: hstack([tfidf, dict_vectorizer.transform(pos)])
    """
    from scipy.sparse import hstack  # noqa: PLC0415

    text = _validate_text(text)
    tfidf = artifacts["tfidf"]
    dv = artifacts["dict_vectorizer"]
    model = artifacts["model"]

    X_tfidf = tfidf.transform([text])
    pos_dict = _extract_pos_features(text)
    X_pos = dv.transform([pos_dict])

    X_combined = hstack([X_tfidf, X_pos]).tocsr()
    pred_idx = model.predict(X_combined)[0]

    if hasattr(model, "classes_"):
        label = model.classes_[pred_idx] if isinstance(pred_idx, (int, np.integer)) else pred_idx
    else:
        label = pred_idx

    proba_dict = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_combined)[0]
        classes = model.classes_ if hasattr(model, "classes_") else LABEL_CLASSES
        proba_dict = {cls: float(p) for cls, p in zip(classes, probs)}

    return {"label": str(label), "probabilities": proba_dict, "decision_scores": None}


# ── Dispatch router ─────────────────────────────────────────────────────────

def run_inference(
    model_name: str,
    text: str,
    artifacts: Dict[str, Any],
) -> Dict:
    """Route to the correct inference function based on model type."""
    mtype = artifacts["type"]

    if mtype == "sklearn":
        return predict_sklearn(text, artifacts)
    elif mtype == "sklearn_svm":
        return predict_svm(text, artifacts)
    elif mtype == "keras":
        return predict_keras(text, artifacts)
    elif mtype == "sklearn_pos":
        # distinguish by checking if dict_vectorizer is present
        if "dict_vectorizer" in artifacts:
            return predict_pos_tfidf_plus_pos(text, artifacts)
        else:
            return predict_pos_tfidf_only(text, artifacts)
    else:
        raise ValueError(f"Unknown model type: {mtype}")