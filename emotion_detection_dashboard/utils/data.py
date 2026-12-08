"""Dataset discovery, profiling, and saved benchmark CSV loaders."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DASHBOARD_ROOT.parent

# Lexicon clues used only as a transparent inspection aid on the Text Features page
PRONOUNS = {
    "moi", "mor", "mur", "mo", "tumi", "tumar", "tomar", "ami", "amar", "he",
    "i", "me", "my", "you", "your", "we", "she", "they", "মই", "মোৰ", "তুমি", "আমি",
}
NEGATIONS = {"nai", "nohoi", "not", "no", "never", "nusunu", "nopara", "নাই", "নহয়"}
INTENSIFIERS = {"bohut", "bisi", "ekdom", "very", "so", "too", "really", "বহুত"}
ADJECTIVES = {
    "bhal", "kharap", "good", "bad", "best", "lovely", "low", "empty", "unacceptable",
    "proud", "excited", "nervous", "alone", "happy", "sad", "angry", "furious",
    "scared", "depressed", "khushi", "dukhi", "খুশী", "দুখী",
}
VERB_SUFFIXES = ("ise", "isu", "ilu", "ilo", "iche", "uwa", "ing", "ed", "lagise", "pailu")
SURFACE_FEATURE_NAMES = [
    "pronoun_ratio",
    "negation_ratio",
    "intensifier_ratio",
    "verb_like_ratio",
    "adjective_ratio",
    "has_exclamation",
    "has_question",
    "assamese_script_ratio",
    "latin_ratio",
    "length_ratio",
]


def find_data_dir() -> Optional[Path]:
    candidates = [
        PROJECT_ROOT / "Data",
        DASHBOARD_ROOT / "Data",
        Path.cwd() / "Data",
        Path.cwd() / "data",
    ]
    return next((d for d in candidates if d.is_dir()), None)


def list_project_csvs(data_dir: Optional[Path]) -> List[Path]:
    if not data_dir:
        return []
    priority = {
        "assamese_cleaned_only.csv": 0,
        "assamese_corrected_dataset.csv": 1,
        "assamese_emotion_detection.csv": 2,
    }
    return sorted(
        data_dir.glob("*.csv"),
        key=lambda p: (priority.get(p.name.lower(), 3), p.name.lower()),
    )


def build_dataset_comparison(data_dir: Optional[Path]) -> Optional[Tuple[pd.DataFrame, int, int, str, str]]:
    if not data_dir:
        return None
    orig_path = data_dir / "Assamese_Emotion_Detection.csv"
    clean_path = data_dir / "assamese_cleaned_only.csv"
    if not (orig_path.exists() and clean_path.exists()):
        return None

    orig_raw = pd.read_csv(orig_path)
    clean_raw = pd.read_csv(clean_path)
    orig_col = next((c for c in ["sentence", "text"] if c in orig_raw.columns), None)
    clean_col = next((c for c in ["cleaned_sentence", "corrected_sentences", "cleaned", "text"] if c in clean_raw.columns), None)
    if not (orig_col and clean_col and "emotion" in orig_raw.columns and "emotion" in clean_raw.columns):
        return None

    orig_valid = orig_raw.dropna(subset=[orig_col, "emotion"])
    clean_valid = clean_raw.dropna(subset=[clean_col, "emotion"])

    orig_counts = orig_valid["emotion"].astype(str).str.strip().str.lower().value_counts()
    clean_counts = clean_valid["emotion"].astype(str).str.strip().str.lower().value_counts()

    labels = sorted(set(orig_counts.index) | set(clean_counts.index))
    table = pd.DataFrame({"Emotion": labels})
    table["Original rows"] = table["Emotion"].map(orig_counts).fillna(0).astype(int)
    table["Cleaned rows"] = table["Emotion"].map(clean_counts).fillna(0).astype(int)
    table["Original share (%)"] = (table["Original rows"] / max(len(orig_valid), 1) * 100).round(1)
    table["Cleaned share (%)"] = (table["Cleaned rows"] / max(len(clean_valid), 1) * 100).round(1)
    table["Row change"] = table["Cleaned rows"] - table["Original rows"]

    return table, len(orig_valid), len(clean_valid), orig_col, clean_col


def extract_surface_clues(text: str, maxlen: int = 30) -> np.ndarray:
    """Compute lightweight lexical and script-mix indicators for inspection."""
    raw = unicodedata.normalize("NFC", str(text))
    cleaned = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", raw.lower())
    cleaned = "".join(c if (unicodedata.category(c)[0] in "LMN" or c.isspace()) else " " for c in cleaned)
    tokens = re.sub(r"\s+", " ", cleaned).strip().split()
    n_toks = max(len(tokens), 1)
    letters = [c for c in raw if c.isalpha()]
    n_letters = max(len(letters), 1)

    return np.array([
        sum(t in PRONOUNS for t in tokens) / n_toks,
        sum(t in NEGATIONS for t in tokens) / n_toks,
        sum(t in INTENSIFIERS for t in tokens) / n_toks,
        sum(len(t) > 3 and t.endswith(VERB_SUFFIXES) for t in tokens) / n_toks,
        sum(t in ADJECTIVES for t in tokens) / n_toks,
        float("!" in raw),
        float("?" in raw),
        sum("\u0980" <= c <= "\u09FF" for c in letters) / n_letters,
        sum(c.isascii() for c in letters) / n_letters,
        min(len(tokens) / maxlen, 1.0),
    ], dtype=float)


def saved_models_for(dataset: str, model_types=None):
    """Return (ready_models, unavailable_models) for a dataset tag."""
    import importlib.util
    from utils.model_loader import artifact_ready, load_registry

    tf_ok = importlib.util.find_spec("tensorflow") is not None
    models = load_registry().get("models", {})
    ready, unavailable = [], []
    for name, cfg in models.items():
        if cfg.get("dataset") != dataset:
            continue
        if model_types and cfg.get("type") not in model_types:
            continue
        if cfg.get("type") == "keras" and not tf_ok:
            unavailable.append((name, "TensorFlow is not installed"))
            continue
        ok, reason = artifact_ready(name)
        if ok:
            ready.append((name, cfg))
        else:
            unavailable.append((name, reason))
    return ready, unavailable


def score_data_from_result(result: Dict) -> Tuple[List[str], List[float], str]:
    scores = result.get("probabilities")
    kind = "probability"
    if scores is None:
        scores = result.get("decision_scores") or {}
        kind = "decision score"
    labels = list(scores.keys())
    values = [float(scores[lbl]) for lbl in labels]
    return labels, values, kind

