"""Train and export classical ML and POS-experiment artifacts for the dashboard."""

import os
import pickle
from pathlib import Path

import nltk
from nltk import pos_tag
from nltk.tokenize import TweetTokenizer
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "Data"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
POS_EXP_DIR = SAVED_MODELS_DIR / "pos_exp"

os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
os.makedirs(POS_EXP_DIR, exist_ok=True)

LABEL_CLASSES = [
    "anger", "anticipation", "disgust", "fear",
    "joy", "neutral", "sadness", "surprise", "trust",
]
label_encoder = LabelEncoder()
label_encoder.fit(LABEL_CLASSES)


def save_pickle(obj, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def extract_pos_features(text: str, tokenizer: TweetTokenizer) -> dict:
    tokens = tokenizer.tokenize(str(text))
    tagged = pos_tag(tokens)
    feats = {}
    for _, tag in tagged:
        key = "POS_" + tag
        feats[key] = feats.get(key, 0) + 1
    total = max(len(tagged), 1)
    return {k: v / total for k, v in feats.items()}


def train_original_models() -> None:
    print("Training sklearn models on Original dataset...")
    df = pd.read_csv(DATA_DIR / "Assamese_Emotion_Detection.csv")
    df = df[df["emotion"].isin(LABEL_CLASSES)].dropna(subset=["sentence", "emotion"])
    df = df.drop_duplicates(subset=["sentence", "emotion"]).reset_index(drop=True)

    X = df["sentence"].astype(str)
    y = label_encoder.transform(df["emotion"].astype(str))

    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    X_tfidf = tfidf.fit_transform(X)
    save_pickle(tfidf, SAVED_MODELS_DIR / "tfidf_original.pkl")

    mnb = MultinomialNB()
    mnb.fit(X_tfidf, y)
    save_pickle(mnb, SAVED_MODELS_DIR / "mnb_original.pkl")

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_tfidf, y)
    save_pickle(lr, SAVED_MODELS_DIR / "lr_original.pkl")

    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_tfidf, y)
    save_pickle(rf, SAVED_MODELS_DIR / "rf_original.pkl")

    tfidf_svm = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, analyzer="word")
    X_svm = tfidf_svm.fit_transform(X)
    save_pickle(tfidf_svm, SAVED_MODELS_DIR / "tfidf_svm_original.pkl")

    svm = LinearSVC(class_weight="balanced", random_state=42)
    svm.fit(X_svm, y)
    save_pickle(svm, SAVED_MODELS_DIR / "svm_original.pkl")


def train_cleaned_models() -> None:
    print("Training sklearn models on Cleaned dataset...")
    df_corr = pd.read_csv(DATA_DIR / "assamese_corrected_dataset.csv")
    df_corr = df_corr[df_corr["emotion"].isin(LABEL_CLASSES)].dropna(subset=["corrected_sentences", "emotion"])
    df_corr = df_corr.drop_duplicates(subset=["corrected_sentences", "emotion"]).reset_index(drop=True)

    X_corr = df_corr["corrected_sentences"].astype(str)
    y_corr = label_encoder.transform(df_corr["emotion"].astype(str))

    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    X_tfidf = tfidf.fit_transform(X_corr)
    save_pickle(tfidf, SAVED_MODELS_DIR / "tfidf_cleaned.pkl")

    mnb = MultinomialNB()
    mnb.fit(X_tfidf, y_corr)
    save_pickle(mnb, SAVED_MODELS_DIR / "mnb_cleaned.pkl")

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_tfidf, y_corr)
    save_pickle(lr, SAVED_MODELS_DIR / "lr_cleaned.pkl")

    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_tfidf, y_corr)
    save_pickle(rf, SAVED_MODELS_DIR / "rf_cleaned.pkl")

    # SVM uses cleaned_sentence from assamese_cleaned_only.csv to match model_registry.json
    df_clean = pd.read_csv(DATA_DIR / "assamese_cleaned_only.csv")
    df_clean = df_clean[df_clean["emotion"].isin(LABEL_CLASSES)].dropna(subset=["cleaned_sentence", "emotion"])
    df_clean = df_clean.drop_duplicates(subset=["cleaned_sentence", "emotion"]).reset_index(drop=True)

    X_svm_text = df_clean["cleaned_sentence"].astype(str)
    y_svm = label_encoder.transform(df_clean["emotion"].astype(str))

    tfidf_svm = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, analyzer="word")
    X_svm = tfidf_svm.fit_transform(X_svm_text)
    save_pickle(tfidf_svm, SAVED_MODELS_DIR / "tfidf_svm_cleaned.pkl")

    svm = LinearSVC(class_weight="balanced", random_state=42)
    svm.fit(X_svm, y_svm)
    save_pickle(svm, SAVED_MODELS_DIR / "svm_cleaned.pkl")


def train_pos_models() -> None:
    print("Training POS experiment models...")
    df_pos = pd.read_csv(DATA_DIR / "assamese_corrected_dataset.csv")
    df_pos = df_pos[["sentence", "emotion"]].dropna().copy()
    df_pos = df_pos[df_pos["emotion"].isin(LABEL_CLASSES)]

    X_pos = df_pos["sentence"].astype(str)
    y_pos = df_pos["emotion"].astype(str)

    tfidf_pos = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), max_features=10000)
    X_pos_tfidf = tfidf_pos.fit_transform(X_pos)

    lr_tfidf_only = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr_tfidf_only.fit(X_pos_tfidf, y_pos)

    tokenizer = TweetTokenizer()
    pos_dicts = [extract_pos_features(t, tokenizer) for t in X_pos]
    pos_dict_vec = DictVectorizer()
    X_pos_features = pos_dict_vec.fit_transform(pos_dicts)
    X_pos_combined = hstack([X_pos_tfidf, X_pos_features]).tocsr()

    lr_tfidf_pos = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr_tfidf_pos.fit(X_pos_combined, y_pos)

    save_pickle(tfidf_pos, POS_EXP_DIR / "tfidf_pos_exp.pkl")
    save_pickle(pos_dict_vec, POS_EXP_DIR / "pos_dict_vectorizer.pkl")
    save_pickle(lr_tfidf_only, POS_EXP_DIR / "lr_tfidf_only.pkl")
    save_pickle(lr_tfidf_pos, POS_EXP_DIR / "lr_tfidf_pos.pkl")


if __name__ == "__main__":
    train_original_models()
    train_cleaned_models()
    train_pos_models()
    print("Done. Sklearn and POS artifacts saved.")
