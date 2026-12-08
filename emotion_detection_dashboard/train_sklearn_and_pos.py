import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction import DictVectorizer
from scipy.sparse import hstack

import nltk
from nltk import pos_tag
from nltk.tokenize import TweetTokenizer

# Ensure NLTK data is downloaded
nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "Data"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
POS_EXP_DIR = SAVED_MODELS_DIR / "pos_exp"

os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
os.makedirs(POS_EXP_DIR, exist_ok=True)
# Also create pos_experiment directory as alias
os.makedirs(SAVED_MODELS_DIR / "pos_experiment", exist_ok=True)

LABEL_CLASSES = ["anger", "anticipation", "disgust", "fear", "joy", "neutral", "sadness", "surprise", "trust"]
label_encoder = LabelEncoder()
label_encoder.fit(LABEL_CLASSES)

print("--- 1. Training Sklearn Models on Original Dataset ---")
df_orig = pd.read_csv(DATA_DIR / "Assamese_Emotion_Detection.csv")
X_orig = df_orig["sentence"].fillna("").astype(str)
y_orig = df_orig["emotion"].astype(str)
y_orig_enc = label_encoder.transform(y_orig)

# Fit TF-IDF for MNB, LR, RF (max_features=20000, ngram_range=(1,2), sublinear_tf=True)
print("Fitting tfidf_original...")
tfidf_orig = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
X_orig_tfidf = tfidf_orig.fit_transform(X_orig)

with open(SAVED_MODELS_DIR / "tfidf_original.pkl", "wb") as f:
    pickle.dump(tfidf_orig, f)

print("Training MNB (Original)...")
mnb_orig = MultinomialNB()
mnb_orig.fit(X_orig_tfidf, y_orig_enc)
with open(SAVED_MODELS_DIR / "mnb_original.pkl", "wb") as f:
    pickle.dump(mnb_orig, f)

print("Training LR (Original)...")
lr_orig = LogisticRegression(max_iter=1000, random_state=42)
lr_orig.fit(X_orig_tfidf, y_orig_enc)
with open(SAVED_MODELS_DIR / "lr_original.pkl", "wb") as f:
    pickle.dump(lr_orig, f)

print("Training RF (Original)...")
rf_orig = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_orig.fit(X_orig_tfidf, y_orig_enc)
with open(SAVED_MODELS_DIR / "rf_original.pkl", "wb") as f:
    pickle.dump(rf_orig, f)

# Fit TF-IDF for SVM (max_features=30000, analyzer='word')
print("Fitting tfidf_svm_original...")
tfidf_svm_orig = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, analyzer="word")
X_orig_svm = tfidf_svm_orig.fit_transform(X_orig)
with open(SAVED_MODELS_DIR / "tfidf_svm_original.pkl", "wb") as f:
    pickle.dump(tfidf_svm_orig, f)

print("Training SVM (Original)...")
svm_orig = LinearSVC(random_state=42)
svm_orig.fit(X_orig_svm, y_orig_enc)
with open(SAVED_MODELS_DIR / "svm_original.pkl", "wb") as f:
    pickle.dump(svm_orig, f)


print("\n--- 2. Training Sklearn Models on Cleaned Dataset ---")
df_corr = pd.read_csv(DATA_DIR / "assamese_corrected_dataset.csv")
# Filter valid emotions matching classes
df_corr = df_corr[df_corr["emotion"].isin(LABEL_CLASSES)].dropna(subset=["corrected_sentences", "emotion"])
X_clean = df_corr["corrected_sentences"].astype(str)
y_clean = df_corr["emotion"].astype(str)
y_clean_enc = label_encoder.transform(y_clean)

print("Fitting tfidf_cleaned...")
tfidf_clean = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
X_clean_tfidf = tfidf_clean.fit_transform(X_clean)
with open(SAVED_MODELS_DIR / "tfidf_cleaned.pkl", "wb") as f:
    pickle.dump(tfidf_clean, f)

print("Training MNB (Cleaned)...")
mnb_clean = MultinomialNB()
mnb_clean.fit(X_clean_tfidf, y_clean_enc)
with open(SAVED_MODELS_DIR / "mnb_clean.pkl", "wb") as f:
    pickle.dump(mnb_clean, f)
# also save as mnb_cleaned.pkl
with open(SAVED_MODELS_DIR / "mnb_cleaned.pkl", "wb") as f:
    pickle.dump(mnb_clean, f)

print("Training LR (Cleaned)...")
lr_clean = LogisticRegression(max_iter=1000, random_state=42)
lr_clean.fit(X_clean_tfidf, y_clean_enc)
with open(SAVED_MODELS_DIR / "lr_cleaned.pkl", "wb") as f:
    pickle.dump(lr_clean, f)

print("Training RF (Cleaned)...")
rf_clean = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_clean.fit(X_clean_tfidf, y_clean_enc)
with open(SAVED_MODELS_DIR / "rf_cleaned.pkl", "wb") as f:
    pickle.dump(rf_clean, f)

print("Fitting tfidf_svm_cleaned...")
# SVM uses cleaned_sentence or corrected_sentences
tfidf_svm_clean = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, analyzer="word")
X_clean_svm = tfidf_svm_clean.fit_transform(X_clean)
with open(SAVED_MODELS_DIR / "tfidf_svm_cleaned.pkl", "wb") as f:
    pickle.dump(tfidf_svm_clean, f)

print("Training SVM (Cleaned)...")
svm_clean = LinearSVC(random_state=42)
svm_clean.fit(X_clean_svm, y_clean_enc)
with open(SAVED_MODELS_DIR / "svm_cleaned.pkl", "wb") as f:
    pickle.dump(svm_clean, f)


print("\n--- 3. Training POS Experiment Models ---")
# Exp1.ipynb used df[['sentence', 'emotion']] from assamese_corrected_dataset.csv
df_pos = pd.read_csv(DATA_DIR / "assamese_corrected_dataset.csv")
df_pos = df_pos[["sentence", "emotion"]].dropna().copy()
df_pos = df_pos[df_pos["emotion"].isin(LABEL_CLASSES)]
X_pos = df_pos["sentence"].astype(str)
y_pos = df_pos["emotion"].astype(str)

print("Fitting POS TF-IDF...")
tfidf_pos = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), max_features=10000)
X_pos_tfidf = tfidf_pos.fit_transform(X_pos)

print("Training LR TF-IDF Only...")
lr_tfidf_only = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
lr_tfidf_only.fit(X_pos_tfidf, y_pos)

print("Extracting POS features...")
tokenizer = TweetTokenizer()
def extract_pos(text):
    tokens = tokenizer.tokenize(str(text))
    tagged = pos_tag(tokens)
    feats = {}
    for _, tag in tagged:
        k = "POS_" + tag
        feats[k] = feats.get(k, 0) + 1
    total = max(len(tagged), 1)
    return {k: v / total for k, v in feats.items()}

pos_dicts = [extract_pos(t) for t in X_pos]
pos_dict_vec = DictVectorizer()
X_pos_features = pos_dict_vec.fit_transform(pos_dicts)
X_pos_combined = hstack([X_pos_tfidf, X_pos_features]).tocsr()

print("Training LR TF-IDF + POS...")
lr_tfidf_pos = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
lr_tfidf_pos.fit(X_pos_combined, y_pos)

# Save POS artifacts to both saved_models/pos_exp and saved_models/pos_experiment
for target_dir in [POS_EXP_DIR, SAVED_MODELS_DIR / "pos_experiment"]:
    with open(target_dir / "tfidf_pos_exp.pkl", "wb") as f:
        pickle.dump(tfidf_pos, f)
    with open(target_dir / "pos_dict_vectorizer.pkl", "wb") as f:
        pickle.dump(pos_dict_vec, f)
    with open(target_dir / "lr_tfidf_only.pkl", "wb") as f:
        pickle.dump(lr_tfidf_only, f)
    with open(target_dir / "lr_tfidf_pos.pkl", "wb") as f:
        pickle.dump(lr_tfidf_pos, f)

print("\n--- Sklearn and POS experiment artifacts successfully created! ---")