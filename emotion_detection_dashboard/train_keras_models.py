import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Suppress TF logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "Data"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"

os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

LABEL_CLASSES = ["anger", "anticipation", "disgust", "fear", "joy", "neutral", "sadness", "surprise", "trust"]
label_encoder = LabelEncoder()
label_encoder.fit(LABEL_CLASSES)

MAX_LEN = 100

# ══════════════════════════════════════════════════════════
# 1. ORIGINAL DATASET DEEP LEARNING MODELS
# ══════════════════════════════════════════════════════════
print("--- 1. Training Keras models on Original Dataset ---")
df_orig = pd.read_csv(DATA_DIR / "Assamese_Emotion_Detection.csv")
X_orig = df_orig["sentence"].fillna("").astype(str).values
y_orig = df_orig["emotion"].astype(str).values
y_orig_enc = label_encoder.transform(y_orig)

# 1.1 RNN Tokenizer (num_words=20000)
tok_rnn_orig = Tokenizer(num_words=20000, oov_token="<OOV>", filters="")
tok_rnn_orig.fit_on_texts(X_orig)
with open(SAVED_MODELS_DIR / "tokenizer_rnn_original.json", "w", encoding="utf-8") as f:
    f.write(tok_rnn_orig.to_json())

X_orig_rnn_pad = pad_sequences(tok_rnn_orig.texts_to_sequences(X_orig), maxlen=MAX_LEN, padding="post")

print("Training SimpleRNN (Original)...")
rnn_orig = Sequential([
    Embedding(input_dim=min(20000, len(tok_rnn_orig.word_index) + 1), output_dim=128),
    SimpleRNN(64),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(9, activation="softmax")
])
rnn_orig.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
rnn_orig.fit(X_orig_rnn_pad, y_orig_enc, epochs=2, batch_size=128, verbose=1)
rnn_orig.save(SAVED_MODELS_DIR / "rnn_original.keras")

# 1.2 LSTM & BiLSTM Tokenizer (num_words=2000)
tok_lstm_orig = Tokenizer(num_words=2000, oov_token="<OOV>", filters="")
tok_lstm_orig.fit_on_texts(X_orig)
with open(SAVED_MODELS_DIR / "tokenizer_lstm_original.json", "w", encoding="utf-8") as f:
    f.write(tok_lstm_orig.to_json())

X_orig_lstm_pad = pad_sequences(tok_lstm_orig.texts_to_sequences(X_orig), maxlen=MAX_LEN, padding="post")
vocab_lstm_orig = min(2000, len(tok_lstm_orig.word_index) + 1)

print("Training LSTM (Original)...")
lstm_orig = Sequential([
    Embedding(input_dim=vocab_lstm_orig, output_dim=128),
    LSTM(64),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(9, activation="softmax")
])
lstm_orig.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
lstm_orig.fit(X_orig_lstm_pad, y_orig_enc, epochs=2, batch_size=128, verbose=1)
lstm_orig.save(SAVED_MODELS_DIR / "lstm_original.keras")

print("Training BiLSTM (Original)...")
bilstm_orig = Sequential([
    Embedding(input_dim=vocab_lstm_orig, output_dim=128),
    Bidirectional(LSTM(64)),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(9, activation="softmax")
])
bilstm_orig.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
bilstm_orig.fit(X_orig_lstm_pad, y_orig_enc, epochs=2, batch_size=128, verbose=1)
bilstm_orig.save(SAVED_MODELS_DIR / "bilstm_original.keras")


# ══════════════════════════════════════════════════════════
# 2. CLEANED DATASET DEEP LEARNING MODELS
# ══════════════════════════════════════════════════════════
print("\n--- 2. Training Keras models on Cleaned Dataset ---")
df_corr = pd.read_csv(DATA_DIR / "assamese_corrected_dataset.csv")
df_corr = df_corr[df_corr["emotion"].isin(LABEL_CLASSES)].dropna(subset=["corrected_sentences", "emotion"])
X_clean = df_corr["corrected_sentences"].astype(str).values
y_clean = df_corr["emotion"].astype(str).values
y_clean_enc = label_encoder.transform(y_clean)

# 2.1 Cleaned RNN
tok_rnn_clean = Tokenizer(num_words=20000, oov_token="<OOV>", filters="")
tok_rnn_clean.fit_on_texts(X_clean)
with open(SAVED_MODELS_DIR / "tokenizer_rnn_cleaned.json", "w", encoding="utf-8") as f:
    f.write(tok_rnn_clean.to_json())

X_clean_rnn_pad = pad_sequences(tok_rnn_clean.texts_to_sequences(X_clean), maxlen=MAX_LEN, padding="post")

print("Training SimpleRNN (Cleaned)...")
rnn_clean = Sequential([
    Embedding(input_dim=min(20000, len(tok_rnn_clean.word_index) + 1), output_dim=128),
    SimpleRNN(64),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(9, activation="softmax")
])
rnn_clean.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
rnn_clean.fit(X_clean_rnn_pad, y_clean_enc, epochs=2, batch_size=128, verbose=1)
rnn_clean.save(SAVED_MODELS_DIR / "rnn_cleaned.keras")

# 2.2 Cleaned LSTM & BiLSTM
tok_lstm_clean = Tokenizer(num_words=2000, oov_token="<OOV>", filters="")
tok_lstm_clean.fit_on_texts(X_clean)
with open(SAVED_MODELS_DIR / "tokenizer_lstm_cleaned.json", "w", encoding="utf-8") as f:
    f.write(tok_lstm_clean.to_json())

X_clean_lstm_pad = pad_sequences(tok_lstm_clean.texts_to_sequences(X_clean), maxlen=MAX_LEN, padding="post")
vocab_lstm_clean = min(2000, len(tok_lstm_clean.word_index) + 1)

print("Training LSTM (Cleaned)...")
lstm_clean = Sequential([
    Embedding(input_dim=vocab_lstm_clean, output_dim=128),
    LSTM(64),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(9, activation="softmax")
])
lstm_clean.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
lstm_clean.fit(X_clean_lstm_pad, y_clean_enc, epochs=2, batch_size=128, verbose=1)
lstm_clean.save(SAVED_MODELS_DIR / "lstm_cleaned.keras")

print("Training BiLSTM (Cleaned)...")
bilstm_clean = Sequential([
    Embedding(input_dim=vocab_lstm_clean, output_dim=128),
    Bidirectional(LSTM(64)),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(9, activation="softmax")
])
bilstm_clean.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
bilstm_clean.fit(X_clean_lstm_pad, y_clean_enc, epochs=2, batch_size=128, verbose=1)
bilstm_clean.save(SAVED_MODELS_DIR / "bilstm_cleaned.keras")

print("\n--- All Keras models trained and saved successfully! ---")