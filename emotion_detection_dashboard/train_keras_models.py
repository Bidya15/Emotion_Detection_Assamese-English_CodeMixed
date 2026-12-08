"""Train and export Keras sequence models (SimpleRNN, LSTM, BiLSTM) for the dashboard."""

import os
import random
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM, SimpleRNN
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "Data"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

LABEL_CLASSES = [
    "anger", "anticipation", "disgust", "fear",
    "joy", "neutral", "sadness", "surprise", "trust",
]
label_encoder = LabelEncoder()
label_encoder.fit(LABEL_CLASSES)

MAX_LEN = 100
MAX_WORDS = 15000
BATCH_SIZE = 64
EPOCHS = 12


def build_sequence_model(arch: str, vocab_size: int) -> Sequential:
    if arch == "rnn":
        rec_layer = SimpleRNN(64)
    elif arch == "lstm":
        rec_layer = LSTM(64)
    elif arch == "bilstm":
        rec_layer = Bidirectional(LSTM(64))
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=128, mask_zero=True),
        rec_layer,
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(len(LABEL_CLASSES), activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_suite(dataset_tag: str, texts: np.ndarray, y_enc: np.ndarray, use_class_weights: bool) -> None:
    X_tr, X_val, y_tr, y_val = train_test_split(
        texts, y_enc, test_size=0.12, random_state=SEED, stratify=y_enc
    )

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>", filters="")
    tokenizer.fit_on_texts(X_tr)

    X_tr_pad = pad_sequences(tokenizer.texts_to_sequences(X_tr), maxlen=MAX_LEN, padding="post", truncating="post")
    X_val_pad = pad_sequences(tokenizer.texts_to_sequences(X_val), maxlen=MAX_LEN, padding="post", truncating="post")
    vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)

    for tok_name in [f"tokenizer_rnn_{dataset_tag}.json", f"tokenizer_lstm_{dataset_tag}.json"]:
        with open(SAVED_MODELS_DIR / tok_name, "w", encoding="utf-8") as f:
            f.write(tokenizer.to_json())

    class_weight = None
    if use_class_weights:
        weights = compute_class_weight(class_weight="balanced", classes=np.arange(len(LABEL_CLASSES)), y=y_tr)
        class_weight = dict(enumerate(weights))

    for arch in ["rnn", "lstm", "bilstm"]:
        print(f"Training {arch.upper()} ({dataset_tag})...")
        model = build_sequence_model(arch, vocab_size)
        early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
        model.fit(
            X_tr_pad,
            y_tr,
            validation_data=(X_val_pad, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=class_weight,
            callbacks=[early_stop],
            verbose=1,
        )
        model.save(SAVED_MODELS_DIR / f"{arch}_{dataset_tag}.keras")


if __name__ == "__main__":
    df_orig = pd.read_csv(DATA_DIR / "Assamese_Emotion_Detection.csv")
    df_orig = df_orig[df_orig["emotion"].isin(LABEL_CLASSES)].dropna(subset=["sentence", "emotion"])
    df_orig = df_orig.drop_duplicates(subset=["sentence", "emotion"]).reset_index(drop=True)
    train_suite(
        "original",
        df_orig["sentence"].astype(str).values,
        label_encoder.transform(df_orig["emotion"].astype(str).values),
        use_class_weights=False,
    )

    df_clean = pd.read_csv(DATA_DIR / "assamese_corrected_dataset.csv")
    df_clean = df_clean[df_clean["emotion"].isin(LABEL_CLASSES)].dropna(subset=["corrected_sentences", "emotion"])
    df_clean = df_clean.drop_duplicates(subset=["corrected_sentences", "emotion"]).reset_index(drop=True)
    train_suite(
        "cleaned",
        df_clean["corrected_sentences"].astype(str).values,
        label_encoder.transform(df_clean["emotion"].astype(str).values),
        use_class_weights=True,
    )

    print("Done. All Keras models and tokenizers saved.")
