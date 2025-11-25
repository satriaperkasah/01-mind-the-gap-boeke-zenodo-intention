#!/usr/bin/env python
# coding: utf-8

"""
intention_prediction_zenodo_6cls.py

BiLSTM intention prediction on the Zenodo cyclist dataset (TH Aschaffenburg).

Uses pre-prepared NPZ files (created by input_preparation_zenodo.py):

    ../data/zenodo_train_6cls.npz
    ../data/zenodo_val_6cls.npz

6 intention classes:
    0: move
    1: start
    2: stop
    3: wait
    4: tl  (turn left)
    5: tr  (turn right)
"""

import numpy as np
from pathlib import Path

import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dropout, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------

LABELS = ["move", "start", "stop", "wait", "tl", "tr"]
NUM_CLASSES = len(LABELS)
SEED = 42

# -------------------------------------------------------------------
# DATA LOADING
# -------------------------------------------------------------------

def load_npz_splits():
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    data_dir = project_root / "data"

    train_path = data_dir / "zenodo_train_6cls.npz"
    val_path   = data_dir / "zenodo_val_6cls.npz"

    if not train_path.is_file():
        raise FileNotFoundError(f"Missing {train_path}")
    if not val_path.is_file():
        raise FileNotFoundError(f"Missing {val_path}")

    train = np.load(train_path)
    val   = np.load(val_path)

    X_train, y_train = train["X"], train["y"]
    X_val,   y_val   = val["X"],   val["y"]

    print("[INFO] X_train:", X_train.shape, "y_train:", y_train.shape)
    print("[INFO] X_val:  ", X_val.shape,   "y_val:  ",   y_val.shape)

    # quick class count print
    for name, y_split, split_name in [(X_train, y_train, "TRAIN"), (X_val, y_val, "VAL")]:
        uniq, cnts = np.unique(y_split, return_counts=True)
        cc = {LABELS[int(k)]: int(v) for k, v in zip(uniq, cnts)}
        print(f"[INFO] {split_name} class_counts:", cc)

    return X_train, y_train, X_val, y_val


# -------------------------------------------------------------------
# MODEL
# -------------------------------------------------------------------

def build_model(input_shape):
    """
    BiLSTM similar to the original intention_prediction.ipynb:

    - BiLSTM(128, return_sequences=True) + Dropout(0.2)
    - BiLSTM(256) + Dropout(0.2)
    - Dense(NUM_CLASSES, softmax)
    """
    model = Sequential([
        Input(shape=input_shape),  # (T, F) -> (25, 39)
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.2),
        Bidirectional(LSTM(256)),
        Dropout(0.2),
        Dense(NUM_CLASSES, activation="softmax"),
    ])

    loss = tf.keras.losses.CategoricalCrossentropy(from_logits=False)
    opt = Adam(clipvalue=1.0)

    model.compile(
        optimizer=opt,
        loss=loss,
        metrics=["accuracy"],
    )
    return model


# -------------------------------------------------------------------
# TRAIN / EVAL
# -------------------------------------------------------------------

def main():
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    X_train, y_train, X_val, y_val = load_npz_splits()

    # convert labels to one-hot for CategoricalCrossentropy
    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=NUM_CLASSES)
    y_val_oh   = tf.keras.utils.to_categorical(y_val,   num_classes=NUM_CLASSES)

    # class weights for imbalance
    classes = np.unique(y_train)
    class_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    class_weights = dict(zip(classes, class_weights_arr))
    print("[INFO] class_weights:", class_weights)

    T = X_train.shape[1]
    F = X_train.shape[2]
    print(f"[INFO] input shape for model: (T={T}, F={F})")

    model = build_model(input_shape=(T, F))

    early = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )
    lr_sched = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
    )

    print("[INFO] starting training...")
    history = model.fit(
        X_train,
        y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=100,
        batch_size=256,
        class_weight=class_weights,
        callbacks=[early, lr_sched],
        verbose=1,
    )

    # ------------------ Evaluation on validation ------------------
    print("[INFO] evaluating on validation set...")
    preds = model.predict(X_val, verbose=0)
    y_pred = np.argmax(preds, axis=1)

    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_val, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_val, y_pred)

    print("[RESULTS] Validation metrics:")
    print("  Accuracy :", acc)
    print("  Precision:", prec)
    print("  Recall   :", rec)
    print("  F1       :", f1)
    print("  Confusion matrix (rows=true, cols=pred):")
    print(cm)

    # ------------------ Save model + history ------------------
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    models_dir = script_dir / "models"
    results_dir = script_dir / "results"

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "zenodo_bilstm_6cls.keras"
    hist_path = results_dir / "history_zenodo_bilstm_6cls.npy"

    model.save(model_path)
    np.save(hist_path, history.history)

    print(f"[INFO] saved model to {model_path}")
    print(f"[INFO] saved training history to {hist_path}")
    print("[DONE]")


if __name__ == "__main__":
    main()
