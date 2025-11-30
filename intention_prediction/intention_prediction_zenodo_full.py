#!/usr/bin/env python
# coding: utf-8

"""
Full BiLSTM intention prediction on the Zenodo cyclist dataset
(TH Aschaffenburg) using the *entire* dataset (train+val+test zarrs)
and all 6 intention labels:

    0: move
    1: start
    2: stop
    3: wait
    4: tl  (turn left)
    5: tr  (turn right)

Expected structure:
    01-mind-the-gap/
        intention_prediction/
            intention_prediction_zenodo_full.py  <-- this file
        data/
            cyclists/
                training_validation.zarr/
                test.zarr/          (optional but recommended)
"""

import argparse
from pathlib import Path

import numpy as np
import zarr

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# --------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------

LABEL_KEYS = ["move", "start", "stop", "wait", "tl", "tr"]  # 6 classes
NUM_CLASSES = len(LABEL_KEYS)


# --------------------------------------------------------------------
# DATA LOADING
# --------------------------------------------------------------------

def encode_label(ds, idx):
    """
    Map move/start/stop/wait/tl/tr flags to class 0..5.

    If no label is active -> return None (skip sample).
    If multiple are active (should not happen often) -> use argmax.
    """
    flags = np.array([bool(ds[k][idx]) for k in LABEL_KEYS], dtype=np.int32)
    if flags.sum() == 0:
        return None
    return int(flags.argmax())  # 0..5


def extract_from_zarr(ds, max_samples=None, seed=0):
    """
    Extract X, y from a single zarr dataset.

    X: (N, T, F)   float32
       - If pre_trajectories_and_poses is (N, T, 13, 3), we flatten to F=39.
       - If it's already (N, T, F), we just cast to float32.
    y: (N,)         int64     in {0..5}
    """
    pre = ds["pre_trajectories_and_poses"]  # (N, T, ...)
    N = pre.shape[0]
    print(f"[DEBUG] pre_trajectories_and_poses shape: {pre.shape} (N={N})")

    idxs = np.arange(N)

    # Optional local subsampling for this zarr (we keep this off by default: max_samples=None)
    if max_samples is not None and max_samples < N:
        rng = np.random.default_rng(seed)
        idxs = rng.choice(idxs, size=max_samples, replace=False)
        print(f"[DEBUG] Local subsampling to {len(idxs)} samples in extract_from_zarr")

    X_list, y_list = [], []

    for cnt, i in enumerate(idxs, start=1):
        c = encode_label(ds, i)
        if c is None:
            continue

        past = pre[i]  # could be (T, 13, 3) or (T, F)

        if past.ndim == 3:
            T, J, C = past.shape
            past_flat = past.reshape(T, J * C).astype(np.float32)  # (T, 39)
        elif past.ndim == 2:
            past_flat = past.astype(np.float32)                    # (T, F)
        else:
            raise RuntimeError(
                f"Unexpected pre_trajectories_and_poses shape for sample {i}: {past.shape}"
            )

        X_list.append(past_flat)
        y_list.append(c)

        if cnt % 10000 == 0:
            print(f"[DEBUG] Processed {cnt} samples from current zarr...")

    if not X_list:
        raise RuntimeError("No valid samples extracted from zarr.")

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    print(f"[DEBUG] Finished extract_from_zarr: X={X.shape}, y={y.shape}")
    return X, y


def load_full_zenodo_cyclists(root, max_samples=None, seed=0):
    """
    Load the *entire* cyclist dataset:

    - data/cyclists/training_validation.zarr
    - data/cyclists/test.zarr (if present)

    Concatenate everything into one X, y.
    Optionally subsample globally to max_samples.
    """
    root = Path(root)
    tv_path = root / "training_validation.zarr"
    test_path = root / "test.zarr"

    print(f"[INFO] Dataset root: {root}")
    print(f"[INFO] training_validation.zarr path: {tv_path}")
    print(f"[INFO] test.zarr path:                 {test_path}")

    if not tv_path.is_dir():
        raise FileNotFoundError(f"Missing {tv_path}")

    print(f"[INFO] Opening {tv_path}")
    ds_tv = zarr.open(tv_path, mode="r")
    X_tv, y_tv = extract_from_zarr(ds_tv, max_samples=None, seed=seed)
    print("[INFO] training_validation.zarr ->", X_tv.shape, y_tv.shape)

    X_list = [X_tv]
    y_list = [y_tv]

    if test_path.is_dir():
        print(f"[INFO] Opening {test_path}")
        ds_test = zarr.open(test_path, mode="r")
        X_te, y_te = extract_from_zarr(ds_test, max_samples=None, seed=seed + 1)
        print("[INFO] test.zarr ->", X_te.shape, y_te.shape)
        X_list.append(X_te)
        y_list.append(y_te)
    else:
        print("[WARN] test.zarr not found, using only training_validation.zarr")

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    print(f"[INFO] Concatenated full dataset: X={X.shape}, y={y.shape}")

    # Global subsampling (this is what --max-samples controls)
    if max_samples is not None and max_samples < X.shape[0]:
        rng = np.random.default_rng(seed)
        idxs = rng.choice(np.arange(X.shape[0]), size=max_samples, replace=False)
        X = X[idxs]
        y = y[idxs]
        print(f"[INFO] Global subsampling to max_samples={max_samples}: X={X.shape}, y={y.shape}")
    else:
        print("[INFO] No global subsampling applied (using all samples).")

    return X, y


# --------------------------------------------------------------------
# MODEL
# --------------------------------------------------------------------

def build_model(input_shape, num_classes=NUM_CLASSES):
    """
    BiLSTM model similar to the original project:
    - BiLSTM(128, return_sequences=True) + Dropout
    - BiLSTM(256) + Dropout
    - Dense(num_classes, softmax)
    """
    print(f"[DEBUG] Building model with input_shape={input_shape}, num_classes={num_classes}")
    model = Sequential([
        Input(shape=input_shape),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.2),
        Bidirectional(LSTM(256)),
        Dropout(0.2),
        Dense(num_classes, activation="softmax"),
    ])

    loss = tf.keras.losses.CategoricalCrossentropy(from_logits=False)
    opt = Adam(clipvalue=1.0)

    model.compile(
        optimizer=opt,
        loss=loss,
        metrics=["accuracy"],
    )
    print("[DEBUG] Model compiled.")
    return model


# --------------------------------------------------------------------
# TRAIN / EVAL
# --------------------------------------------------------------------

def main():
    # --- make default root relative to this script, not CWD ---
    script_dir = Path(__file__).resolve().parent
    default_root = script_dir.parent / "data" / "cyclists"
    # ----------------------------------------------------------

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=str(default_root),
        help=f"Path to cyclists zarr folder (default: {default_root})",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=20000,  # use a subset by default so you see results faster
        help="Optional limit on total samples (for debugging / low RAM). "
             "Default: 20000 (set to None to use ALL samples).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splits and subsampling.",
    )
    args = parser.parse_args()

    print("[INFO] Parsed arguments:")
    print(f"  root        = {args.root}")
    print(f"  max_samples = {args.max_samples}")
    print(f"  seed        = {args.seed}")

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    # ---- load full dataset (with optional global subsampling) ----
    print("[INFO] Loading dataset...")
    X, y_int = load_full_zenodo_cyclists(
        root=args.root,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    print(f"[INFO] Loaded dataset: X={X.shape}, y={y_int.shape}")

    # ---- build train/val/test ----
    print("[INFO] Splitting into train/val/test (70/15/15)...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y_int,
        test_size=0.30,      # 70% train, 30% temp
        stratify=y_int,
        random_state=args.seed,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,      # 50% of 30% -> 15% of total
        stratify=y_temp,
        random_state=args.seed,
    )

    print("[INFO] Split shapes:")
    print("  Train:", X_train.shape, y_train.shape)
    print("  Val:  ", X_val.shape,   y_val.shape)
    print("  Test: ", X_test.shape,  y_test.shape)

    # ---- one-hot labels ----
    print("[INFO] Converting labels to one-hot...")
    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=NUM_CLASSES)
    y_val_oh   = tf.keras.utils.to_categorical(y_val,   num_classes=NUM_CLASSES)
    y_test_oh  = tf.keras.utils.to_categorical(y_test,  num_classes=NUM_CLASSES)

    # ---- class weights ----
    print("[INFO] Computing class weights...")
    classes = np.unique(y_train)
    class_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    class_weights = dict(zip(classes, class_weights_arr))
    print("[INFO] Class weights:", class_weights)

    # ---- build & train model ----
    T = X_train.shape[1]
    F = X_train.shape[2]
    print(f"[INFO] Input shape for model: (T={T}, F={F})")
    model = build_model(input_shape=(T, F), num_classes=NUM_CLASSES)

    early = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    )
    lr_sched = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
    )

    print("[INFO] Starting training...")
    history = model.fit(
        X_train,
        y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=10,
        batch_size=256,
        class_weight=class_weights,
        callbacks=[early, lr_sched],
        verbose=1,
    )
    print("[INFO] Training finished.")

    # ---- evaluation helper ----
    def eval_split(name, X_s, y_s, y_s_oh):
        print(f"\n[INFO] Evaluating on {name} set...")
        preds = model.predict(X_s, verbose=0)
        y_true = y_s
        y_pred = np.argmax(preds, axis=1)

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_true, y_pred)

        print(f"[{name}] Accuracy :", acc)
        print(f"[{name}] Precision:", prec)
        print(f"[{name}] Recall   :", rec)
        print(f"[{name}] F1       :", f1)
        print(f"[{name}] Confusion matrix (rows=true, cols=pred):")
        print(cm)

    # ---- evaluate on val + test ----
    eval_split("VAL", X_val, y_val, y_val_oh)
    eval_split("TEST", X_test, y_test, y_test_oh)

    # ---- save model + history ----
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "zenodo_full_bilstm.keras"
    hist_path = out_dir / "zenodo_full_bilstm_history.npy"

    model.save(model_path)
    np.save(hist_path, history.history)

    print(f"\n[INFO] Saved model to {model_path}")
    print(f"[INFO] Saved history to {hist_path}")
    print("[DONE]")


if __name__ == "__main__":
    main()
