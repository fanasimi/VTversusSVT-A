#!/usr/bin/env python3
"""
Complete CNN-only SHAP script for VT vs SVT-A 12-lead ECG classification.

Label convention in label.csv:
    S or SVT-A -> internal label 0 -> negative class
    V or VT    -> internal label 1 -> positive class

This script can:
1) train the CNN-only model and run SHAP, or
2) run SHAP only from a saved fold model.

Examples:
    python cnnonly_shap_complete_py36.py --data_dir "YOUR_DATA_FOLDER" --skip_missing --cv patient5fold --fold 1 --epochs 30 --batch_size 8 --run_shap

    python cnnonly_shap_complete_py36.py --data_dir "YOUR_DATA_FOLDER" --skip_missing --cv patient5fold --fold 1 --shap_only --model_path "cnnonly_shap_results/models/cnnonly_fold_01.h5"

IMPORTANT: This script follows the same non-overlapping 500-sample segmenting style as the ablation script.
If your final model was trained on R-peak-centered segments, SHAP should be run on the exact same segmented arrays used for training/testing that model.
"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import gc
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.optimizers import Adam

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_cpu_threads(num_threads):
    if num_threads and num_threads > 0:
        tf.config.threading.set_intra_op_parallelism_threads(num_threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, num_threads // 2))


def read_label_csv(label_csv):
    raw = pd.read_csv(label_csv, header=None)
    if raw.shape[1] < 2:
        raise ValueError("label.csv must contain at least two columns: record_name,label")
    raw = raw.iloc[:, :2].copy()
    raw.columns = ["record", "label"]
    first_record = str(raw.loc[0, "record"]).strip().lower()
    first_label = str(raw.loc[0, "label"]).strip().lower()
    if first_record in {"record", "record_name", "filename", "file", "name"} or first_label == "label":
        raw = raw.iloc[1:].reset_index(drop=True)
    raw["record"] = raw["record"].astype(str).str.strip()
    raw["label_raw"] = raw["label"].astype(str).str.strip()
    return raw[["record", "label_raw"]]


def map_label_to_int(label_value):
    """0 = SVT-A negative class; 1 = VT positive class."""
    s = str(label_value).strip().strip('"').strip("'")
    su = s.upper().replace(" ", "").replace("_", "-")
    svta_labels = {"S", "SVT", "SVTA", "SVT-A", "SVT/A", "SUPRAVENTRICULARTACHYCARDIAWITHABERRANCY", "SUPRAVENTRICULARTACHYCARDIA"}
    vt_labels = {"V", "VT", "VENTRICULARTACHYCARDIA"}
    if su in svta_labels or su.startswith("SVT"):
        return 0
    if su in vt_labels or su.startswith("VT"):
        return 1
    try:
        val = int(float(s))
        if val not in {0, 1}:
            raise ValueError
        return val
    except ValueError:
        raise ValueError("Could not map label {!r}. Use S/SVT-A for SVT-A, V/VT for VT, or numeric 0=SVT-A and 1=VT.".format(label_value))


def patient_id_from_record(record_name):
    return Path(str(record_name)).stem.split("_")[0]


def clean_record_name(record_name):
    return str(record_name).strip().strip('"').strip("'").replace("\ufeff", "")


def record_path(data_dir, record_name, recursive=False):
    rec = clean_record_name(record_name)
    p = Path(rec)
    candidates = []
    if p.is_absolute():
        candidates.append(p)
        if p.suffix.lower() != ".mat":
            candidates.append(p.with_suffix(".mat"))
    else:
        candidates.append(data_dir / p)
        if p.suffix.lower() != ".mat":
            candidates.append(data_dir / (rec + ".mat"))
        candidates.append(data_dir / p.name)
        if p.suffix.lower() != ".mat":
            candidates.append(data_dir / (p.name + ".mat"))
    for c in candidates:
        if c.exists():
            return c.resolve()
    pattern = "**/*.mat" if recursive else "*.mat"
    all_mats = sorted(data_dir.glob(pattern))
    target_names = {p.name.lower()}
    target_stems = {p.stem.lower()}
    if p.suffix.lower() != ".mat":
        target_names.add((p.name + ".mat").lower())
        target_stems.add(p.name.lower())
    for m in all_mats:
        if m.name.lower() in target_names or m.stem.lower() in target_stems:
            return m.resolve()
    return (data_dir / (p.name if p.suffix.lower() == ".mat" else p.name + ".mat")).resolve()


def load_ecg_mat(mat_path):
    mat = sio.loadmat(mat_path)
    if "rec" in mat:
        rec = mat["rec"]
    else:
        candidates = [v for k, v in mat.items() if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 2]
        if not candidates:
            raise ValueError("No variable named 'rec' and no 2D numeric array found in {}".format(mat_path))
        rec = candidates[0]
    rec = np.asarray(rec).squeeze().astype(np.float32)
    if rec.ndim != 2:
        raise ValueError("ECG record must be 2D. Got shape {} in {}".format(rec.shape, mat_path))
    if rec.shape[1] == 12:
        return rec
    if rec.shape[0] == 12:
        return rec.T
    raise ValueError("Expected 12 ECG leads. Got shape {} in {}".format(rec.shape, mat_path))


def zscore_recordwise_per_lead(rec, eps=1e-8):
    mean = rec.mean(axis=0, keepdims=True)
    std = rec.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return ((rec - mean) / std).astype(np.float32)


def build_metadata(data_dir, label_csv, time_steps, skip_missing=False, recursive_search=False, output_dir=None):
    labels = read_label_csv(label_csv)
    rows, missing_rows = [], []
    for _, row in labels.iterrows():
        rec_name = clean_record_name(row["record"])
        mat_file = record_path(data_dir, rec_name, recursive=recursive_search)
        if not mat_file.exists():
            missing_rows.append({"record_in_label_csv": rec_name, "expected_path": str(mat_file), "patient_id_inferred": patient_id_from_record(rec_name), "label": row["label_raw"]})
            if skip_missing:
                continue
            continue
        rec = load_ecg_mat(mat_file)
        n_segments = int(rec.shape[0] // time_steps)
        if n_segments <= 0:
            continue
        rows.append({"record": Path(rec_name).stem, "filepath": str(mat_file), "patient_id": patient_id_from_record(rec_name), "label": map_label_to_int(row["label_raw"]), "label_raw": row["label_raw"], "n_samples": int(rec.shape[0]), "n_segments": n_segments})
    if missing_rows:
        missing_df = pd.DataFrame(missing_rows)
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            missing_path = output_dir / "missing_records.csv"
        else:
            missing_path = Path("missing_records.csv")
        missing_df.to_csv(missing_path, index=False)
        msg = "Cannot find {} MAT file(s) listed in label.csv. Saved list to {}.".format(len(missing_rows), missing_path)
        if not skip_missing:
            raise FileNotFoundError(msg)
        print("WARNING:", msg)
    meta = pd.DataFrame(rows)
    if meta.empty:
        raise ValueError("No valid records with at least one segment were found.")
    return meta


def build_or_load_cache(meta, cache_dir, time_steps, normalize=True, rebuild_cache=False):
    if rebuild_cache and cache_dir.exists():
        print("Deleting old cache:", str(cache_dir))
        shutil.rmtree(str(cache_dir))
    cache_dir.mkdir(parents=True, exist_ok=True)
    x_path = cache_dir / ("X_%d.npy" % time_steps)
    y_path = cache_dir / ("y_%d.npy" % time_steps)
    p_path = cache_dir / ("patients_%d.npy" % time_steps)
    r_path = cache_dir / ("records_%d.npy" % time_steps)
    meta_path = cache_dir / ("segments_meta_%d.csv" % time_steps)
    if x_path.exists() and y_path.exists() and p_path.exists() and r_path.exists():
        print("Loading cached arrays from {}".format(cache_dir))
        return np.load(x_path, mmap_mode="r"), np.load(y_path), np.load(p_path, allow_pickle=True), np.load(r_path, allow_pickle=True)
    total_segments = int(meta["n_segments"].sum())
    print("Building segment cache: {} segments of shape ({}, 12)".format(total_segments, time_steps))
    X = np.zeros((total_segments, time_steps, 12), dtype=np.float32)
    y = np.zeros((total_segments,), dtype=np.int64)
    patient_ids = np.empty((total_segments,), dtype=object)
    record_ids = np.empty((total_segments,), dtype=object)
    pos, segment_rows = 0, []
    for _, row in meta.iterrows():
        rec = load_ecg_mat(Path(row["filepath"]))
        if normalize:
            rec = zscore_recordwise_per_lead(rec)
        nseg = int(row["n_segments"])
        usable = nseg * time_steps
        segments = rec[:usable].reshape(nseg, time_steps, 12)
        X[pos:pos+nseg] = segments
        y[pos:pos+nseg] = int(row["label"])
        patient_ids[pos:pos+nseg] = row["patient_id"]
        record_ids[pos:pos+nseg] = row["record"]
        for sidx in range(nseg):
            segment_rows.append({"segment_index": pos+sidx, "record": row["record"], "patient_id": row["patient_id"], "label": int(row["label"])})
        pos += nseg
    np.save(x_path, X); np.save(y_path, y); np.save(p_path, patient_ids); np.save(r_path, record_ids)
    pd.DataFrame(segment_rows).to_csv(meta_path, index=False)
    print("Saved cache to {}".format(cache_dir))
    return X, y, patient_ids, record_ids


def cnn_block(x, prefix):
    x = layers.Conv1D(32, 16, strides=1, padding="same", kernel_initializer="he_normal", name=prefix+"_conv1")(x)
    x = layers.BatchNormalization(name=prefix+"_bn1")(x)
    x = layers.Activation("relu", name=prefix+"_relu1")(x)
    x = layers.Conv1D(32, 16, strides=4, padding="same", kernel_initializer="he_normal", kernel_regularizer=regularizers.l2(0.001), name=prefix+"_conv2")(x)
    x = layers.BatchNormalization(name=prefix+"_bn2")(x)
    x = layers.Activation("relu", name=prefix+"_relu2")(x)
    x = layers.Dropout(0.2, name=prefix+"_dropout")(x)
    return x


def build_leadwise_cnn_only(time_steps=500, num_classes=2):
    inputs = [layers.Input(shape=(time_steps, 1), name="lead_%d" % (i+1)) for i in range(12)]
    features = [cnn_block(inp, "lead%d" % (i+1)) for i, inp in enumerate(inputs)]
    x = layers.Concatenate(axis=-1, name="lead_concat")(features)
    x = layers.GlobalAveragePooling1D(name="global_average_pooling")(x)
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.Dropout(0.2, name="dense_dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", name="softmax")(x)
    return keras.Model(inputs=inputs, outputs=out, name="leadwise_cnn_only")


def make_model_input(X):
    return [X[:, :, i:i+1] for i in range(12)]


def compile_model(model, lr):
    model.compile(optimizer=Adam(learning_rate=lr, clipnorm=1.0), loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def patient_level_splits(patient_ids, y, cv, n_splits, seed):
    unique_patients = np.array(sorted(pd.unique(patient_ids)))
    patient_labels = []
    for p in unique_patients:
        labels = y[patient_ids == p]
        vals, counts = np.unique(labels, return_counts=True)
        patient_labels.append(vals[np.argmax(counts)])
    patient_labels = np.array(patient_labels)
    if cv == "lopo":
        logo = LeaveOneGroupOut()
        for train_p_idx, test_p_idx in logo.split(np.zeros(len(unique_patients)), patient_labels, groups=unique_patients):
            yield unique_patients[train_p_idx], unique_patients[test_p_idx]
    else:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for train_p_idx, test_p_idx in skf.split(unique_patients, patient_labels):
            yield unique_patients[train_p_idx], unique_patients[test_p_idx]


def split_train_validation_patients(train_patients, patient_ids, y, val_frac, seed):
    train_patients = np.array(train_patients)
    patient_labels = []
    for p in train_patients:
        labels = y[patient_ids == p]
        vals, counts = np.unique(labels, return_counts=True)
        patient_labels.append(vals[np.argmax(counts)])
    patient_labels = np.array(patient_labels)
    _, class_counts = np.unique(patient_labels, return_counts=True)
    stratify = patient_labels if len(class_counts) == 2 and np.min(class_counts) >= 2 else None
    return train_test_split(train_patients, test_size=val_frac, random_state=seed, shuffle=True, stratify=stratify)


def compute_metrics(y_true, prob_vt, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(prob_vt) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y_true, y_pred)
    sens = tp / float(tp + fn) if (tp + fn) else np.nan
    spec = tn / float(tn + fp) if (tn + fp) else np.nan
    f1 = (2.0 * tp / float(2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    try:
        auroc = roc_auc_score(y_true, prob_vt)
    except ValueError:
        auroc = np.nan
    return {"accuracy": acc, "sensitivity": sens, "specificity": spec, "f1": f1, "auroc": auroc, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def import_shap_or_fail():
    try:
        import shap
        return shap
    except Exception:
        raise ImportError("SHAP is not installed or could not be imported. Install it with: pip install shap")


def balanced_sample_indices(y, max_samples=80, seed=42):
    rng = np.random.RandomState(seed)
    y = np.asarray(y).astype(int)
    classes = np.unique(y)
    selected = []
    per_class = max(1, int(max_samples // max(1, len(classes))))
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        if len(cls_idx) == 0:
            continue
        take = min(per_class, len(cls_idx))
        selected.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
    selected = np.array(selected, dtype=int)
    rng.shuffle(selected)
    return selected


def extract_vt_shap_values(shap_values, n_leads=12, vt_class_index=1):
    if isinstance(shap_values, list):
        if len(shap_values) == 2 and isinstance(shap_values[vt_class_index], list):
            out = []
            for lead_arr in shap_values[vt_class_index]:
                arr = np.asarray(lead_arr)
                if arr.ndim == 3 and arr.shape[-1] == 1:
                    arr = arr[:, :, 0]
                elif arr.ndim == 4 and arr.shape[-1] == 1:
                    arr = arr[:, :, 0, 0]
                out.append(arr)
            return out
        if len(shap_values) == n_leads and not isinstance(shap_values[0], list):
            out = []
            for lead_arr in shap_values:
                arr = np.asarray(lead_arr)
                if arr.ndim == 4 and arr.shape[-1] == 2:
                    arr = arr[:, :, 0, vt_class_index]
                elif arr.ndim == 3 and arr.shape[-1] == 2:
                    arr = arr[:, :, vt_class_index]
                elif arr.ndim == 3 and arr.shape[-1] == 1:
                    arr = arr[:, :, 0]
                elif arr.ndim == 2:
                    pass
                else:
                    raise ValueError("Unexpected SHAP lead array shape: {}".format(arr.shape))
                out.append(arr)
            return out
    raise ValueError("Unexpected SHAP output format. Print type/length/shapes of shap_values for debugging.")


def compute_lead_importance(vt_shap_by_lead):
    rows = []
    for i, lead_name in enumerate(LEAD_NAMES):
        values = np.asarray(vt_shap_by_lead[i])
        rows.append({"lead": lead_name, "mean_abs_shap": float(np.mean(np.abs(values))), "max_abs_shap": float(np.max(np.abs(values)))})
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def plot_global_lead_importance(lead_importance_df, output_path):
    df = lead_importance_df.sort_values("mean_abs_shap", ascending=True)
    plt.figure(figsize=(6, 4))
    plt.barh(df["lead"], df["mean_abs_shap"])
    plt.xlabel("Mean absolute SHAP value")
    plt.ylabel("ECG lead")
    plt.title("Global lead importance for VT prediction")
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def plot_shap_red_dots_on_ecg(X_explain, vt_shap_by_lead, sample_index, output_path, title_suffix=""):
    fig, axes = plt.subplots(12, 1, figsize=(10, 12), sharex=True)
    for lead_idx, ax in enumerate(axes):
        signal = X_explain[sample_index, :, lead_idx]
        shap_abs = np.abs(vt_shap_by_lead[lead_idx][sample_index, :])
        threshold = np.mean(shap_abs) + np.std(shap_abs)
        influential = shap_abs >= threshold
        ax.plot(signal, linewidth=0.8)
        ax.scatter(np.where(influential)[0], signal[influential], s=10, color="red")
        ax.set_ylabel(LEAD_NAMES[lead_idx], rotation=0, labelpad=20)
        ax.tick_params(axis="y", labelsize=7)
    axes[-1].set_xlabel("Sample index")
    fig.suptitle("Sample-level SHAP attribution map for VT prediction" + title_suffix, y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def run_shap_for_fold(model, X_train, y_train, X_test, y_test, fold_idx, output_dir, n_background=40, n_explain=80, seed=42):
    shap = import_shap_or_fail()
    shap_dir = Path(output_dir) / "shap_cnnonly"
    shap_dir.mkdir(parents=True, exist_ok=True)
    bg_idx = balanced_sample_indices(y_train, max_samples=n_background, seed=seed + fold_idx)
    ex_idx = balanced_sample_indices(y_test, max_samples=n_explain, seed=seed + 1000 + fold_idx)
    X_background = np.asarray(X_train[bg_idx], dtype=np.float32)
    X_explain = np.asarray(X_test[ex_idx], dtype=np.float32)
    y_explain = np.asarray(y_test[ex_idx], dtype=int)
    background_inputs = make_model_input(X_background)
    explain_inputs = make_model_input(X_explain)
    print("Running SHAP GradientExplainer for fold {}...".format(fold_idx))
    print("Background samples:", X_background.shape[0])
    print("Explained samples:", X_explain.shape[0])
    explainer = shap.GradientExplainer(model, background_inputs)
    shap_values = explainer.shap_values(explain_inputs)
    vt_shap_by_lead = extract_vt_shap_values(shap_values, n_leads=12, vt_class_index=1)
    lead_importance = compute_lead_importance(vt_shap_by_lead)
    lead_importance.to_csv(shap_dir / ("fold_%02d_lead_importance.csv" % fold_idx), index=False)
    plot_global_lead_importance(lead_importance, shap_dir / ("fold_%02d_global_lead_importance.png" % fold_idx))
    for cls, cls_name in [(1, "VT"), (0, "SVTA")]:
        cls_positions = np.where(y_explain == cls)[0]
        if len(cls_positions) > 0:
            sample_pos = int(cls_positions[0])
            plot_shap_red_dots_on_ecg(X_explain, vt_shap_by_lead, sample_pos, shap_dir / ("fold_%02d_example_%s_shap_red_dots.png" % (fold_idx, cls_name)), title_suffix=" (%s example)" % cls_name)
    np.savez_compressed(shap_dir / ("fold_%02d_vt_shap_by_lead.npz" % fold_idx), **{LEAD_NAMES[i]: vt_shap_by_lead[i] for i in range(12)})
    pd.DataFrame({"explained_subset_index": np.arange(len(y_explain)), "label": y_explain}).to_csv(shap_dir / ("fold_%02d_explained_labels.csv" % fold_idx), index=False)
    print("Saved SHAP results to:", str(shap_dir))
    return lead_importance


def get_fold_data(X, y, patient_ids, split, args, fold_idx):
    trainval_patients, test_patients = split
    train_patients, val_patients = split_train_validation_patients(trainval_patients, patient_ids, y, args.val_frac, args.seed + fold_idx)
    train_idx = np.where(np.isin(patient_ids, train_patients))[0]
    val_idx = np.where(np.isin(patient_ids, val_patients))[0]
    test_idx = np.where(np.isin(patient_ids, test_patients))[0]
    return (np.asarray(X[train_idx], dtype=np.float32), y[train_idx].astype(np.int64),
            np.asarray(X[val_idx], dtype=np.float32), y[val_idx].astype(np.int64),
            np.asarray(X[test_idx], dtype=np.float32), y[test_idx].astype(np.int64),
            train_patients, val_patients, test_patients)


def train_cnnonly_fold(X_train, y_train, X_val, y_val, args):
    model = build_leadwise_cnn_only(time_steps=args.time_steps, num_classes=2)
    compile_model(model, args.learning_rate)
    class_weights_arr = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(class_weights_arr[0]), 1: float(class_weights_arr[1])}
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=2, min_lr=args.learning_rate * 0.001),
    ]
    hist = model.fit(make_model_input(X_train), y_train, validation_data=(make_model_input(X_val), y_val), epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks, class_weight=class_weight, verbose=args.verbose, shuffle=True)
    return model, hist


def main():
    parser = argparse.ArgumentParser(description="CNN-only SHAP for VT vs SVT-A")
    parser.add_argument("--data_dir", type=str, default="save2")
    parser.add_argument("--label_csv", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="cnnonly_shap_results")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--time_steps", type=int, default=500)
    parser.add_argument("--cv", type=str, default="patient5fold", choices=["patient5fold", "lopo"])
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--fold", type=int, default=1, help="Fold number to run. Use 0 for all folds.")
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument("--skip_missing", action="store_true")
    parser.add_argument("--recursive_search", action="store_true")
    parser.add_argument("--check_files_only", action="store_true")
    parser.add_argument("--rebuild_cache", action="store_true")
    parser.add_argument("--run_shap", action="store_true", help="Run SHAP after training")
    parser.add_argument("--shap_only", action="store_true", help="Run SHAP only using a saved CNN-only model")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--n_background", type=int, default=40)
    parser.add_argument("--n_explain", type=int, default=80)
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()

    set_global_seed(args.seed)
    configure_cpu_threads(args.threads)
    data_dir = Path(args.data_dir)
    label_csv = Path(args.label_csv) if args.label_csv else data_dir / "label.csv"
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "cache"
    models_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("TensorFlow version:", tf.__version__)
    print("Physical GPUs visible to TensorFlow:", tf.config.list_physical_devices("GPU"))
    print("Data directory:", data_dir)
    print("Label CSV:", label_csv)
    print("Label convention: 0=SVT-A negative class; 1=VT positive class.")
    print("CV:", args.cv)

    meta = build_metadata(data_dir, label_csv, args.time_steps, skip_missing=args.skip_missing, recursive_search=args.recursive_search, output_dir=output_dir)
    meta.to_csv(output_dir / "records_metadata.csv", index=False)
    print("\nRecord-level summary:")
    print(meta.groupby(["patient_id", "label"])["n_segments"].sum().reset_index().head())
    print("Patients: {} | Records: {} | Segments: {}".format(meta["patient_id"].nunique(), len(meta), meta["n_segments"].sum()))
    print("Segment labels after mapping: 0=SVT-A, 1=VT:", meta.groupby("label")["n_segments"].sum().to_dict())
    patient_label_summary = meta.drop_duplicates(["patient_id", "label"]).groupby("label")["patient_id"].nunique().to_dict()
    print("Patient labels after mapping: 0=SVT-A, 1=VT:", patient_label_summary)
    if args.check_files_only:
        print("\nFile check completed successfully.")
        return

    X, y, patient_ids, record_ids = build_or_load_cache(meta, cache_dir, args.time_steps, normalize=not args.no_normalize, rebuild_cache=args.rebuild_cache)
    y = np.asarray(y, dtype=np.int64)
    patient_ids = np.asarray(patient_ids, dtype=object)
    print("\nFinal cached segment label counts:")
    print(pd.Series(y).value_counts().sort_index())

    splits = list(patient_level_splits(patient_ids, y, args.cv, args.n_splits, args.seed))
    fold_numbers = list(range(1, len(splits)+1)) if args.fold == 0 else [args.fold]
    summary_rows, all_lead_importance = [], []

    for fold_idx in fold_numbers:
        if fold_idx < 1 or fold_idx > len(splits):
            raise ValueError("Requested fold {} but only {} folds exist.".format(fold_idx, len(splits)))
        print("\n" + "="*80)
        print("Fold {}/{}".format(fold_idx, len(splits)))
        print("="*80)
        tf.keras.backend.clear_session(); gc.collect()
        X_train, y_train, X_val, y_val, X_test, y_test, train_patients, val_patients, test_patients = get_fold_data(X, y, patient_ids, splits[fold_idx-1], args, fold_idx)
        print("Train patients:", list(train_patients))
        print("Validation patients:", list(val_patients))
        print("Test patients:", list(test_patients))
        print("Train/Val/Test segments:", len(y_train), len(y_val), len(y_test))
        fold_model_path = models_dir / ("cnnonly_fold_%02d.h5" % fold_idx)

        if args.shap_only:
            model_to_load = Path(args.model_path) if args.model_path else fold_model_path
            if not model_to_load.exists():
                raise FileNotFoundError("Cannot run --shap_only because model file does not exist: {}".format(model_to_load))
            print("Loading saved model:", str(model_to_load))
            model = keras.models.load_model(str(model_to_load))
        else:
            print("Training CNN-only model...")
            start = time.time()
            model, hist = train_cnnonly_fold(X_train, y_train, X_val, y_val, args)
            train_time = time.time() - start
            print("Saving model:", str(fold_model_path))
            model.save(str(fold_model_path))
            probs = model.predict(make_model_input(X_test), batch_size=args.batch_size, verbose=0)
            prob_vt = probs[:, 1]
            metrics = compute_metrics(y_test, prob_vt)
            metrics.update({"fold": fold_idx, "n_train_segments": int(len(y_train)), "n_val_segments": int(len(y_val)), "n_test_segments": int(len(y_test)), "test_patients": ";".join(map(str, test_patients)), "epochs_ran": int(len(hist.history.get("loss", []))), "train_time_s": float(train_time), "model_path": str(fold_model_path)})
            summary_rows.append(metrics)
            pd.DataFrame(summary_rows).to_csv(output_dir / "cnnonly_fold_metrics.csv", index=False)
            print("Fold metrics: acc={:.4f}, sens={:.4f}, spec={:.4f}, f1={:.4f}, auroc={:.4f}".format(metrics["accuracy"], metrics["sensitivity"], metrics["specificity"], metrics["f1"], metrics["auroc"]))

        if args.run_shap or args.shap_only:
            lead_imp = run_shap_for_fold(model, X_train, y_train, X_test, y_test, fold_idx, output_dir, n_background=args.n_background, n_explain=args.n_explain, seed=args.seed)
            lead_imp["fold"] = fold_idx
            all_lead_importance.append(lead_imp)

        del X_train, X_val, X_test, y_train, y_val, y_test, model
        gc.collect()

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(output_dir / "cnnonly_fold_metrics.csv", index=False)
    if all_lead_importance:
        shap_dir = output_dir / "shap_cnnonly"
        all_leads = pd.concat(all_lead_importance, ignore_index=True)
        all_leads.to_csv(shap_dir / "all_folds_lead_importance.csv", index=False)
        global_mean = all_leads.groupby("lead")["mean_abs_shap"].mean().reset_index().sort_values("mean_abs_shap", ascending=False)
        global_mean.to_csv(shap_dir / "mean_lead_importance_across_folds.csv", index=False)
        plot_global_lead_importance(global_mean, shap_dir / "mean_global_lead_importance_across_folds.png")
    print("\nDone. Results saved to:", str(output_dir.resolve()))


if __name__ == "__main__":
    main()
