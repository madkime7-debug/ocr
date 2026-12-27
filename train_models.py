"""Script pelatihan model OCR (SVM RBF & KNN k=3) sesuai Mini_Proyek_pengenalan_pola.

Mode penggunaan:
  python train_models.py                  -> Otomatis (coba Kaggle, fallback multi-font lokal jika gagal/offline)
  python train_models.py --source kaggle  -> Wajib unduh 'preatcher/standard-ocr-dataset' dari Kaggle
  python train_models.py --source local   -> Latih cepat dari dataset multi-font lokal (Windows fonts + OpenCV Hershey)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import List, Tuple

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend.hog_utils import HAS_SKIMAGE, extract_hog_features

IMG_SIZE = (32, 32)
CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def _preprocess_and_hog(img_gray: np.ndarray) -> np.ndarray:
    img = cv2.resize(img_gray, IMG_SIZE)
    if np.mean(img) > 127:
        img = cv2.bitwise_not(img)
    _, img_bin = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return extract_hog_features(img_bin)


def load_kaggle_dataset(folder_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    X, y = [], []
    classes = sorted([d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))])
    for label in classes:
        class_dir = os.path.join(folder_path, label)
        for fname in sorted(os.listdir(class_dir)):
            fpath = os.path.join(class_dir, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            X.append(_preprocess_and_hog(img))
            y.append(label)
    return np.array(X), np.array(y), classes


def _collect_system_fonts() -> List[str]:
    font_dir = r"C:\Windows\Fonts"
    candidates = [
        "arial.ttf", "arialbd.ttf", "ariblk.ttf",
        "calibri.ttf", "calibrib.ttf",
        "segoeui.ttf", "segoeuib.ttf", "segoeuil.ttf",
        "tahoma.ttf", "tahomabd.ttf",
        "verdana.ttf", "verdanab.ttf",
        "trebuc.ttf", "trebucbd.ttf",
        "consola.ttf", "consolab.ttf",
        "cour.ttf", "courbd.ttf",
        "lucon.ttf", "impact.ttf",
        "times.ttf", "timesbd.ttf",
        "georgia.ttf", "georgiab.ttf",
        "cambriab.ttf", "bahnschrift.ttf",
        "franklin.ttf", "framd.ttf", "seguisb.ttf",
    ]
    paths = []
    if os.path.isdir(font_dir):
        for name in candidates:
            full = os.path.join(font_dir, name)
            if os.path.exists(full):
                paths.append(full)
    return paths


def _crop_and_pad(img_bin: np.ndarray) -> np.ndarray:
    coords = cv2.findNonZero(img_bin)
    if coords is None:
        return cv2.resize(img_bin, IMG_SIZE)
    x, y, w, h = cv2.boundingRect(coords)
    roi = img_bin[y : y + h, x : x + w]
    pad = max(w, h) // 4
    roi_padded = cv2.copyMakeBorder(roi, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(roi_padded, IMG_SIZE)


def _render_pil_char(ch: str, font_path: str, size: int = 56) -> np.ndarray | None:
    try:
        font = ImageFont.truetype(font_path, size=size)
    except Exception:
        return None
    canvas = Image.new("L", (96, 96), 0)
    draw = ImageDraw.Draw(canvas)
    bbox = draw.textbbox((0, 0), ch, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if w <= 2 or h <= 2:
        return None
    x = (96 - w) // 2 - bbox[0]
    y = (96 - h) // 2 - bbox[1]
    draw.text((x, y), ch, fill=255, font=font)
    return _crop_and_pad(np.array(canvas, dtype=np.uint8))


def _render_cv_char(ch: str, font_face: int, scale: float, thickness: int) -> np.ndarray:
    canvas = np.zeros((96, 96), dtype=np.uint8)
    (tw, th), baseline = cv2.getTextSize(ch, font_face, scale, thickness)
    x = (96 - tw) // 2
    y = (96 + th) // 2
    cv2.putText(canvas, ch, (x, y), font_face, scale, 255, thickness, cv2.LINE_AA)
    return _crop_and_pad(canvas)


def _augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    out = img.copy()

    # Rotasi kecil & skala
    angle = float(rng.uniform(-9.0, 9.0))
    scale = float(rng.uniform(0.88, 1.08))
    tx = float(rng.uniform(-2.0, 2.0))
    ty = float(rng.uniform(-2.0, 2.0))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # Sedikit perubahan ketebalan garis
    op = rng.random()
    if op < 0.25:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8), iterations=1)
    elif op < 0.42:
        out = cv2.erode(out, np.ones((2, 2), np.uint8), iterations=1)

    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), 0)

    _, out_bin = cv2.threshold(out, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out_bin


def build_local_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], int]:
    """Buat dataset kaya 36 kelas dari semua font sistem Windows + OpenCV Hershey + augmentasi."""
    rng = np.random.default_rng(42)
    font_paths = _collect_system_fonts()
    cv_faces = [
        (cv2.FONT_HERSHEY_SIMPLEX, 2.0, 3),
        (cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4),
        (cv2.FONT_HERSHEY_DUPLEX, 2.0, 3),
        (cv2.FONT_HERSHEY_PLAIN, 4.0, 4),
        (cv2.FONT_HERSHEY_COMPLEX, 1.9, 3),
        (cv2.FONT_HERSHEY_TRIPLEX, 1.8, 3),
    ]

    X_all, y_all = [], []
    for ch in CLASSES:
        bases = []
        for fp in font_paths:
            rendered = _render_pil_char(ch, fp, size=58)
            if rendered is not None:
                bases.append(rendered)
        for face, sc, th in cv_faces:
            bases.append(_render_cv_char(ch, face, sc, th))

        for base in bases:
            # Versi asli bersih
            _, base_bin = cv2.threshold(base, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            X_all.append(extract_hog_features(base_bin))
            y_all.append(ch)
            # 4 variasi augmentasi per font
            for _ in range(4):
                aug = _augment(base, rng)
                X_all.append(extract_hog_features(aug))
                y_all.append(ch)

    X_arr = np.array(X_all, dtype=np.float64)
    y_arr = np.array(y_all)
    X_train, X_test, y_train, y_test = train_test_split(
        X_arr, y_arr, test_size=0.20, stratify=y_arr, random_state=42
    )
    return X_train, X_test, y_train, y_test, CLASSES, len(font_paths) + len(cv_faces)


def _top_confusions(y_true: np.ndarray, y_pred: np.ndarray, classes: List[str], limit: int = 8):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "actual": classes[i],
                        "predicted": classes[j],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda p: p["count"], reverse=True)
    return pairs[:limit]


def _format_report(report_dict: dict, classes: List[str]):
    per_class = []
    for cls in classes:
        if cls in report_dict:
            row = report_dict[cls]
            per_class.append(
                {
                    "label": cls,
                    "precision": round(float(row["precision"]) * 100.0, 2),
                    "recall": round(float(row["recall"]) * 100.0, 2),
                    "f1": round(float(row["f1-score"]) * 100.0, 2),
                    "support": int(row["support"]),
                }
            )
    return per_class


def train_and_save(source: str = "auto") -> None:
    t0 = time.time()
    dataset_source = ""

    if source in ("auto", "kaggle"):
        try:
            import kagglehub
            print("[1/4] Mengunduh / memuat dataset 'preatcher/standard-ocr-dataset'...")
            dataset_root = kagglehub.dataset_download("preatcher/standard-ocr-dataset")
            path_train, path_test = None, None
            for root, dirs, _ in os.walk(dataset_root):
                if "training_data" in dirs and path_train is None:
                    path_train = os.path.join(root, "training_data")
                if "testing_data" in dirs and path_test is None:
                    path_test = os.path.join(root, "testing_data")
            if not path_train or not path_test:
                raise FileNotFoundError("Folder training_data/testing_data tidak ditemukan.")
            print("[2/4] Ekstraksi fitur HOG dari dataset Kaggle...")
            X_train, y_train, classes = load_kaggle_dataset(path_train)
            X_test, y_test, _ = load_kaggle_dataset(path_test)
            dataset_source = "preatcher/standard-ocr-dataset (Kaggle)"
        except Exception as exc:
            if source == "kaggle":
                raise
            print(f"[Info] Dataset Kaggle dilewati ({exc}). Beralih ke dataset multi-font lokal...")
            source = "local"

    if source == "local":
        print("[1/4] Membuat dataset multi-font lokal (Windows Fonts + OpenCV Hershey + Augmentasi)...")
        X_train, X_test, y_train, y_test, classes, n_fonts = build_local_dataset()
        dataset_source = f"Multi-Font Lokal ({n_fonts} variasi font + augmentasi)"

    hog_backend = "skimage.feature.hog" if HAS_SKIMAGE else "NumPy/OpenCV HOG (identik 324 dim)"
    print(f"      HOG backend : {hog_backend}")
    print(f"      Kelas       : {len(classes)} | Latih: {X_train.shape} | Uji: {X_test.shape}")

    print("[3/4] Melatih SVM (RBF, C=10, gamma='scale', probability=True)...")
    t_svm = time.time()
    model_svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
    model_svm.fit(X_train, y_train)
    y_pred_svm = model_svm.predict(X_test)
    acc_svm = accuracy_score(y_test, y_pred_svm)
    svm_time = round(time.time() - t_svm, 2)
    print(f"      Akurasi SVM : {acc_svm * 100:.2f}% ({svm_time}s)")

    print("[4/4] Melatih KNN (k=3, weights='distance', metric='euclidean')...")
    t_knn = time.time()
    model_knn = KNeighborsClassifier(n_neighbors=3, weights="distance", metric="euclidean")
    model_knn.fit(X_train, y_train)
    y_pred_knn = model_knn.predict(X_test)
    acc_knn = accuracy_score(y_test, y_pred_knn)
    knn_time = round(time.time() - t_knn, 2)
    print(f"      Akurasi KNN : {acc_knn * 100:.2f}% ({knn_time}s)")

    joblib.dump(model_svm, os.path.join(MODELS_DIR, "model_ocr_svm.pkl"))
    joblib.dump(model_knn, os.path.join(MODELS_DIR, "model_ocr_knn.pkl"))

    rep_svm = classification_report(y_test, y_pred_svm, output_dict=True, zero_division=0)
    rep_knn = classification_report(y_test, y_pred_knn, output_dict=True, zero_division=0)

    metrics = {
        "dataset_source": dataset_source,
        "hog_backend": hog_backend,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "total_time_sec": round(time.time() - t0, 2),
        "img_size": list(IMG_SIZE),
        "hog_params": {
            "orientations": 9,
            "pixels_per_cell": [8, 8],
            "cells_per_block": [2, 2],
            "block_norm": "L2-Hys",
            "transform_sqrt": True,
            "feature_dim": int(X_train.shape[1]),
        },
        "num_classes": len(classes),
        "classes": classes,
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "svm": {
            "name": "SVM (RBF)",
            "params": "kernel='rbf', C=10, gamma='scale', probability=True",
            "accuracy": round(float(acc_svm) * 100.0, 2),
            "macro_f1": round(float(rep_svm["macro avg"]["f1-score"]) * 100.0, 2),
            "weighted_f1": round(float(rep_svm["weighted avg"]["f1-score"]) * 100.0, 2),
            "train_time_sec": svm_time,
            "per_class": _format_report(rep_svm, classes),
            "top_confusions": _top_confusions(y_test, y_pred_svm, classes),
        },
        "knn": {
            "name": "KNN (k=3)",
            "params": "n_neighbors=3, weights='distance', metric='euclidean'",
            "accuracy": round(float(acc_knn) * 100.0, 2),
            "macro_f1": round(float(rep_knn["macro avg"]["f1-score"]) * 100.0, 2),
            "weighted_f1": round(float(rep_knn["weighted avg"]["f1-score"]) * 100.0, 2),
            "train_time_sec": knn_time,
            "per_class": _format_report(rep_knn, classes),
            "top_confusions": _top_confusions(y_test, y_pred_knn, classes),
        },
    }

    with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nSelesai dalam {metrics['total_time_sec']}s! Model & metrik disimpan di: {MODELS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["auto", "kaggle", "local"], default="auto")
    args = parser.parse_args()
    train_and_save(args.source)
