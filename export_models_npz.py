"""Ekspor model OCR SVM (RBF) & KNN (k=3) dari .pkl ke format NumPy terkompresi (.npz).

Memungkinkan inferensi 100% identik di Vercel tanpa scipy, scikit-learn, joblib, atau opencv.
"""

from __future__ import annotations

import os
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
SVM_PATH = os.path.join(MODELS_DIR, "model_ocr_svm.pkl")
KNN_PATH = os.path.join(MODELS_DIR, "model_ocr_knn.pkl")
OUT_PATH = os.path.join(MODELS_DIR, "model_ocr_lite.npz")


def export_models() -> None:
    svm = joblib.load(SVM_PATH)
    knn = joblib.load(KNN_PATH)

    # Gunakan float32 agar akurasi & probabilitas identik dengan scikit-learn
    svm_sv = np.asarray(svm.support_vectors_, dtype=np.float32)
    svm_dual = np.asarray(svm.dual_coef_, dtype=np.float32)
    svm_intercept = np.asarray(svm.intercept_, dtype=np.float64)
    svm_n_support = np.asarray(svm.n_support_, dtype=np.int32)
    svm_gamma = np.array([float(svm._gamma)], dtype=np.float64)
    svm_probA = np.asarray(svm.probA_, dtype=np.float64)
    svm_probB = np.asarray(svm.probB_, dtype=np.float64)
    classes = np.array([str(c) for c in svm.classes_])

    knn_X = np.asarray(knn._fit_X, dtype=np.float32)
    knn_y = np.asarray(knn._y, dtype=np.int16)
    knn_k = np.array([int(knn.n_neighbors)], dtype=np.int32)
    knn_classes = np.array([str(c) for c in knn.classes_])

    assert np.array_equal(classes, knn_classes), "Kelas SVM dan KNN berbeda!"

    np.savez_compressed(
        OUT_PATH,
        classes=classes,
        svm_sv=svm_sv,
        svm_dual=svm_dual,
        svm_intercept=svm_intercept,
        svm_n_support=svm_n_support,
        svm_gamma=svm_gamma,
        svm_probA=svm_probA,
        svm_probB=svm_probB,
        knn_X=knn_X,
        knn_y=knn_y,
        knn_k=knn_k,
    )

    size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"Exported: {OUT_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    export_models()
