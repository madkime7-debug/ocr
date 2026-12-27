"""Inferensi SVM (RBF One-vs-One + Platt/Wu-Lin-Weng) & KNN (k=3) pure NumPy.

Tidak memerlukan scikit-learn, scipy, maupun joblib — sangat ringan untuk Vercel.
"""

from __future__ import annotations

import numpy as np


def _multiclass_probability(k: int, r: np.ndarray) -> np.ndarray:
    """Algorithm 2 dari Wu, Lin, Weng (2004) — identik dengan libsvm multiclass_probability."""
    p = np.full(k, 1.0 / k, dtype=np.float64)
    Q = np.zeros((k, k), dtype=np.float64)
    eps = 0.005 / k

    for t in range(k):
        Q[t, t] = 0.0
        for j in range(t):
            Q[t, t] += r[j, t] * r[j, t]
            Q[t, j] = Q[j, t]
        for j in range(t + 1, k):
            Q[t, t] += r[j, t] * r[j, t]
            Q[t, j] = -r[j, t] * r[t, j]

    # Pastikan simetris persis seperti libsvm
    for t in range(k):
        for j in range(t):
            Q[t, j] = -r[j, t] * r[t, j]
            Q[j, t] = Q[t, j]

    for _ in range(max(100, k)):
        Qp = Q @ p
        pQp = float(p @ Qp)
        max_error = float(np.max(np.abs(Qp - pQp)))
        if max_error < eps:
            break
        for t in range(k):
            diff = (-Qp[t] + pQp) / Q[t, t]
            p[t] += diff
            pQp = (pQp + diff * (diff * Q[t, t] + 2.0 * Qp[t])) / (1.0 + diff) / (1.0 + diff)
            p /= (1.0 + diff)
            for j in range(k):
                Qp[j] = (Qp[j] + diff * Q[t, j]) / (1.0 + diff)

    p = np.maximum(p, 0.0)
    s = np.sum(p)
    if s > 0:
        p /= s
    return p


class LiteOCRModels:
    def __init__(self, npz_path: str) -> None:
        data = np.load(npz_path, allow_pickle=False)
        self.classes: list[str] = [str(c) for c in data["classes"]]
        self.n_classes = len(self.classes)

        # SVM RBF parameters
        self.svm_sv = np.asarray(data["svm_sv"], dtype=np.float64)
        self.svm_sv_norm = np.sum(self.svm_sv ** 2, axis=1)
        self.svm_dual = np.asarray(data["svm_dual"], dtype=np.float64)
        self.svm_intercept = np.asarray(data["svm_intercept"], dtype=np.float64)
        self.svm_n_support = np.asarray(data["svm_n_support"], dtype=np.int32)
        self.svm_gamma = float(data["svm_gamma"][0])
        self.svm_probA = np.asarray(data["svm_probA"], dtype=np.float64)
        self.svm_probB = np.asarray(data["svm_probB"], dtype=np.float64)

        self.svm_starts = np.zeros(self.n_classes, dtype=np.int32)
        self.svm_starts[1:] = np.cumsum(self.svm_n_support[:-1])

        # KNN parameters
        self.knn_X = np.asarray(data["knn_X"], dtype=np.float32)
        self.knn_X_norm = np.sum(self.knn_X ** 2, axis=1)
        self.knn_y = np.asarray(data["knn_y"], dtype=np.int32)
        self.knn_k = int(data["knn_k"][0])

    def _svm_decision_values(self, x: np.ndarray) -> np.ndarray:
        """Hitung One-vs-One decision values untuk satu vektor fitur x (shape: (D,))."""
        x64 = np.asarray(x, dtype=np.float64).ravel()
        sq_dists = self.svm_sv_norm + np.sum(x64 ** 2) - 2.0 * (self.svm_sv @ x64)
        sq_dists = np.maximum(sq_dists, 0.0)
        k_vals = np.exp(-self.svm_gamma * sq_dists)

        n = self.n_classes
        dec = np.empty((n * (n - 1)) // 2, dtype=np.float64)
        p = 0
        for i in range(n):
            si = self.svm_starts[i]
            ci = self.svm_n_support[i]
            for j in range(i + 1, n):
                sj = self.svm_starts[j]
                cj = self.svm_n_support[j]
                # Koefisien kelas i terhadap kelas j ada di dual_coef[j-1, si:si+ci]
                # Koefisien kelas j terhadap kelas i ada di dual_coef[i, sj:sj+cj]
                val_i = float(self.svm_dual[j - 1, si : si + ci] @ k_vals[si : si + ci])
                val_j = float(self.svm_dual[i, sj : sj + cj] @ k_vals[sj : sj + cj])
                dec[p] = val_i + val_j + self.svm_intercept[p]
                p += 1
        return dec

    def predict_svm(self, x: np.ndarray, top_k: int = 3) -> tuple[str, list[dict]]:
        dec = self._svm_decision_values(x)
        n = self.n_classes
        votes = np.zeros(n, dtype=np.int32)
        r = np.zeros((n, n), dtype=np.float64)
        min_prob = 1e-7

        p = 0
        for i in range(n):
            for j in range(i + 1, n):
                dv = dec[p]
                if dv > 0:
                    votes[i] += 1
                else:
                    votes[j] += 1

                # libsvm sigmoid_predict(dv, probA, probB)
                fApB = dv * self.svm_probA[p] + self.svm_probB[p]
                if fApB >= 0:
                    prob_ij = np.exp(-fApB) / (1.0 + np.exp(-fApB))
                else:
                    prob_ij = 1.0 / (1.0 + np.exp(fApB))
                prob_ij = min(max(prob_ij, min_prob), 1.0 - min_prob)
                r[i, j] = prob_ij
                r[j, i] = 1.0 - prob_ij
                p += 1

        pred_idx = int(np.argmax(votes))
        probs = _multiclass_probability(n, r)
        top_idx = np.argsort(probs)[::-1][:top_k]
        top_list = [
            {"label": self.classes[int(idx)], "confidence": round(float(probs[idx]) * 100.0, 2)}
            for idx in top_idx
        ]
        return self.classes[pred_idx], top_list

    def predict_knn(self, x: np.ndarray, top_k: int = 3) -> tuple[str, list[dict]]:
        x32 = np.asarray(x, dtype=np.float32).ravel()
        sq_dists = self.knn_X_norm + np.sum(x32 ** 2) - 2.0 * (self.knn_X @ x32)
        sq_dists = np.maximum(sq_dists, 0.0)
        dists = np.sqrt(sq_dists)

        k = min(self.knn_k, len(dists))
        neigh_idx = np.argpartition(dists, k - 1)[:k]
        neigh_idx = neigh_idx[np.argsort(dists[neigh_idx])]
        neigh_dists = dists[neigh_idx]
        neigh_labels = self.knn_y[neigh_idx]

        probs = np.zeros(self.n_classes, dtype=np.float64)
        zero_mask = neigh_dists == 0.0
        if np.any(zero_mask):
            for lbl in neigh_labels[zero_mask]:
                probs[lbl] += 1.0
        else:
            weights = 1.0 / neigh_dists
            for lbl, w in zip(neigh_labels, weights):
                probs[lbl] += float(w)

        total_w = float(np.sum(probs))
        if total_w > 0:
            probs /= total_w

        pred_idx = int(np.argmax(probs))
        top_idx = np.argsort(probs)[::-1][:top_k]
        top_list = [
            {"label": self.classes[int(idx)], "confidence": round(float(probs[idx]) * 100.0, 2)}
            for idx in top_idx
        ]
        return self.classes[pred_idx], top_list
