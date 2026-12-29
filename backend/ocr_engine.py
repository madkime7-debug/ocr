

from __future__ import annotations

import base64
import io
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hog_utils import HAS_SKIMAGE, extract_hog_features

IMG_SIZE = (32, 32)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
SVM_PATH = os.path.join(MODELS_DIR, "model_ocr_svm.pkl")
KNN_PATH = os.path.join(MODELS_DIR, "model_ocr_knn.pkl")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")


def _cv_to_b64_png(img_bgr_or_gray: np.ndarray) -> str:
    if img_bgr_or_gray.ndim == 2:
        pil_img = Image.fromarray(img_bgr_or_gray)
    else:
        pil_img = Image.fromarray(cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _top_k_probs(model: Any, feat: np.ndarray, k: int = 3) -> List[Dict[str, Any]]:
    classes = [str(c) for c in model.classes_]
    probs = model.predict_proba(feat)[0]
    top_idx = np.argsort(probs)[::-1][:k]
    return [
        {"label": classes[i], "confidence": round(float(probs[i]) * 100.0, 2)}
        for i in top_idx
    ]


class OCREngine:
    def __init__(self) -> None:
        self.model_svm = None
        self.model_knn = None
        self.metrics: Dict[str, Any] = {}
        self.loaded = False
        self.load_error: Optional[str] = None
        self.load_models()

    def load_models(self) -> bool:
        try:
            if not (os.path.exists(SVM_PATH) and os.path.exists(KNN_PATH)):
                self.loaded = False
                self.load_error = (
                    "File model belum tersedia di folder models/. "
                    "Jalankan train_models.py terlebih dahulu."
                )
                return False

            self.model_svm = joblib.load(SVM_PATH)
            self.model_knn = joblib.load(KNN_PATH)

            if os.path.exists(METRICS_PATH):
                with open(METRICS_PATH, "r", encoding="utf-8") as f:
                    self.metrics = json.load(f)
            else:
                self.metrics = {}

            self.loaded = True
            self.load_error = None
            return True
        except Exception as exc:
            self.loaded = False
            self.load_error = str(exc)
            return False

    def status(self) -> Dict[str, Any]:
        classes = [str(c) for c in self.model_svm.classes_] if self.loaded else []
        return {
            "loaded": self.loaded,
            "error": self.load_error,
            "num_classes": len(classes),
            "classes": classes,
            "svm_accuracy": self.metrics.get("svm", {}).get("accuracy"),
            "knn_accuracy": self.metrics.get("knn", {}).get("accuracy"),
            "dataset_source": self.metrics.get("dataset_source"),
            "svm_path": os.path.exists(SVM_PATH),
            "knn_path": os.path.exists(KNN_PATH),
        }

    def _segment_characters(
        self,
        gray: np.ndarray,
        polarity: str = "auto",
        denoise: bool = False,
        min_height: int = 10,
    ) -> Tuple[np.ndarray, List[List[Tuple[int, int, int, int]]]]:
        """Binarisasi & segmentasi kontur karakter menjadi baris-baris (lines)."""
        proc = cv2.GaussianBlur(gray, (3, 3), 0) if denoise else gray

        if polarity == "light_bg":
            _, thresh = cv2.threshold(proc, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        elif polarity == "dark_bg":
            _, thresh = cv2.threshold(proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            if np.mean(proc) > 127:
                _, thresh = cv2.threshold(proc, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            else:
                _, thresh = cv2.threshold(proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if denoise:
            kernel = np.ones((2, 2), np.uint8)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: List[Tuple[int, int, int, int]] = []
        img_h, img_w = gray.shape

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Hindari border seluruh gambar
            if w >= img_w * 0.98 and h >= img_h * 0.98:
                continue
            # Terima karakter tipis seperti 'I' atau '1' apabila cukup tinggi
            is_thin_char = (w >= 3 and h >= max(min_height, 14) and (h / max(w, 1)) >= 1.8)
            is_normal_char = (w > 5 and h >= min_height)
            if is_normal_char or is_thin_char:
                boxes.append((x, y, w, h))

        if not boxes:
            return thresh, []

        # Urutkan vertikal dulu berdasarkan pusat y, lalu kelompokkan ke baris
        boxes_by_y = sorted(boxes, key=lambda b: b[1] + b[3] / 2.0)
        median_h = float(np.median([b[3] for b in boxes]))
        row_threshold = max(median_h * 0.6, 12.0)

        lines: List[List[Tuple[int, int, int, int]]] = []
        for box in boxes_by_y:
            cy = box[1] + box[3] / 2.0
            placed = False
            for line in lines:
                line_cy = float(np.mean([b[1] + b[3] / 2.0 for b in line]))
                if abs(cy - line_cy) <= row_threshold:
                    line.append(box)
                    placed = True
                    break
            if not placed:
                lines.append([box])

        # Urutkan tiap baris dari kiri ke kanan, dan baris dari atas ke bawah
        lines.sort(key=lambda line: float(np.mean([b[1] for b in line])))
        for line in lines:
            line.sort(key=lambda b: b[0])

        return thresh, lines

    def predict_image(
        self,
        image_bytes: bytes,
        polarity: str = "auto",
        denoise: bool = False,
        detect_spaces: bool = True,
        min_height: int = 10,
    ) -> Dict[str, Any]:
        """Deteksi teks multikarakter / kalimat menggunakan SVM & KNN secara otomatis."""
        if not self.loaded:
            raise RuntimeError(self.load_error or "Model OCR belum siap.")

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("File gambar tidak valid atau format tidak didukung.")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thresh, lines = self._segment_characters(
            gray, polarity=polarity, denoise=denoise, min_height=min_height
        )

        # Jika tidak ada karakter ditemukan
        if not lines:
            return {
                "svm_text": "",
                "knn_text": "",
                "agreement": True,
                "agreement_count": 0,
                "total_chars": 0,
                "agreement_rate": 0.0,
                "line_count": 0,
                "width": img.shape[1],
                "height": img.shape[0],
                "characters": [],
                "original_b64": _cv_to_b64_png(img),
                "binary_b64": _cv_to_b64_png(thresh),
                "annotated_compare_b64": _cv_to_b64_png(img),
                "annotated_type_b64": _cv_to_b64_png(img),
                "annotated_svm_b64": _cv_to_b64_png(img),
                "annotated_knn_b64": _cv_to_b64_png(img),
                "groups": {
                    "svm": {"letters": [], "digits": [], "letters_text": "", "digits_text": "", "letter_count": 0, "digit_count": 0},
                    "knn": {"letters": [], "digits": [], "letters_text": "", "digits_text": "", "letter_count": 0, "digit_count": 0},
                },
                "avg_svm_confidence": 0.0,
                "avg_knn_confidence": 0.0,
            }

        # Hitung rata-rata lebar karakter untuk heuristik spasi kata
        all_boxes = [b for line in lines for b in line]
        median_w = float(np.median([b[2] for b in all_boxes]))

        img_svm = img.copy()
        img_knn = img.copy()
        img_cmp = img.copy()
        img_type = img.copy()

        svm_letters: List[str] = []
        svm_digits: List[str] = []
        knn_letters: List[str] = []
        knn_digits: List[str] = []

        svm_lines_text: List[str] = []
        knn_lines_text: List[str] = []
        characters: List[Dict[str, Any]] = []
        char_index = 0
        agree_count = 0

        for line_idx, line in enumerate(lines):
            s_line = ""
            k_line = ""
            prev_right: Optional[int] = None

            for (x, y, w, h) in line:
                # Deteksi spasi antar kata
                has_space_before = False
                if detect_spaces and prev_right is not None:
                    gap = x - prev_right
                    if gap > max(median_w * 0.52, 8.0):
                        s_line += " "
                        k_line += " "
                        has_space_before = True

                prev_right = x + w

                roi = thresh[y : y + h, x : x + w]
                pad = max(w, h) // 4
                roi_padded = cv2.copyMakeBorder(
                    roi, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
                )
                roi_resized = cv2.resize(roi_padded, IMG_SIZE)

                feat, hog_img = extract_hog_features(roi_resized, visualize=True)
                feat_2d = feat.reshape(1, -1)

                pred_svm = str(self.model_svm.predict(feat_2d)[0])
                pred_knn = str(self.model_knn.predict(feat_2d)[0])
                top_svm = _top_k_probs(self.model_svm, feat_2d, k=3)
                top_knn = _top_k_probs(self.model_knn, feat_2d, k=3)

                svm_conf = top_svm[0]["confidence"] if top_svm else 0.0
                knn_conf = top_knn[0]["confidence"] if top_knn else 0.0
                is_match = pred_svm == pred_knn

                if is_match:
                    agree_count += 1

                s_line += pred_svm
                k_line += pred_knn

                # Normalisasi gambar HOG agar jelas terlihat
                hog_norm = cv2.normalize(hog_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                hog_vis = cv2.resize(hog_norm, (64, 64), interpolation=cv2.INTER_NEAREST)
                roi_vis = cv2.resize(roi_resized, (64, 64), interpolation=cv2.INTER_NEAREST)

                # Gambar anotasi SVM (biru)
                cv2.rectangle(img_svm, (x, y), (x + w, y + h), (235, 99, 37), 2)
                cv2.putText(
                    img_svm,
                    pred_svm,
                    (x, max(y - 7, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.55, min(0.95, h / 58.0)),
                    (235, 99, 37),
                    2,
                    cv2.LINE_AA,
                )

                # Gambar anotasi KNN (emerald)
                cv2.rectangle(img_knn, (x, y), (x + w, y + h), (105, 150, 5), 2)
                cv2.putText(
                    img_knn,
                    pred_knn,
                    (x, max(y - 7, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.55, min(0.95, h / 58.0)),
                    (105, 150, 5),
                    2,
                    cv2.LINE_AA,
                )

                # Gambar anotasi perbandingan (hijau jika sama, oranye jika beda)
                color_cmp = (129, 185, 16) if is_match else (11, 158, 245)
                label_cmp = pred_svm if is_match else f"{pred_svm}|{pred_knn}"
                cv2.rectangle(img_cmp, (x, y), (x + w, y + h), color_cmp, 2)
                cv2.putText(
                    img_cmp,
                    label_cmp,
                    (x, max(y - 7, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, min(0.85, h / 62.0)),
                    color_cmp,
                    2,
                    cv2.LINE_AA,
                )

                svm_type = "angka" if pred_svm.isdigit() else "huruf"
                knn_type = "angka" if pred_knn.isdigit() else "huruf"
                if svm_type == "angka":
                    svm_digits.append(pred_svm)
                else:
                    svm_letters.append(pred_svm)
                if knn_type == "angka":
                    knn_digits.append(pred_knn)
                else:
                    knn_letters.append(pred_knn)

                # Gambar anotasi pengelompokan Huruf (biru #2563EB) vs Angka (oranye #EA580C)
                type_bgr = (12, 88, 234) if svm_type == "angka" else (235, 99, 37)
                type_tag = f"A:{pred_svm}" if svm_type == "angka" else f"H:{pred_svm}"
                cv2.rectangle(img_type, (x, y), (x + w, y + h), type_bgr, 2)
                font_sc = max(0.45, min(0.7, h / 68.0))
                (tw, th), _ = cv2.getTextSize(type_tag, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 2)
                pill_y0 = max(0, y - th - 10)
                pill_y1 = max(th + 8, y - 2)
                cv2.rectangle(img_type, (x, pill_y0), (x + tw + 8, pill_y1), type_bgr, -1)
                cv2.putText(
                    img_type,
                    type_tag,
                    (x + 4, pill_y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_sc,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                characters.append(
                    {
                        "index": char_index,
                        "line": line_idx + 1,
                        "space_before": has_space_before,
                        "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                        "svm_pred": pred_svm,
                        "svm_type": svm_type,
                        "svm_confidence": svm_conf,
                        "svm_top3": top_svm,
                        "knn_pred": pred_knn,
                        "knn_type": knn_type,
                        "knn_confidence": knn_conf,
                        "knn_top3": top_knn,
                        "match": is_match,
                        "roi_b64": _cv_to_b64_png(roi_vis),
                        "hog_b64": _cv_to_b64_png(hog_vis),
                    }
                )
                char_index += 1

            svm_lines_text.append(s_line)
            knn_lines_text.append(k_line)

        svm_text = "\n".join(svm_lines_text)
        knn_text = "\n".join(knn_lines_text)
        total_chars = len(characters)
        avg_svm_conf = (
            sum(c["svm_confidence"] for c in characters) / total_chars if total_chars else 0.0
        )
        avg_knn_conf = (
            sum(c["knn_confidence"] for c in characters) / total_chars if total_chars else 0.0
        )

        return {
            "svm_text": svm_text,
            "knn_text": knn_text,
            "agreement": svm_text == knn_text,
            "agreement_count": agree_count,
            "total_chars": total_chars,
            "agreement_rate": round((agree_count / total_chars) * 100.0, 2) if total_chars else 0.0,
            "line_count": len(lines),
            "width": img.shape[1],
            "height": img.shape[0],
            "characters": characters,
            "original_b64": _cv_to_b64_png(img),
            "binary_b64": _cv_to_b64_png(thresh),
            "annotated_compare_b64": _cv_to_b64_png(img_cmp),
            "annotated_type_b64": _cv_to_b64_png(img_type),
            "annotated_svm_b64": _cv_to_b64_png(img_svm),
            "annotated_knn_b64": _cv_to_b64_png(img_knn),
            "groups": {
                "svm": {
                    "letters": svm_letters,
                    "digits": svm_digits,
                    "letters_text": "".join(svm_letters),
                    "digits_text": "".join(svm_digits),
                    "letter_count": len(svm_letters),
                    "digit_count": len(svm_digits),
                },
                "knn": {
                    "letters": knn_letters,
                    "digits": knn_digits,
                    "letters_text": "".join(knn_letters),
                    "digits_text": "".join(knn_digits),
                    "letter_count": len(knn_letters),
                    "digit_count": len(knn_digits),
                },
            },
            "avg_svm_confidence": round(avg_svm_conf, 2),
            "avg_knn_confidence": round(avg_knn_conf, 2),
        }


def _find_system_font(size: int = 56, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\consolab.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def generate_text_image_bytes(
    text: str,
    font_size: int = 62,
    dark_mode: bool = False,
) -> bytes:
    """Buat gambar PNG bersih berisi karakter/kalimat cetak kapital untuk uji OCR."""
    cleaned = (text or "UTY2026").upper().strip()
    if not cleaned:
        cleaned = "UTY2026"

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        lines = ["UTY2026"]

    font = _find_system_font(size=font_size, bold=True)
    # Hitung ukuran kanvas yang proporsional
    dummy = Image.new("RGB", (100, 100), (255, 255, 255))
    draw = ImageDraw.Draw(dummy)
    line_sizes = []
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        line_sizes.append((bbox[2] - bbox[0], bbox[3] - bbox[1]))

    pad_x = 40
    pad_y = 32
    line_gap = 22
    max_w = max(sz[0] for sz in line_sizes)
    total_h = sum(sz[1] for sz in line_sizes) + line_gap * (len(lines) - 1)

    width = max(320, max_w + pad_x * 2)
    height = max(120, total_h + pad_y * 2)

    bg = (15, 23, 42) if dark_mode else (255, 255, 255)
    fg = (255, 255, 255) if dark_mode else (15, 23, 42)

    canvas = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(canvas)

    cur_y = (height - total_h) // 2
    for ln, (lw, lh) in zip(lines, line_sizes):
        bbox = draw.textbbox((0, 0), ln, font=font)
        x = (width - lw) // 2 - bbox[0]
        y = cur_y - bbox[1]
        draw.text((x, y), ln, fill=fg, font=font)
        cur_y += lh + line_gap

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()
