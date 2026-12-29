"""Engine OCR ringan pure NumPy + Pillow untuk deployment Vercel (tanpa cv2/sklearn/scipy)."""

from __future__ import annotations

import base64
import io
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hog_lite import extract_hog_features
from .lite_image import binarize_otsu, find_external_boxes, pad_and_resize
from .lite_models import LiteOCRModels

IMG_SIZE = (32, 32)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
NPZ_PATH = os.path.join(MODELS_DIR, "model_ocr_lite.npz")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _find_font(size: int = 16, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Coba font Linux (Vercel) dan Windows sekaligus
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


class LiteOCREngine:
    def __init__(self) -> None:
        self.models: Optional[LiteOCRModels] = None
        self.metrics: Dict[str, Any] = {}
        self.loaded = False
        self.load_error: Optional[str] = None
        self.load_models()

    def load_models(self) -> bool:
        try:
            if not os.path.exists(NPZ_PATH):
                self.loaded = False
                self.load_error = "File models/model_ocr_lite.npz belum ditemukan."
                return False

            self.models = LiteOCRModels(NPZ_PATH)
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
        classes = self.models.classes if self.models else []
        return {
            "loaded": self.loaded,
            "error": self.load_error,
            "num_classes": len(classes),
            "classes": classes,
            "svm_accuracy": self.metrics.get("svm", {}).get("accuracy"),
            "knn_accuracy": self.metrics.get("knn", {}).get("accuracy"),
            "dataset_source": self.metrics.get("dataset_source"),
            "runtime": "NumPy + Pillow Lite (Vercel-ready)",
        }

    def _segment_characters(
        self,
        gray: np.ndarray,
        polarity: str = "auto",
        denoise: bool = False,
        min_height: int = 10,
    ) -> Tuple[np.ndarray, List[List[Tuple[int, int, int, int]]]]:
        thresh = binarize_otsu(gray, polarity=polarity, denoise=denoise)
        raw_boxes = find_external_boxes(thresh)
        img_h, img_w = gray.shape

        boxes: List[Tuple[int, int, int, int]] = []
        for (x, y, w, h) in raw_boxes:
            if w >= img_w * 0.98 and h >= img_h * 0.98:
                continue
            is_thin_char = w >= 3 and h >= max(min_height, 14) and (h / max(w, 1)) >= 1.8
            is_normal_char = w > 5 and h >= min_height
            if is_normal_char or is_thin_char:
                boxes.append((x, y, w, h))

        if not boxes:
            return thresh, []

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
        if not self.loaded or self.models is None:
            raise RuntimeError(self.load_error or "Model OCR belum siap.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as raw:
                rgb_img = raw.convert("RGB")
        except Exception:
            raise ValueError("File gambar tidak valid atau format tidak didukung.")

        width, height = rgb_img.size
        gray = np.array(rgb_img.convert("L"), dtype=np.uint8)
        thresh, lines = self._segment_characters(
            gray, polarity=polarity, denoise=denoise, min_height=min_height
        )

        orig_b64 = _pil_to_b64_png(rgb_img)
        bin_b64 = _pil_to_b64_png(Image.fromarray(thresh, mode="L"))

        if not lines:
            return {
                "svm_text": "",
                "knn_text": "",
                "agreement": True,
                "agreement_count": 0,
                "total_chars": 0,
                "agreement_rate": 0.0,
                "line_count": 0,
                "width": width,
                "height": height,
                "characters": [],
                "original_b64": orig_b64,
                "binary_b64": bin_b64,
                "annotated_compare_b64": orig_b64,
                "annotated_type_b64": orig_b64,
                "annotated_svm_b64": orig_b64,
                "annotated_knn_b64": orig_b64,
                "groups": {
                    "svm": {"letters": [], "digits": [], "letters_text": "", "digits_text": "", "letter_count": 0, "digit_count": 0},
                    "knn": {"letters": [], "digits": [], "letters_text": "", "digits_text": "", "letter_count": 0, "digit_count": 0},
                },
                "avg_svm_confidence": 0.0,
                "avg_knn_confidence": 0.0,
            }

        all_boxes = [b for line in lines for b in line]
        median_w = float(np.median([b[2] for b in all_boxes]))

        img_svm = rgb_img.copy()
        img_knn = rgb_img.copy()
        img_cmp = rgb_img.copy()
        img_type = rgb_img.copy()
        draw_svm = ImageDraw.Draw(img_svm)
        draw_knn = ImageDraw.Draw(img_knn)
        draw_cmp = ImageDraw.Draw(img_cmp)
        draw_type = ImageDraw.Draw(img_type)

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
                has_space_before = False
                if detect_spaces and prev_right is not None:
                    if (x - prev_right) > max(median_w * 0.52, 8.0):
                        s_line += " "
                        k_line += " "
                        has_space_before = True
                prev_right = x + w

                roi = thresh[y : y + h, x : x + w]
                roi_resized = pad_and_resize(roi, IMG_SIZE)
                feat, hog_vis = extract_hog_features(roi_resized, visualize=True)

                pred_svm, top_svm = self.models.predict_svm(feat, top_k=3)
                pred_knn, top_knn = self.models.predict_knn(feat, top_k=3)

                svm_conf = top_svm[0]["confidence"] if top_svm else 0.0
                knn_conf = top_knn[0]["confidence"] if top_knn else 0.0
                is_match = pred_svm == pred_knn
                if is_match:
                    agree_count += 1

                s_line += pred_svm
                k_line += pred_knn

                label_font = _find_font(size=max(13, min(22, h // 3)), bold=True)
                label_y = max(2, y - max(16, min(24, h // 3)))

                draw_svm.rectangle([x, y, x + w, y + h], outline=(37, 99, 235), width=2)
                draw_svm.text((x, label_y), pred_svm, fill=(37, 99, 235), font=label_font)

                draw_knn.rectangle([x, y, x + w, y + h], outline=(5, 150, 105), width=2)
                draw_knn.text((x, label_y), pred_knn, fill=(5, 150, 105), font=label_font)

                cmp_color = (16, 185, 129) if is_match else (245, 158, 11)
                cmp_label = pred_svm if is_match else f"{pred_svm}|{pred_knn}"
                draw_cmp.rectangle([x, y, x + w, y + h], outline=cmp_color, width=2)
                draw_cmp.text((x, label_y), cmp_label, fill=cmp_color, font=label_font)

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

                type_rgb = (234, 88, 12) if svm_type == "angka" else (37, 99, 235)
                type_tag = f"A:{pred_svm}" if svm_type == "angka" else f"H:{pred_svm}"
                tag_font = _find_font(size=max(11, min(16, h // 3)), bold=True)
                tb = draw_type.textbbox((0, 0), type_tag, font=tag_font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                pill_y0 = max(0, y - th - 8)
                pill_y1 = max(th + 6, y - 2)
                draw_type.rectangle([x, y, x + w, y + h], outline=type_rgb, width=2)
                draw_type.rectangle([x, pill_y0, x + tw + 8, pill_y1], fill=type_rgb)
                draw_type.text((x + 4 - tb[0], pill_y0 + 3 - tb[1]), type_tag, fill=(255, 255, 255), font=tag_font)

                roi_vis = Image.fromarray(roi_resized, mode="L").resize((64, 64), Image.Resampling.NEAREST)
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
                        "roi_b64": _pil_to_b64_png(roi_vis),
                        "hog_b64": _pil_to_b64_png(Image.fromarray(hog_vis, mode="L")),
                    }
                )
                char_index += 1

            svm_lines_text.append(s_line)
            knn_lines_text.append(k_line)

        total_chars = len(characters)
        avg_svm_conf = sum(c["svm_confidence"] for c in characters) / total_chars if total_chars else 0.0
        avg_knn_conf = sum(c["knn_confidence"] for c in characters) / total_chars if total_chars else 0.0

        return {
            "svm_text": "\n".join(svm_lines_text),
            "knn_text": "\n".join(knn_lines_text),
            "agreement": svm_lines_text == knn_lines_text,
            "agreement_count": agree_count,
            "total_chars": total_chars,
            "agreement_rate": round((agree_count / total_chars) * 100.0, 2) if total_chars else 0.0,
            "line_count": len(lines),
            "width": width,
            "height": height,
            "characters": characters,
            "original_b64": orig_b64,
            "binary_b64": bin_b64,
            "annotated_compare_b64": _pil_to_b64_png(img_cmp),
            "annotated_type_b64": _pil_to_b64_png(img_type),
            "annotated_svm_b64": _pil_to_b64_png(img_svm),
            "annotated_knn_b64": _pil_to_b64_png(img_knn),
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


def generate_text_image_bytes(
    text: str,
    font_size: int = 62,
    dark_mode: bool = False,
) -> bytes:
    cleaned = (text or "UTY2026").upper().strip() or "UTY2026"
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()] or ["UTY2026"]

    font = _find_font(size=font_size, bold=True)
    dummy = Image.new("RGB", (100, 100), (255, 255, 255))
    draw = ImageDraw.Draw(dummy)
    line_sizes = []
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        line_sizes.append((bbox[2] - bbox[0], bbox[3] - bbox[1]))

    pad_x, pad_y, line_gap = 40, 32, 22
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
