"""Flask server untuk PolaLab — Sistem OCR (SVM & KNN) & Steganografi LSB."""

from __future__ import annotations

import base64
import os
from typing import Any, Dict

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from .ocr_engine import OCREngine, generate_text_image_bytes
from .stego_engine import DELIMITER, embed_message, extract_message, get_image_capacity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)


def _create_default_samples() -> None:
    """Buat beberapa gambar contoh untuk uji OCR & steganografi satu klik."""
    ocr_samples = [
        ("ocr_uty2026.png", "UTY2026", 62, False),
        ("ocr_halo_dunia.png", "HALO DUNIA\n2026", 54, False),
        ("ocr_dark_mode.png", "POLA LAB 09", 56, True),
    ]
    for fname, text, fsize, dark in ocr_samples:
        fpath = os.path.join(SAMPLES_DIR, fname)
        if not os.path.exists(fpath):
            data = generate_text_image_bytes(text, font_size=fsize, dark_mode=dark)
            with open(fpath, "wb") as f:
                f.write(data)

    # Buat 2 cover image gradien estetis untuk demo steganografi
    cover_aurora = os.path.join(SAMPLES_DIR, "cover_aurora.png")
    if not os.path.exists(cover_aurora):
        h, w = 360, 640
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn, yn = xx / w, yy / h
        b = np.clip(180 + 70 * np.sin(xn * 3.0 + yn * 2.0), 0, 255)
        g = np.clip(110 + 115 * (1.0 - yn) + 25 * np.cos(xn * 4.5), 0, 255)
        r = np.clip(40 + 185 * xn * (1.0 - 0.55 * yn), 0, 255)
        img = np.stack([b, g, r], axis=2).astype(np.uint8)
        overlay = img.copy()
        cv2.circle(overlay, (480, 110), 120, (255, 220, 160), -1)
        cv2.circle(overlay, (140, 270), 150, (190, 240, 140), -1)
        img = cv2.addWeighted(overlay, 0.22, img, 0.78, 0)
        cv2.imwrite(cover_aurora, img)

    cover_geo = os.path.join(SAMPLES_DIR, "cover_geometri.png")
    if not os.path.exists(cover_geo):
        h, w = 360, 640
        img = np.zeros((h, w, 3), dtype=np.uint8)
        for y in range(h):
            t = y / h
            img[y, :, 0] = int(60 + 55 * t)
            img[y, :, 1] = int(38 + 42 * (1 - t))
            img[y, :, 2] = int(20 + 25 * (1 - t))
        cv2.circle(img, (180, 175), 115, (235, 99, 37), -1)
        cv2.circle(img, (440, 200), 135, (129, 185, 16), -1)
        cv2.rectangle(img, (250, 75), (410, 275), (248, 250, 252), 4)
        cv2.imwrite(cover_geo, img)


_create_default_samples()
ocr_engine = OCREngine()

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB max upload
CORS(app)


def _err(detail: str, code: int = 400):
    return jsonify({"detail": detail}), code


@app.get("/api/status")
def api_status():
    payload: Dict[str, Any] = {
        "app": "PolaLab",
        "ocr": ocr_engine.status(),
        "stego": {
            "method": "LSB (Least Significant Bit)",
            "delimiter": DELIMITER,
            "encoding": "UTF-8 (kompatibel ASCII 8-bit)",
            "output_format": "PNG (Lossless)",
        },
    }
    return jsonify(payload)


@app.get("/api/metrics")
def api_metrics():
    if not ocr_engine.metrics:
        return _err(
            "Data metrik evaluasi belum tersedia. Jalankan train_models.py terlebih dahulu.",
            404,
        )
    return jsonify(ocr_engine.metrics)


@app.post("/api/models/reload")
def api_reload_models():
    ok = ocr_engine.load_models()
    return jsonify({"ok": ok, "ocr": ocr_engine.status()})


@app.get("/api/samples")
def api_samples():
    return jsonify(
        {
            "ocr": [
                {"id": "ocr_uty2026.png", "title": "UTY2026", "desc": "Teks standar (notebook)", "url": "/samples/ocr_uty2026.png"},
                {"id": "ocr_halo_dunia.png", "title": "HALO DUNIA 2026", "desc": "Multi-baris & spasi", "url": "/samples/ocr_halo_dunia.png"},
                {"id": "ocr_dark_mode.png", "title": "POLA LAB 09", "desc": "Latar gelap (auto-invert)", "url": "/samples/ocr_dark_mode.png"},
            ],
            "cover": [
                {"id": "cover_aurora.png", "title": "Gradasi Aurora", "desc": "640×360 PNG", "url": "/samples/cover_aurora.png"},
                {"id": "cover_geometri.png", "title": "Geometri Abstrak", "desc": "640×360 PNG", "url": "/samples/cover_geometri.png"},
            ],
        }
    )


@app.post("/api/ocr/predict")
def api_ocr_predict():
    if not ocr_engine.loaded:
        return _err(ocr_engine.load_error or "Model OCR belum siap.", 503)

    uploaded = request.files.get("file")
    if uploaded is None:
        return _err("File gambar tidak ditemukan.", 400)
    raw = uploaded.read()
    if not raw:
        return _err("File gambar kosong.", 400)

    polarity = request.form.get("polarity", "auto")
    denoise = request.form.get("denoise", "false").lower() in ("true", "1", "yes", "on")
    detect_spaces = request.form.get("detect_spaces", "true").lower() in ("true", "1", "yes", "on")
    try:
        min_height = int(request.form.get("min_height", "10"))
    except ValueError:
        min_height = 10

    try:
        result = ocr_engine.predict_image(
            raw,
            polarity=polarity,
            denoise=denoise,
            detect_spaces=detect_spaces,
            min_height=max(6, min(min_height, 80)),
        )
        result["filename"] = uploaded.filename or "gambar.png"
        return jsonify(result)
    except ValueError as exc:
        return _err(str(exc), 400)
    except Exception as exc:
        return _err(f"Gagal memproses gambar: {exc}", 500)


@app.post("/api/ocr/generate")
def api_ocr_generate():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", ""))
    font_size = int(data.get("font_size", 62))
    dark_mode = bool(data.get("dark_mode", False))
    auto_detect = bool(data.get("auto_detect", False))
    detect_spaces = bool(data.get("detect_spaces", True))

    try:
        fsize = max(28, min(font_size, 110))
        img_bytes = generate_text_image_bytes(text, font_size=fsize, dark_mode=dark_mode)
        resp: Dict[str, Any] = {
            "text": text.upper().strip() or "UTY2026",
            "image_b64": "data:image/png;base64," + base64.b64encode(img_bytes).decode("ascii"),
        }
        if auto_detect and ocr_engine.loaded:
            resp["prediction"] = ocr_engine.predict_image(
                img_bytes,
                polarity="auto",
                denoise=False,
                detect_spaces=detect_spaces,
            )
        return jsonify(resp)
    except Exception as exc:
        return _err(f"Gagal membuat gambar teks: {exc}", 500)


@app.post("/api/stego/capacity")
def api_stego_capacity():
    uploaded = request.files.get("file")
    if uploaded is None:
        return _err("File gambar tidak ditemukan.", 400)
    raw = uploaded.read()
    if not raw:
        return _err("File gambar kosong.", 400)
    try:
        info = get_image_capacity(raw)
        info["filename"] = uploaded.filename or "gambar.png"
        return jsonify(info)
    except Exception as exc:
        return _err(f"Gagal membaca gambar: {exc}", 400)


@app.post("/api/stego/embed")
def api_stego_embed():
    uploaded = request.files.get("file")
    if uploaded is None:
        return _err("File gambar sampul tidak ditemukan.", 400)
    raw = uploaded.read()
    if not raw:
        return _err("File gambar sampul kosong.", 400)

    message = request.form.get("message", "")
    if not message.strip():
        return _err("Pesan rahasia tidak boleh kosong.", 400)

    try:
        result = embed_message(raw, message)
        base_name = os.path.splitext(uploaded.filename or "gambar")[0]
        result["output_filename"] = f"stego_{base_name}.png"
        return jsonify(result)
    except ValueError as exc:
        return _err(str(exc), 400)
    except Exception as exc:
        return _err(f"Gagal menyisipkan pesan: {exc}", 500)


@app.post("/api/stego/extract")
def api_stego_extract():
    uploaded = request.files.get("file")
    if uploaded is None:
        return _err("File citra stego tidak ditemukan.", 400)
    raw = uploaded.read()
    if not raw:
        return _err("File citra stego kosong.", 400)
    try:
        result = extract_message(raw)
        result["filename"] = uploaded.filename or "stego.png"
        return jsonify(result)
    except Exception as exc:
        return _err(f"Gagal membaca citra stego: {exc}", 400)


@app.get("/samples/<path:filename>")
def serve_sample(filename: str):
    return send_from_directory(SAMPLES_DIR, filename)


@app.get("/static/<path:filename>")
def serve_static(filename: str):
    return send_from_directory(FRONTEND_DIR, filename)


@app.get("/")
def serve_index():
    return send_from_directory(FRONTEND_DIR, "index.html")
