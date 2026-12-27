"""Entry point Vercel Serverless (Flask + NumPy + Pillow — tanpa cv2/sklearn/scipy)."""

from __future__ import annotations

import base64
import os
import sys
from typing import Any, Dict

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.ocr_lite import LiteOCREngine, generate_text_image_bytes
from backend.stego_lite import DELIMITER, embed_message, extract_message, get_image_capacity

FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")
SAMPLES_DIR = os.path.join(ROOT_DIR, "samples")

ocr_engine = LiteOCREngine()

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # Selaras dengan batas payload request Vercel (~4.5 MB)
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
        return _err("Data metrik evaluasi belum tersedia.", 404)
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


@app.errorhandler(413)
def handle_file_too_large(_e):
    return _err("Ukuran gambar terlalu besar untuk batas Vercel Serverless (maks ~4 MB). Kompres atau perkecil resolusi gambar terlebih dahulu.", 413)
