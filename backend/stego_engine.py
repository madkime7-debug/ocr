
from __future__ import annotations

import base64
import io
import math
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image

DELIMITER = "###END###"
DELIMITER_BYTES = DELIMITER.encode("utf-8")


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _bytes_to_pil_rgb(image_bytes: bytes) -> Tuple[Image.Image, str]:
    with Image.open(io.BytesIO(image_bytes)) as raw:
        img_format = (raw.format or "UNKNOWN").upper()
        rgb = raw.convert("RGB")
        return rgb, img_format


def get_image_capacity(image_bytes: bytes) -> Dict[str, Any]:
    """Hitung kapasitas maksimum penyimpanan pesan rahasia dalam citra."""
    rgb, img_format = _bytes_to_pil_rgb(image_bytes)
    width, height = rgb.size
    total_channels = width * height * 3
    max_total_bytes = total_channels // 8
    max_message_bytes = max(0, max_total_bytes - len(DELIMITER_BYTES))
    return {
        "width": width,
        "height": height,
        "format": img_format,
        "total_pixels": width * height,
        "total_channels": total_channels,
        "delimiter_bytes": len(DELIMITER_BYTES),
        "max_message_bytes": max_message_bytes,
    }


def _extract_from_array(img_np: np.ndarray) -> Tuple[bool, str, int]:
    """Ekstrak pesan LSB dari array RGB uint8. Return (delimiter_found, text, byte_count)."""
    flat = img_np.reshape(-1)
    lsb = (flat & 1).astype(np.uint8)
    n_bytes = len(lsb) // 8
    if n_bytes == 0:
        return False, "", 0

    raw_bytes = np.packbits(lsb[: n_bytes * 8]).tobytes()
    end_idx = raw_bytes.find(DELIMITER_BYTES)
    if end_idx == -1:
        return False, "", 0

    payload = raw_bytes[:end_idx]
    try:
        decoded = payload.decode("utf-8")
    except UnicodeDecodeError:
        decoded = payload.decode("latin-1", errors="replace")
    return True, decoded, end_idx


def _compute_metrics(orig_np: np.ndarray, stego_np: np.ndarray) -> Tuple[float, float | None, int, int]:
    """Hitung MSE, PSNR (dB), jumlah channel berubah, dan jumlah piksel berubah."""
    orig_f = orig_np.astype(np.float64)
    stego_f = stego_np.astype(np.float64)
    diff = orig_f - stego_f
    mse = float(np.mean(diff ** 2))
    if mse == 0.0:
        psnr = None  # tak hingga (identik sempurna)
    else:
        psnr = float(20.0 * math.log10(255.0 / math.sqrt(mse)))

    channel_changed = np.abs(orig_np.astype(np.int16) - stego_np.astype(np.int16)) > 0
    modified_channels = int(np.sum(channel_changed))
    modified_pixels = int(np.sum(np.any(channel_changed, axis=2)))
    return mse, psnr, modified_channels, modified_pixels


def _make_diff_map(orig_np: np.ndarray, stego_np: np.ndarray) -> str:
    """Buat peta visualisasi piksel yang dimodifikasi LSB (diperjelas agar terlihat)."""
    changed_mask = np.any(orig_np != stego_np, axis=2)
    h, w = changed_mask.shape

    # Latar belakang versi grayscale gelap agar lokasi perubahan menonjol
    gray = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
    bg = (gray.astype(np.float32) * 0.22).astype(np.uint8)
    vis = np.stack([bg, bg, bg], axis=2)

    # Tandai piksel yang dimodifikasi dengan warna emerald/cyan terang
    vis[changed_mask] = np.array([16, 224, 155], dtype=np.uint8)

    # Jika area perubahan sangat kecil (pesan pendek), beri kotak tipis highlight
    ys, xs = np.where(changed_mask)
    if len(ys) > 0:
        y_max = int(np.max(ys))
        overlay_y = min(h - 1, max(y_max + 2, 4))
        cv2.line(vis, (0, overlay_y), (w - 1, overlay_y), (56, 189, 248), max(1, h // 180))

    return _pil_to_b64_png(Image.fromarray(vis))


def embed_message(image_bytes: bytes, secret_message: str) -> Dict[str, Any]:
    """Sisipkan pesan rahasia ke dalam gambar sampul menggunakan metode LSB."""
    if not secret_message:
        raise ValueError("Pesan rahasia tidak boleh kosong.")

    orig_img, img_format = _bytes_to_pil_rgb(image_bytes)
    orig_np = np.array(orig_img, dtype=np.uint8)
    height, width, _ = orig_np.shape

    payload_bytes = (secret_message + DELIMITER).encode("utf-8")
    bits = np.unpackbits(np.frombuffer(payload_bytes, dtype=np.uint8))

    flat_orig = orig_np.reshape(-1)
    if len(bits) > len(flat_orig):
        max_bytes = max(0, (len(flat_orig) // 8) - len(DELIMITER_BYTES))
        raise ValueError(
            f"Pesan terlalu panjang ({len(secret_message.encode('utf-8'))} byte). "
            f"Kapasitas maksimum gambar ini adalah {max_bytes} byte."
        )

    flat_stego = flat_orig.copy()
    flat_stego[: len(bits)] = (flat_stego[: len(bits)] & 0xFE) | bits
    stego_np = flat_stego.reshape(orig_np.shape)
    stego_img = Image.fromarray(stego_np, mode="RGB")

    # Simpan ke PNG lossless bytes
    stego_buf = io.BytesIO()
    stego_img.save(stego_buf, format="PNG")
    stego_png_bytes = stego_buf.getvalue()

    # Verifikasi baca ulang (round-trip) dari byte PNG yang sudah di-encode
    with Image.open(io.BytesIO(stego_png_bytes)) as verify_img:
        verify_np = np.array(verify_img.convert("RGB"), dtype=np.uint8)
    found, read_back, _ = _extract_from_array(verify_np)
    roundtrip_ok = found and (read_back == secret_message)

    mse, psnr, mod_channels, mod_pixels = _compute_metrics(orig_np, stego_np)
    msg_bytes = len(secret_message.encode("utf-8"))
    max_msg_bytes = max(0, (len(flat_orig) // 8) - len(DELIMITER_BYTES))
    used_percent = (len(payload_bytes) / (len(flat_orig) // 8)) * 100.0 if len(flat_orig) >= 8 else 100.0

    # Sampel biner 64 bit pertama untuk edukasi pengguna
    preview_bits = "".join(str(int(b)) for b in bits[:64])

    return {
        "width": width,
        "height": height,
        "original_format": img_format,
        "message": secret_message,
        "message_bytes": msg_bytes,
        "total_payload_bytes": len(payload_bytes),
        "total_bits_embedded": int(len(bits)),
        "max_message_bytes": max_msg_bytes,
        "capacity_used_percent": round(used_percent, 4),
        "mse": round(mse, 6),
        "psnr_db": None if psnr is None else round(psnr, 2),
        "psnr_display": "∞ (Identik)" if psnr is None else f"{psnr:.2f} dB",
        "modified_channels": mod_channels,
        "modified_pixels": mod_pixels,
        "total_pixels": width * height,
        "roundtrip_ok": roundtrip_ok,
        "read_back_message": read_back,
        "delimiter": DELIMITER,
        "binary_preview": preview_bits,
        "original_image_b64": _pil_to_b64_png(orig_img),
        "stego_image_b64": "data:image/png;base64," + base64.b64encode(stego_png_bytes).decode("ascii"),
        "diff_map_b64": _make_diff_map(orig_np, stego_np),
    }


def extract_message(image_bytes: bytes) -> Dict[str, Any]:
    """Ekstrak pesan rahasia LSB dari citra stego."""
    rgb, img_format = _bytes_to_pil_rgb(image_bytes)
    img_np = np.array(rgb, dtype=np.uint8)
    height, width, _ = img_np.shape

    found, decoded, byte_count = _extract_from_array(img_np)

    # Preview LSB bit stream awal (64 bit)
    flat = img_np.reshape(-1)
    sample_lsb = "".join(str(int(b)) for b in (flat[:64] & 1))

    warning = None
    if img_format in ("JPEG", "JPG", "WEBP"):
        warning = (
            f"Format gambar adalah {img_format} (lossy). Steganografi LSB membutuhkan "
            "format lossless seperti PNG agar bit pesan tidak rusak oleh kompresi."
        )

    return {
        "found": found,
        "message": decoded if found else "",
        "fallback_text": "[Pesan tidak ditemukan atau delimiter rusak]" if not found else decoded,
        "message_bytes": byte_count,
        "char_count": len(decoded) if found else 0,
        "word_count": len(decoded.split()) if (found and decoded.strip()) else 0,
        "delimiter": DELIMITER,
        "format": img_format,
        "width": width,
        "height": height,
        "total_pixels": width * height,
        "lsb_sample_bits": sample_lsb,
        "warning": warning,
        "preview_image_b64": _pil_to_b64_png(rgb),
    }
