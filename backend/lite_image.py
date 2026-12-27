"""Utilitas pengolahan citra ringan pure NumPy + Pillow (tanpa OpenCV)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def otsu_threshold(gray: np.ndarray) -> int:
    """Hitung ambang batas Otsu optimal dari citra grayscale uint8."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    if total == 0:
        return 127

    bins = np.arange(256, dtype=np.float64)
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    sum_total = float(np.dot(hist, bins))
    sum_bg = np.cumsum(hist * bins)

    valid = (weight_bg > 0) & (weight_fg > 0)
    if not np.any(valid):
        return 127

    mean_bg = sum_bg[valid] / weight_bg[valid]
    mean_fg = (sum_total - sum_bg[valid]) / weight_fg[valid]
    between_var = weight_bg[valid] * weight_fg[valid] * (mean_bg - mean_fg) ** 2
    valid_indices = np.nonzero(valid)[0]
    return int(valid_indices[int(np.argmax(between_var))])


def binarize_otsu(gray: np.ndarray, polarity: str = "auto", denoise: bool = False) -> np.ndarray:
    """Binarisasi Otsu dengan opsi auto-invert dan filter noise ringan."""
    if denoise:
        gray = np.array(Image.fromarray(gray).filter(ImageFilter.BoxBlur(1)), dtype=np.uint8)

    t = otsu_threshold(gray)
    if polarity == "light_bg":
        invert = True
    elif polarity == "dark_bg":
        invert = False
    else:
        invert = float(np.mean(gray)) > 127.0

    if invert:
        mask = (gray <= t).astype(np.uint8) * 255
    else:
        mask = (gray > t).astype(np.uint8) * 255

    if denoise:
        mask = morph_open_2x2(mask)
    return mask


def morph_open_2x2(mask: np.ndarray) -> np.ndarray:
    """Operasi morphological opening kernel 2x2 menggunakan NumPy murni."""
    b = mask > 0
    h, w = b.shape
    if h < 2 or w < 2:
        return mask
    # Erosi 2x2
    er = np.zeros_like(b)
    er[:-1, :-1] = b[:-1, :-1] & b[:-1, 1:] & b[1:, :-1] & b[1:, 1:]
    # Dilasi 2x2
    dl = np.zeros_like(b)
    dl[:-1, :-1] |= er[:-1, :-1]
    dl[:-1, 1:] |= er[:-1, :-1]
    dl[1:, :-1] |= er[:-1, :-1]
    dl[1:, 1:] |= er[:-1, :-1]
    return dl.astype(np.uint8) * 255


def find_external_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Cari bounding box komponen terhubung (8-connectivity) memakai Run-Length Union-Find.

    Sangat cepat untuk teks multikarakter tanpa membutuhkan cv2.findContours.
    """
    h, w = mask.shape
    row_runs: list[list[tuple[int, int, int]]] = []  # per baris: (x_start, x_end_excl, run_id)
    parents: list[int] = []
    bounds: list[list[int]] = []  # [min_x, min_y, max_x, max_y]

    def find(a: int) -> int:
        while parents[a] != a:
            parents[a] = parents[parents[a]]
            a = parents[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        parents[rb] = ra
        ba, bb = bounds[ra], bounds[rb]
        if bb[0] < ba[0]:
            ba[0] = bb[0]
        if bb[1] < ba[1]:
            ba[1] = bb[1]
        if bb[2] > ba[2]:
            ba[2] = bb[2]
        if bb[3] > ba[3]:
            ba[3] = bb[3]

    binary = mask > 0
    for y in range(h):
        row = binary[y]
        if not np.any(row):
            row_runs.append([])
            continue

        padded = np.empty(w + 2, dtype=np.bool_)
        padded[0] = False
        padded[-1] = False
        padded[1:-1] = row
        diff = np.diff(padded.view(np.int8))
        starts = np.nonzero(diff == 1)[0]
        ends = np.nonzero(diff == -1)[0]

        cur_runs: list[tuple[int, int, int]] = []
        prev_runs = row_runs[y - 1] if y > 0 else []
        pi = 0
        n_prev = len(prev_runs)

        for sx, ex in zip(starts.tolist(), ends.tolist()):
            rid = len(parents)
            parents.append(rid)
            bounds.append([sx, y, ex, y + 1])

            # 8-connectivity overlap: [sx - 1, ex + 1)
            while pi < n_prev and prev_runs[pi][1] < sx:
                pi += 1
            pj = pi
            while pj < n_prev and prev_runs[pj][0] <= ex:
                union(rid, prev_runs[pj][2])
                pj += 1
            cur_runs.append((sx, ex, rid))

        row_runs.append(cur_runs)

    # Kumpulkan root unik
    seen: set[int] = set()
    raw_boxes: list[tuple[int, int, int, int]] = []
    for rid in range(len(parents)):
        root = find(rid)
        if root in seen:
            continue
        seen.add(root)
        x0, y0, x1, y1 = bounds[root]
        raw_boxes.append((x0, y0, x1 - x0, y1 - y0))

    # Hapus box yang berada sepenuhnya di dalam box lain (meniru RETR_EXTERNAL)
    raw_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    external: list[tuple[int, int, int, int]] = []
    for b in raw_boxes:
        bx, by, bw, bh = b
        bx1, by1 = bx + bw, by + bh
        inside = False
        for o in external:
            ox, oy, ow, oh = o
            if bx >= ox and by >= oy and bx1 <= ox + ow and by1 <= oy + oh:
                inside = True
                break
        if not inside:
            external.append(b)
    return external


def _resize_bilinear_exact(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize identik dengan cv2.resize(INTER_LINEAR) tanpa pre-filter Pillow."""
    out_w, out_h = size
    in_h, in_w = img.shape
    if in_h == out_h and in_w == out_w:
        return img.astype(np.uint8)

    scale_y = in_h / out_h
    scale_x = in_w / out_w
    sy = (np.arange(out_h, dtype=np.float64) + 0.5) * scale_y - 0.5
    sx = (np.arange(out_w, dtype=np.float64) + 0.5) * scale_x - 0.5
    sy = np.clip(sy, 0.0, in_h - 1.0)
    sx = np.clip(sx, 0.0, in_w - 1.0)

    y0 = np.floor(sy).astype(np.int32)
    x0 = np.floor(sx).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (sy - y0)[:, None]
    wx = (sx - x0)[None, :]

    f = img.astype(np.float64)
    top = f[y0[:, None], x0[None, :]] * (1.0 - wx) + f[y0[:, None], x1[None, :]] * wx
    bot = f[y1[:, None], x0[None, :]] * (1.0 - wx) + f[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def pad_and_resize(roi: np.ndarray, size: tuple[int, int] = (32, 32)) -> np.ndarray:
    """Tambahkan padding proporsional dan ubah ukuran menjadi 32x32 (identik OpenCV)."""
    h, w = roi.shape
    pad = max(w, h) // 4
    padded = np.pad(roi, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
    return _resize_bilinear_exact(padded, size)
