

from __future__ import annotations

import cv2
import numpy as np

try:
    from skimage.feature import hog as _skimage_hog
    HAS_SKIMAGE = True
except ImportError:
    _skimage_hog = None
    HAS_SKIMAGE = False


def _hog_numpy(
    img_gray: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
    transform_sqrt: bool = True,
    visualize: bool = False,
):
    img = img_gray.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0

    if transform_sqrt:
        img = np.sqrt(np.maximum(img, 0.0))

    sy, sx = img.shape
    cx, cy = pixels_per_cell
    bx, by = cells_per_block

    # Gradien terpusat identik dengan skimage
    g_row = np.zeros_like(img)
    g_row[1:-1, :] = img[2:, :] - img[:-2, :]
    g_col = np.zeros_like(img)
    g_col[:, 1:-1] = img[:, 2:] - img[:, :-2]

    magnitude = np.hypot(g_col, g_row)
    orientation = np.rad2deg(np.arctan2(g_row, g_col)) % 180.0

    n_cells_row = sy // cy
    n_cells_col = sx // cx
    hist = np.zeros((n_cells_row, n_cells_col, orientations), dtype=np.float64)

    bin_width = 180.0 / orientations
    bin_idx = (orientation / bin_width).astype(np.int32) % orientations

    for r in range(n_cells_row):
        for c in range(n_cells_col):
            r0, r1 = r * cy, (r + 1) * cy
            c0, c1 = c * cx, (c + 1) * cx
            cell_mag = magnitude[r0:r1, c0:c1]
            cell_ori = bin_idx[r0:r1, c0:c1]
            for b in range(orientations):
                hist[r, c, b] = np.sum(cell_mag[cell_ori == b]) / (cx * cy)

    # Normalisasi blok L2-Hys
    n_blocks_row = n_cells_row - by + 1
    n_blocks_col = n_cells_col - bx + 1
    eps = 1e-5
    blocks = []

    for r in range(n_blocks_row):
        for c in range(n_blocks_col):
            block = hist[r : r + by, c : c + bx, :].ravel()
            out = block / np.sqrt(np.sum(block ** 2) + eps ** 2)
            out = np.minimum(out, 0.2)
            out = out / np.sqrt(np.sum(out ** 2) + eps ** 2)
            blocks.append(out)

    features = np.concatenate(blocks, axis=0)

    if not visualize:
        return features

    # Buat visualisasi garis gradien per sel
    vis = np.zeros((sy, sx), dtype=np.float64)
    radius = min(cx, cy) // 2 - 1
    for r in range(n_cells_row):
        for c in range(n_cells_col):
            center_y = r * cy + cy // 2
            center_x = c * cx + cx // 2
            for b in range(orientations):
                val = hist[r, c, b]
                if val <= 1e-6:
                    continue
                angle = np.deg2rad(b * bin_width + bin_width / 2.0 + 90.0)
                dx = int(round(radius * np.cos(angle)))
                dy = int(round(radius * np.sin(angle)))
                p1 = (center_x - dx, center_y - dy)
                p2 = (center_x + dx, center_y + dy)
                cv2.line(vis, p1, p2, float(val), 1)

    return features, vis


def extract_hog_features(img_gray: np.ndarray, visualize: bool = False):
    if HAS_SKIMAGE and _skimage_hog is not None:
        return _skimage_hog(
            img_gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
            visualize=visualize,
        )
    return _hog_numpy(
        img_gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        transform_sqrt=True,
        visualize=visualize,
    )
