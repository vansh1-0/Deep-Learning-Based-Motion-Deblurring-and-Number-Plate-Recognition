from __future__ import annotations

import cv2
import numpy as np


def crop_with_padding(frame: np.ndarray, bbox: tuple[int, int, int, int], pad_ratio: float = 0.06) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * pad_ratio), int(bh * pad_ratio)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)
    return frame[y1:y2, x1:x2].copy()


def variants(crop: np.ndarray) -> dict[str, np.ndarray]:
    if crop is None or crop.size == 0:
        return {}
    up = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    denoise = cv2.bilateralFilter(clahe, 7, 50, 50)
    blur = cv2.GaussianBlur(denoise, (0, 0), 1.0)
    sharp = cv2.addWeighted(denoise, 1.5, blur, -0.5, 0)
    adaptive = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7)
    otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return {
        "original_upscaled": up,
        "clahe": clahe,
        "sharpened": sharp,
        "adaptive": adaptive,
        "otsu": otsu,
    }
