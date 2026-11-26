from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import cv2
import numpy as np


@dataclass
class QualityMetrics:
    blur_score: float
    sharpness_score: float
    contrast_score: float
    exposure_score: float
    plate_area_ratio: float
    aspect_ratio_score: float
    normalized_sharpness: float
    normalized_size: float
    overall_score: float
    readable: bool

    def to_dict(self) -> dict:
        return asdict(self)


def variance_of_laplacian(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def tenengrad(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def quality_score(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    detection_conf: float,
    cfg: dict,
    ocr_score: float = 0.0,
) -> QualityMetrics:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return QualityMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, False)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = variance_of_laplacian(gray)
    sharp = tenengrad(gray)
    contrast = float(np.std(gray))
    mean = float(np.mean(gray))
    exposure = _clip01(1.0 - abs(mean - 127.5) / 127.5)
    area_ratio = crop.shape[0] * crop.shape[1] / max(1, h * w)
    ar = crop.shape[1] / max(1, crop.shape[0])
    min_ar = float(cfg.get("min_aspect_ratio", 1.5))
    max_ar = float(cfg.get("max_aspect_ratio", 8.0))
    if min_ar <= ar <= max_ar:
        geometry = 1.0
    elif ar < min_ar:
        geometry = _clip01(ar / min_ar)
    else:
        geometry = _clip01(max_ar / ar)

    # Robust saturation rather than an absolute sharpness scale.
    sharp_ref = float(cfg.get("sharpness_reference", 350.0))
    sharp_norm = _clip01(math.log1p(max(0.0, blur)) / math.log1p(sharp_ref))
    ideal_area = float(cfg.get("ideal_plate_area_ratio", 0.02))
    min_area = float(cfg.get("min_plate_area_ratio", 0.0008))
    size_norm = _clip01(math.sqrt(max(0.0, area_ratio) / ideal_area))
    if area_ratio < min_area:
        size_norm *= area_ratio / max(min_area, 1e-9)
    contrast_norm = _clip01(contrast / 64.0)

    weights = cfg.get("weights", {})
    score = (
        float(weights.get("detection", 0.24)) * _clip01(detection_conf)
        + float(weights.get("sharpness", 0.25)) * sharp_norm
        + float(weights.get("size", 0.16)) * size_norm
        + float(weights.get("contrast", 0.10)) * contrast_norm
        + float(weights.get("exposure", 0.08)) * exposure
        + float(weights.get("geometry", 0.07)) * geometry
        + float(weights.get("ocr", 0.10)) * _clip01(ocr_score)
    )
    readable = (
        blur >= float(cfg.get("blur_threshold_good", 120.0))
        and area_ratio >= min_area
        and geometry >= 0.5
        and score >= 0.62
    )
    return QualityMetrics(
        blur_score=blur,
        sharpness_score=sharp,
        contrast_score=contrast,
        exposure_score=exposure,
        plate_area_ratio=area_ratio,
        aspect_ratio_score=geometry,
        normalized_sharpness=sharp_norm,
        normalized_size=size_norm,
        overall_score=_clip01(score),
        readable=readable,
    )
