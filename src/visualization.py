from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np


def save_result_visualization(frame: np.ndarray, bbox: tuple[int, int, int, int], plate_text: str | None, confidence: float, frame_index: int, timestamp: float, crop: np.ndarray, enhanced: np.ndarray, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    annotated = frame.copy()
    x1, y1, x2, y2 = bbox
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
    label = f"{plate_text or 'UNREADABLE'} | {confidence:.2f}"
    cv2.putText(annotated, label, (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated, f"frame={frame_index} time={timestamp:.2f}s", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    def fit(img: np.ndarray, width: int = 520) -> np.ndarray:
        if img is None or img.size == 0:
            return np.zeros((200, width, 3), dtype=np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        scale = width / img.shape[1]
        return cv2.resize(img, (width, max(1, int(img.shape[0] * scale))))

    a = fit(annotated, 900)
    c = fit(crop, 520)
    e = fit(enhanced, 520)
    top_h = a.shape[0]
    canvas = np.ones((top_h + max(c.shape[0], e.shape[0]) + 70, a.shape[1], 3), dtype=np.uint8) * 245
    canvas[:top_h, :a.shape[1]] = a
    y = top_h + 35
    canvas[y:y + c.shape[0], :c.shape[1]] = c
    canvas[y:y + e.shape[0], a.shape[1] - e.shape[1]:] = e
    cv2.putText(canvas, "Original plate crop", (10, top_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2)
    cv2.putText(canvas, "Enhanced/preprocessed", (a.shape[1] - e.shape[1], top_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2)
    cv2.imwrite(str(output), canvas)
