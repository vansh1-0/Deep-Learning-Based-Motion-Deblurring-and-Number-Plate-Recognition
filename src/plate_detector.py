from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int
    track_id: int | None = None


class PlateDetector:
    def __init__(self, weights: str | Path, conf: float = 0.35, iou: float = 0.5, device: str = "cpu", imgsz: int = 640):
        self.model = YOLO(str(weights))
        self.conf = conf
        self.iou = iou
        self.device = device
        self.imgsz = imgsz

    def detect(self, frame: np.ndarray, track: bool = False) -> list[Detection]:
        if track:
            results = self.model.track(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, persist=True, tracker="bytetrack.yaml", verbose=False)
        else:
            results = self.model.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, verbose=False)
        if not results:
            return []
        result = results[0]
        if result.boxes is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        ids = result.boxes.id.cpu().numpy().astype(int) if result.boxes.id is not None else [None] * len(boxes)
        return [
            Detection(
                bbox=tuple(int(round(v)) for v in box),
                confidence=float(conf),
                class_id=int(cls),
                track_id=None if tid is None else int(tid),
            )
            for box, conf, cls, tid in zip(boxes, confs, classes, ids)
        ]
