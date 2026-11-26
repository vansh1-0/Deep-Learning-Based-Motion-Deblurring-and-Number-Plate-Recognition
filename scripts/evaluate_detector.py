from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO
from src.config import AppConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = AppConfig.load(args.config)
    weights = args.weights or str(cfg.path("paths", "detector_weights"))
    data = args.data or str(cfg.path("paths", "prepared_root") / "dataset.yaml")
    model = YOLO(weights)
    metrics = model.val(
        data=data,
        imgsz=cfg.get("training", "image_size", default=640),
        iou=cfg.get("detector", "iou_threshold", default=0.50),
        conf=cfg.get("detector", "confidence_threshold", default=0.35),
        device=args.device or cfg.device(),
        plots=True,
    )
    print({
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    })


if __name__ == "__main__":
    main()
