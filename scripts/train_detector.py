from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO

from src.config import AppConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = AppConfig.load(args.config)
    data = args.data or str(cfg.path("paths", "prepared_root") / "dataset.yaml")
    model_name = args.model or cfg.get("training", "model", default="yolo26n.pt")
    model = YOLO(model_name)
    results = model.train(
        data=data,
        epochs=args.epochs or cfg.get("training", "epochs", default=80),
        imgsz=cfg.get("training", "image_size", default=640),
        batch=cfg.get("training", "batch", default=-1),
        patience=cfg.get("training", "patience", default=20),
        workers=cfg.get("training", "workers", default=4),
        project=cfg.get("training", "project", default="runs/detect"),
        name=cfg.get("training", "name", default="license_plate_yolo26n"),
        device=args.device or cfg.device(),
        seed=cfg.get("seed", default=42),
        pretrained=True,
    )
    print(results)


if __name__ == "__main__":
    main()
