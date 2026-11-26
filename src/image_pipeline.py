from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json

import cv2

from .config import AppConfig
from .ocr_consensus import consensus
from .ocr_engine import OCREngine, OCRPrediction
from .plate_detector import PlateDetector
from .preprocessing import crop_with_padding, variants
from .visualization import save_result_visualization


class ANPRImagePipeline:
    def __init__(self, config_path: str = "config.yaml", weights: str | None = None, ocr_backend: str | None = None):
        self.cfg = AppConfig.load(config_path)
        self.out = self.cfg.path("paths", "output_root")
        detector_weights = weights or str(self.cfg.path("paths", "detector_weights"))
        if not Path(detector_weights).exists() and detector_weights == str(self.cfg.path("paths", "detector_weights")):
            raise FileNotFoundError(
                f"Detector weights not found at {detector_weights}. Train first with scripts/train_detector.py "
                "or pass --weights to a compatible .pt model."
            )
        device = self.cfg.device()
        self.detector = PlateDetector(
            detector_weights,
            conf=float(self.cfg.get("detector", "confidence_threshold", default=0.35)),
            iou=float(self.cfg.get("detector", "iou_threshold", default=0.5)),
            device=device,
            imgsz=int(self.cfg.get("detector", "image_size", default=640)),
        )
        self.ocr = OCREngine(
            backend=ocr_backend or self.cfg.get("ocr", "backend", default="easyocr"),
            languages=self.cfg.get("ocr", "languages", default=["en"]),
            allowlist=self.cfg.get("ocr", "allowlist", default=None),
            gpu=device != "cpu",
        )

    def _ocr_crop(self, crop) -> list[OCRPrediction]:
        predictions = self.ocr.recognize(crop)
        for prediction in predictions:
            prediction.variant = "original"
        if self.cfg.get("ocr", "use_preprocessing_variants", default=True):
            for name, image in variants(crop).items():
                for prediction in self.ocr.recognize(image):
                    prediction.variant = name
                    predictions.append(prediction)
        return predictions

    def run(self, image_path: str) -> list[dict]:
        image = Path(image_path)
        if not image.exists():
            raise FileNotFoundError(image)
        frame = cv2.imread(str(image))
        if frame is None:
            raise ValueError(f"Could not open image: {image}")

        crop_dir = self.out / "image_crops"
        result_dir = self.out / "image_results"
        visualization_dir = self.out / "image_visualizations"
        for directory in (crop_dir, result_dir, visualization_dir):
            directory.mkdir(parents=True, exist_ok=True)

        detections = self.detector.detect(frame, track=False)
        results: list[dict] = []
        for index, detection in enumerate(detections):
            crop = crop_with_padding(frame, detection.bbox)
            predictions = self._ocr_crop(crop)
            result = consensus(
                predictions,
                similarity_threshold=float(self.cfg.get("consensus", "similarity_threshold", default=0.72)),
                min_support=1,
                confidence_power=float(self.cfg.get("consensus", "confidence_power", default=2.0)),
            )
            enhanced, enhancement_method = crop.copy(), "not_needed"
            crop_path = crop_dir / f"{image.stem}_plate_{index + 1}.jpg"
            visualization_path = visualization_dir / f"{image.stem}_result.jpg"
            cv2.imwrite(str(crop_path), crop)
            save_result_visualization(
                frame, detection.bbox, result.text, result.confidence, 0, 0.0,
                crop, enhanced, visualization_path,
            )
            results.append({
                "plate": result.text,
                "ocr_confidence": float(result.confidence),
                "detection_confidence": float(detection.confidence),
                "bbox": list(detection.bbox),
                "support": int(result.support),
                "status": "recognized" if result.text else "plate_detected_but_ocr_failed",
                "enhancement_method": enhancement_method,
                "predictions": [asdict(prediction) for prediction in predictions],
                "paths": {
                    "original_crop": str(crop_path),
                    "visualization": str(visualization_path),
                },
            })

        output = {"image": str(image.resolve()), "detections": results}
        (result_dir / f"{image.stem}.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
        return results
