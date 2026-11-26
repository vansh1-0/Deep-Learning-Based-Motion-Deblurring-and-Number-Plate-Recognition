from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import time

import cv2

from .config import AppConfig
from .enhancement import PlateEnhancer
from .frame_quality import quality_score
from .ocr_consensus import consensus
from .ocr_engine import OCREngine, OCRPrediction
from .plate_detector import PlateDetector, Detection
from .preprocessing import crop_with_padding, variants
from .visualization import save_result_visualization


@dataclass
class Candidate:
    track_id: int
    frame_index: int
    timestamp: float
    bbox: tuple[int, int, int, int]
    detection_confidence: float
    blur_score: float
    sharpness_score: float
    contrast_score: float
    exposure_score: float
    plate_area_ratio: float
    aspect_ratio_score: float
    overall_score: float
    ocr_text: str | None = None
    ocr_confidence: float = 0.0
    ocr_variant: str | None = None
    ocr_predictions: list[dict] | None = None
    frame_path: str | None = None
    crop_path: str | None = None
    enhanced_path: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class ANPRPipeline:
    def __init__(self, config_path: str = "config.yaml", weights: str | None = None, ocr_backend: str | None = None):
        self.cfg = AppConfig.load(config_path)
        self.out = self.cfg.path("paths", "output_root")
        self.out.mkdir(parents=True, exist_ok=True)
        detector_weights = weights or str(self.cfg.path("paths", "detector_weights"))
        if not Path(detector_weights).exists() and detector_weights == str(self.cfg.path("paths", "detector_weights")):
            raise FileNotFoundError(
                f"Detector weights not found at {detector_weights}. Train first with scripts/train_detector.py "
                "or pass --weights to a compatible .pt model."
            )
        self.detector = PlateDetector(
            detector_weights,
            conf=float(self.cfg.get("detector", "confidence_threshold", default=0.35)),
            iou=float(self.cfg.get("detector", "iou_threshold", default=0.5)),
            device=self.cfg.device(),
            imgsz=int(self.cfg.get("detector", "image_size", default=640)),
        )
        backend = ocr_backend or self.cfg.get("ocr", "backend", default="easyocr")
        self.ocr = OCREngine(
            backend=backend,
            languages=self.cfg.get("ocr", "languages", default=["en"]),
            allowlist=self.cfg.get("ocr", "allowlist", default=None),
            gpu=self.cfg.device() != "cpu",
        )
        enhancement_cfg = dict(self.cfg.get("enhancement", default={}) or {})
        enhancement_cfg["weights_dir"] = str(self.cfg.path("paths", "restoration_weights"))
        self.enhancer = PlateEnhancer(enhancement_cfg, device=self.cfg.device())

    @staticmethod
    def _time_string(seconds: float) -> str:
        return f"{seconds:.2f}s"

    def _read_sampled_frames(self, video_path: str):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_rate = max(1, int(self.cfg.get("video", "sample_rate", default=5)))
        max_frames = int(self.cfg.get("video", "max_frames", default=1000))
        index = 0
        processed = 0
        try:
            while processed < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % sample_rate == 0:
                    target_w = int(self.cfg.get("video", "resize_width", default=1280))
                    if target_w > 0 and frame.shape[1] > target_w:
                        scale = target_w / frame.shape[1]
                        frame = cv2.resize(frame, (target_w, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                    yield index, index / fps, frame
                    processed += 1
                index += 1
        finally:
            cap.release()

    def _ocr_crop(self, crop, include_variants=True) -> list[OCRPrediction]:
        preds: list[OCRPrediction] = []
        raw = self.ocr.recognize(crop)
        for p in raw:
            p.variant = "original"
            preds.append(p)
        if include_variants:
            for name, image in variants(crop).items():
                for p in self.ocr.recognize(image):
                    p.variant = name
                    preds.append(p)
        return preds

    def run(self, video_path: str) -> list[dict]:
        video = Path(video_path)
        if not video.exists():
            raise FileNotFoundError(video)
        frame_dir = self.out / "frames"
        plate_dir = self.out / "plates"
        enhanced_dir = self.out / "enhanced"
        vis_dir = self.out / "visualizations"
        result_dir = self.out / "results"
        for p in (frame_dir, plate_dir, enhanced_dir, vis_dir, result_dir):
            p.mkdir(parents=True, exist_ok=True)

        candidates: list[Candidate] = []
        start = time.perf_counter()
        frame_count = 0
        for frame_index, timestamp, frame in self._read_sampled_frames(str(video)):
            frame_count += 1
            detections = self.detector.detect(frame, track=True)
            for det in detections:
                track_id = det.track_id if det.track_id is not None else 0
                q = quality_score(frame, det.bbox, det.confidence, self.cfg.get("frame_quality", default={}) or {})
                cand = Candidate(
                    track_id=track_id,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    bbox=det.bbox,
                    detection_confidence=det.confidence,
                    blur_score=q.blur_score,
                    sharpness_score=q.sharpness_score,
                    contrast_score=q.contrast_score,
                    exposure_score=q.exposure_score,
                    plate_area_ratio=q.plate_area_ratio,
                    aspect_ratio_score=q.aspect_ratio_score,
                    overall_score=q.overall_score,
                )
                candidates.append(cand)

        if not candidates:
            result = [{"plate": None, "status": "no_plate_detected", "message": "No license plate detection was found in the sampled video."}]
            (result_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            return result

        # OCR only on the strongest candidates to control compute cost.
        top_k = int(self.cfg.get("ocr", "run_on_top_k_frames", default=12))
        per_track: dict[int, list[Candidate]] = {}
        for c in candidates:
            per_track.setdefault(c.track_id, []).append(c)
        ocr_predictions_by_track: dict[int, list[OCRPrediction]] = {}
        for track_id, items in per_track.items():
            items.sort(key=lambda x: x.overall_score, reverse=True)
            for cand in items[:top_k]:
                # Re-read the source frame via a direct seek to avoid retaining all video frames.
                cap = cv2.VideoCapture(str(video))
                cap.set(cv2.CAP_PROP_POS_FRAMES, cand.frame_index)
                ok, frame = cap.read()
                cap.release()
                if not ok:
                    continue
                crop = crop_with_padding(frame, cand.bbox)
                preds = self._ocr_crop(crop, include_variants=bool(self.cfg.get("ocr", "use_preprocessing_variants", default=True)))
                if preds:
                    best = max(preds, key=lambda p: p.confidence)
                    cand.ocr_text = best.text
                    cand.ocr_confidence = best.confidence
                    cand.ocr_variant = best.variant
                    cand.ocr_predictions = [asdict(p) for p in preds]
                    # Re-score candidate with OCR confidence.
                    qcfg = self.cfg.get("frame_quality", default={}) or {}
                    weights = qcfg.get("weights", {})
                    cand.overall_score = min(1.0, cand.overall_score + float(weights.get("ocr", 0.10)) * best.confidence)
                    ocr_predictions_by_track.setdefault(track_id, []).extend(preds)

        final_results: list[dict] = []
        for track_id, items in per_track.items():
            items.sort(key=lambda x: x.overall_score, reverse=True)
            best = items[0]
            # Temporal consensus across all OCR observations for this track.
            preds = ocr_predictions_by_track.get(track_id, [])
            cons = consensus(
                preds,
                similarity_threshold=float(self.cfg.get("consensus", "similarity_threshold", default=0.72)),
                min_support=int(self.cfg.get("consensus", "min_support", default=2)),
                confidence_power=float(self.cfg.get("consensus", "confidence_power", default=2.0)),
            )

            # If the best candidate is not sufficiently readable, apply restoration to that candidate.
            good_threshold = float(self.cfg.get("enhancement", "trigger_threshold", default=0.62))
            cap = cv2.VideoCapture(str(video))
            cap.set(cv2.CAP_PROP_POS_FRAMES, best.frame_index)
            ok, best_frame = cap.read()
            cap.release()
            if not ok:
                continue
            crop = crop_with_padding(best_frame, best.bbox)
            enhanced = crop.copy()
            enhancement_method = "not_needed"
            enhanced_pred = None
            if bool(self.cfg.get("enhancement", "enabled", default=True)) and best.overall_score < good_threshold:
                enhanced, enhancement_method = self.enhancer.enhance(crop)
                enhanced_pred = self.ocr.best_prediction(enhanced, "enhanced")
                # Enhancement is accepted only if it improves OCR confidence and produces a plausible text.
                if enhanced_pred and (best.ocr_confidence <= 0 or enhanced_pred.confidence > best.ocr_confidence + 0.03):
                    best.ocr_text = enhanced_pred.text
                    best.ocr_confidence = enhanced_pred.confidence
                    best.ocr_variant = "enhanced"
                    ocr_predictions_by_track.setdefault(track_id, []).append(enhanced_pred)
                    cons = consensus(
                        ocr_predictions_by_track[track_id],
                        similarity_threshold=float(self.cfg.get("consensus", "similarity_threshold", default=0.72)),
                        min_support=int(self.cfg.get("consensus", "min_support", default=2)),
                        confidence_power=float(self.cfg.get("consensus", "confidence_power", default=2.0)),
                    )
                else:
                    enhanced = crop.copy()
                    enhancement_method = "rejected_for_ocr"

            frame_path = frame_dir / f"track_{track_id}_frame_{best.frame_index}.jpg"
            crop_path = plate_dir / f"track_{track_id}_frame_{best.frame_index}.jpg"
            enhanced_path = enhanced_dir / f"track_{track_id}_frame_{best.frame_index}_{enhancement_method}.jpg"
            cv2.imwrite(str(frame_path), best_frame)
            cv2.imwrite(str(crop_path), crop)
            cv2.imwrite(str(enhanced_path), enhanced)
            best.frame_path, best.crop_path, best.enhanced_path = map(str, (frame_path, crop_path, enhanced_path))

            final_text = cons.text or best.ocr_text
            final_conf = cons.confidence if cons.text else best.ocr_confidence
            readable = best.overall_score >= good_threshold and bool(final_text)
            if not final_text:
                status = "plate_detected_but_ocr_failed"
            elif not readable:
                status = "best_effort_ocr_low_quality"
            else:
                status = "recognized"

            vis_path = vis_dir / f"track_{track_id}_result.jpg"
            save_result_visualization(best_frame, best.bbox, final_text, final_conf, best.frame_index, best.timestamp, crop, enhanced, vis_path)
            final_results.append({
                "track_id": track_id,
                "plate": final_text,
                "ocr_confidence": float(final_conf),
                "detection_confidence": float(best.detection_confidence),
                "frame_index": int(best.frame_index),
                "timestamp": float(best.timestamp),
                "blur_score": float(best.blur_score),
                "overall_score": float(best.overall_score),
                "status": status,
                "enhancement_method": enhancement_method,
                "support": int(cons.support),
                "paths": {
                    "best_frame": str(frame_path),
                    "original_crop": str(crop_path),
                    "enhanced_crop": str(enhanced_path),
                    "visualization": str(vis_path),
                },
            })

        elapsed = time.perf_counter() - start
        results = {
            "video": str(video.resolve()),
            "sampled_frames": frame_count,
            "elapsed_seconds": elapsed,
            "sampled_fps": frame_count / elapsed if elapsed else None,
            "results": final_results,
            "candidate_count": len(candidates),
            "candidates": [c.to_dict() for c in candidates],
        }
        (result_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        return final_results
