from __future__ import annotations

import argparse
import json
import sys

from src.pipeline import ANPRPipeline
from src.image_pipeline import ANPRImagePipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="ANPR for videos and still images")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="Input vehicle video")
    source.add_argument("--image", help="Input vehicle image")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default=None, help="Trained detector .pt path")
    parser.add_argument("--output", default=None, help="Reserved for compatibility; output root is configured in config.yaml")
    parser.add_argument("--ocr", default=None, choices=["easyocr", "tesseract", "paddleocr"])
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--sample-rate", type=int, default=None)
    args = parser.parse_args()

    # CLI overrides are applied by creating a temporary config only when needed.
    if args.conf is not None or args.sample_rate is not None:
        import yaml
        from pathlib import Path
        cfg_path = Path(args.config)
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if args.conf is not None:
            data.setdefault("detector", {})["confidence_threshold"] = args.conf
        if args.sample_rate is not None:
            data.setdefault("video", {})["sample_rate"] = args.sample_rate
        temp = cfg_path.with_name(".runtime_config.yaml")
        temp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        config_path = str(temp)
    else:
        config_path = args.config

    try:
        if args.image:
            pipeline = ANPRImagePipeline(config_path=config_path, weights=args.weights, ocr_backend=args.ocr)
            results = pipeline.run(args.image)
        else:
            pipeline = ANPRPipeline(config_path=config_path, weights=args.weights, ocr_backend=args.ocr)
            results = pipeline.run(args.video)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if 'temp' in locals() and temp.exists():
            temp.unlink(missing_ok=True)

    print("=" * 58)
    print("ANPR RESULT")
    print("=" * 58)
    for result in results:
        print(f"Track               : {result.get('track_id', '-')}")
        print(f"Plate Number        : {result.get('plate') or 'UNREADABLE'}")
        print(f"OCR Confidence      : {result.get('ocr_confidence', 0):.3f}")
        print(f"Detection Confidence: {result.get('detection_confidence', 0):.3f}")
        if args.video:
            print(f"Best Frame          : {result.get('frame_index')}")
            print(f"Timestamp            : {result.get('timestamp', 0):.2f}s")
            print(f"Blur Score          : {result.get('blur_score', 0):.2f}")
            print(f"Overall Score       : {result.get('overall_score', 0):.3f}")
        print(f"Status              : {result.get('status')}")
        print(f"Original Crop       : {result.get('paths', {}).get('original_crop')}")
        print(f"Enhanced Crop       : {result.get('paths', {}).get('enhanced_crop')}")
        print(f"Visualization       : {result.get('paths', {}).get('visualization')}")
        print("-" * 58)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
