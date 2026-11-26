from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import cv2
import numpy as np


@dataclass
class OCRPrediction:
    text: str
    confidence: float
    variant: str


class OCREngine:
    def __init__(self, backend: str = "easyocr", languages: list[str] | None = None, allowlist: str | None = None, gpu: bool = False):
        self.backend = backend.lower()
        self.allowlist = allowlist
        self.reader = None
        if self.backend == "easyocr":
            import easyocr
            self.reader = easyocr.Reader(languages or ["en"], gpu=gpu, verbose=False)
        elif self.backend == "tesseract":
            import pytesseract
            self.reader = pytesseract
        elif self.backend == "paddleocr":
            from paddleocr import PaddleOCR
            self.reader = PaddleOCR(lang=(languages or ["en"])[0])
        else:
            raise ValueError(f"Unsupported OCR backend: {backend}")

    @staticmethod
    def clean(text: str) -> str:
        return re.sub(r"[^A-Za-z0-9]", "", text or "").upper()

    def recognize(self, image: np.ndarray) -> list[OCRPrediction]:
        if image is None or image.size == 0:
            return []
        if self.backend == "easyocr":
            result = self.reader.readtext(image, detail=1, paragraph=False, allowlist=self.allowlist)
            return [OCRPrediction(self.clean(item[1]), float(item[2]), "raw") for item in result if len(item) >= 3]
        if self.backend == "tesseract":
            import pytesseract
            config = "--psm 7"
            if self.allowlist:
                config += f" -c tessedit_char_whitelist={self.allowlist}"
            data = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
            preds = []
            for text, conf in zip(data["text"], data["conf"]):
                try:
                    c = float(conf) / 100.0
                except ValueError:
                    continue
                t = self.clean(text)
                if t:
                    preds.append(OCRPrediction(t, c, "raw"))
            return preds
        # PaddleOCR 3.x API can evolve; this adapter supports the common result shapes.
        output = self.reader.predict(image)
        preds: list[OCRPrediction] = []
        for result in output:
            data = getattr(result, "json", None)
            if callable(data):
                data = data()
            if isinstance(data, str):
                import json
                data = json.loads(data)
            if isinstance(data, dict):
                payload = data.get("res", data)
                texts = payload.get("rec_texts", []) if isinstance(payload, dict) else []
                scores = payload.get("rec_scores", []) if isinstance(payload, dict) else []
                for t, s in zip(texts, scores):
                    preds.append(OCRPrediction(self.clean(str(t)), float(s), "raw"))
        return preds

    def best_prediction(self, image: np.ndarray, variant_name: str = "raw") -> OCRPrediction | None:
        preds = self.recognize(image)
        if not preds:
            return None
        best = max(preds, key=lambda p: p.confidence)
        best.variant = variant_name
        return best
