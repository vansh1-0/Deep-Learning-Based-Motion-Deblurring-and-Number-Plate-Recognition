import numpy as np
import cv2

from src.frame_quality import quality_score
from src.ocr_consensus import consensus
from src.ocr_engine import OCRPrediction


def test_quality_returns_bounded_score():
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 80), (300, 120), (255, 255, 255), -1)
    q = quality_score(frame, (100, 80, 300, 120), 0.9, {
        "min_plate_area_ratio": 0.0005,
        "ideal_plate_area_ratio": 0.02,
        "min_aspect_ratio": 1.5,
        "max_aspect_ratio": 8.0,
        "weights": {"detection": .24, "sharpness": .25, "size": .16, "contrast": .10, "exposure": .08, "geometry": .07, "ocr": .10},
    })
    assert 0 <= q.overall_score <= 1


def test_consensus_prefers_temporal_support():
    preds = [
        OCRPrediction("ABC1234", .8, "original"),
        OCRPrediction("ABC1234", .9, "clahe"),
        OCRPrediction("A8C1234", .95, "original"),
    ]
    result = consensus(preds, similarity_threshold=.85, min_support=2)
    assert result.text == "ABC1234"
    assert result.support >= 2
