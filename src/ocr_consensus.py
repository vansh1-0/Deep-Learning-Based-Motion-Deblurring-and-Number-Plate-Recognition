from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from collections import defaultdict

from .ocr_engine import OCRPrediction


@dataclass
class ConsensusResult:
    text: str | None
    confidence: float
    support: int
    members: list[OCRPrediction]


def normalized_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def consensus(predictions: list[OCRPrediction], similarity_threshold: float = 0.72, min_support: int = 2, confidence_power: float = 2.0) -> ConsensusResult:
    preds = [p for p in predictions if p.text]
    if not preds:
        return ConsensusResult(None, 0.0, 0, [])
    clusters: list[list[OCRPrediction]] = []
    for pred in preds:
        best_cluster = None
        best_sim = 0.0
        for cluster in clusters:
            representative = max(cluster, key=lambda p: p.confidence).text
            sim = normalized_similarity(pred.text, representative)
            if sim >= similarity_threshold and sim > best_sim:
                best_cluster, best_sim = cluster, sim
        if best_cluster is None:
            clusters.append([pred])
        else:
            best_cluster.append(pred)

    def cluster_score(cluster: list[OCRPrediction]) -> float:
        return sum(max(0.0, p.confidence) ** confidence_power for p in cluster) * (1 + 0.15 * max(0, len(cluster) - 1))

    def representative_score(candidate: OCRPrediction, cluster: list[OCRPrediction]) -> float:
        # Prefer a string supported by the whole cluster rather than simply the
        # single highest-confidence OCR result. This suppresses one-character
        # confusions such as B/8 when the same text appears repeatedly.
        return sum((max(0.0, p.confidence) ** confidence_power) * normalized_similarity(candidate.text, p.text) for p in cluster)

    chosen = max(clusters, key=cluster_score)
    representative = max(chosen, key=lambda p: representative_score(p, chosen)).text
    if len(chosen) >= min_support:
        return ConsensusResult(representative, min(1.0, cluster_score(chosen) / max(1.0, len(chosen))), len(chosen), chosen)
    # With insufficient temporal support, still return only a single high-confidence result.
    best = max(preds, key=lambda p: p.confidence)
    return ConsensusResult(best.text, best.confidence * 0.85, 1, [best])
