"""Recovery metrics used by the synthetic experiments."""

from __future__ import annotations

import numpy as np


def _safe_norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x))


def relative_error(estimate: np.ndarray, target: np.ndarray) -> float:
    """``||estimate - target|| / ||target||``."""

    denom = _safe_norm(target)
    if denom == 0.0:
        return float(_safe_norm(estimate))
    return float(_safe_norm(estimate - target) / denom)


def cosine_similarity(estimate: np.ndarray, target: np.ndarray) -> float:
    denom = _safe_norm(estimate) * _safe_norm(target)
    if denom == 0.0:
        return 0.0
    return float(np.dot(estimate, target) / denom)


def support_f1(
    estimate: np.ndarray,
    true_support: np.ndarray,
    sparsity: int,
) -> float:
    """F1 between the top-``s`` entries of the estimate and the true support."""

    d = estimate.size
    if sparsity >= d:
        return 1.0
    if sparsity <= 0:
        return 0.0
    predicted = np.argsort(np.abs(estimate))[-sparsity:]
    true = np.asarray(true_support, dtype=np.int64)
    hits = len(set(predicted.tolist()) & set(true.tolist()))
    if hits == 0:
        return 0.0
    precision = hits / sparsity
    recall = hits / sparsity
    return float(2.0 * precision * recall / (precision + recall))


def recovery_metrics(
    estimate: np.ndarray,
    target: np.ndarray,
    true_support: np.ndarray,
    sparsity: int,
) -> dict[str, float]:
    cos = cosine_similarity(estimate, target)
    return {
        "rel_err": relative_error(estimate, target),
        "cosine": cos,
        "exact": float(cos > 0.9),
        "support_f1": support_f1(estimate, true_support, sparsity),
    }
