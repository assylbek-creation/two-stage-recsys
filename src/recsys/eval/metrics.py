"""Ranking metrics with binary relevance.

Conventions:
- `predicted` is an ordered list; duplicates count once (at their first position).
- MAP@K follows the H&M Kaggle definition: AP is normalised by min(|actual|, K).
- Users present in the ground truth but missing from predictions score 0, so a model cannot
  look better by skipping hard users.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def _dedupe(predicted: Sequence[int], k: int) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for p in predicted:
        if p not in seen:
            seen.add(p)
            out.append(p)
            if len(out) == k:
                break
    return out


def recall_at_k(actual: Iterable[int], predicted: Sequence[int], k: int) -> float:
    actual = set(actual)
    if not actual:
        return 0.0
    return len(actual.intersection(_dedupe(predicted, k))) / len(actual)


def precision_at_k(actual: Iterable[int], predicted: Sequence[int], k: int) -> float:
    actual = set(actual)
    return len(actual.intersection(_dedupe(predicted, k))) / k


def ndcg_at_k(actual: Iterable[int], predicted: Sequence[int], k: int) -> float:
    actual = set(actual)
    if not actual:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, p in enumerate(_dedupe(predicted, k)) if p in actual)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(actual), k)))
    return dcg / idcg


def ap_at_k(actual: Iterable[int], predicted: Sequence[int], k: int) -> float:
    actual = set(actual)
    if not actual:
        return 0.0
    hits, score = 0, 0.0
    for i, p in enumerate(_dedupe(predicted, k)):
        if p in actual:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(actual), k)


METRICS = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "ndcg": ndcg_at_k,
    "map": ap_at_k,
}


def evaluate(
    ground_truth: Mapping[int, Iterable[int]],
    predictions: Mapping[int, Sequence[int]],
    metrics: Mapping[str, Sequence[int]],
) -> dict[str, float]:
    """Average each metric@k over all users in `ground_truth`.

    metrics: e.g. {"recall": [12, 100], "map": [12]}
    returns: {"recall@12": ..., "recall@100": ..., "map@12": ...}
    """
    if not ground_truth:
        raise ValueError("empty ground truth")
    totals = {f"{name}@{k}": 0.0 for name, ks in metrics.items() for k in ks}
    for user, actual in ground_truth.items():
        actual = set(actual)
        predicted = predictions.get(user, [])
        for name, ks in metrics.items():
            fn = METRICS[name]
            for k in ks:
                totals[f"{name}@{k}"] += fn(actual, predicted, k)
    n = len(ground_truth)
    return {key: value / n for key, value in totals.items()}
