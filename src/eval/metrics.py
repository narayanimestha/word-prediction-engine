from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence


def top_k_accuracy(ranks: Iterable[int | None], k: int) -> float:
    values = list(ranks)
    if not values:
        return 0.0
    return sum(rank is not None and rank <= k for rank in values) / len(values)


def mrr(ranks: Iterable[int | None]) -> float:
    values = list(ranks)
    if not values:
        return 0.0
    return sum(1.0 / rank for rank in values if rank is not None and rank > 0) / len(values)


def evaluate_predictions(
    predictions: Sequence[Sequence[str]],
    targets: Sequence[str],
) -> dict[str, float]:
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length")
    ranks: list[int | None] = []
    for candidates, target in zip(predictions, targets):
        try:
            ranks.append(candidates.index(target) + 1)
        except ValueError:
            ranks.append(None)
    return {
        "top1_accuracy": top_k_accuracy(ranks, 1),
        "top3_accuracy": top_k_accuracy(ranks, 3),
        "top5_accuracy": top_k_accuracy(ranks, 5),
        "mrr": mrr(ranks),
    }
