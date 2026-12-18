from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable


TOKEN_PATTERN = re.compile(r"[^\w]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_PATTERN.sub(" ", text.lower()).split() if token]


class NGramPredictor:
    """An interpolated-context backoff n-gram language model."""

    def __init__(self, ngram_order: int = 3) -> None:
        if ngram_order < 1:
            raise ValueError("ngram_order must be at least 1")
        self.ngram_order = ngram_order
        self._counts: dict[int, Counter[tuple[str, ...]]] = {
            order: Counter() for order in range(1, ngram_order + 1)
        }
        self._contexts: dict[int, Counter[tuple[str, ...]]] = {
            order: Counter() for order in range(1, ngram_order + 1)
        }
        self.vocabulary: set[str] = set()

    def fit(self, corpus: str) -> "NGramPredictor":
        tokens = tokenize(corpus)
        self.vocabulary.update(tokens)
        for order in range(1, self.ngram_order + 1):
            for index in range(order - 1, len(tokens)):
                sequence = tuple(tokens[index - order + 1 : index + 1])
                context, target = sequence[:-1], sequence[-1]
                self._counts[order][sequence] += 1
                self._contexts[order][context] += 1
        return self

    def predict(self, context_text: str, top_k: int = 5) -> list[tuple[str, float]]:
        context = tuple(tokenize(context_text)[-(self.ngram_order - 1) :])
        candidates: dict[str, float] = {}
        for order in range(min(self.ngram_order, len(context) + 1), 0, -1):
            context_size = order - 1
            used_context = context[-context_size:] if context_size else ()
            matches: Counter[str] = Counter()
            for sequence, count in self._counts[order].items():
                if tuple(sequence[:-1]) == used_context:
                    matches[sequence[-1]] += count
            if not matches:
                continue
            total = sum(matches.values())
            for word, count in matches.items():
                candidates.setdefault(word, (count / total) * (0.65 ** (self.ngram_order - order)))
            if candidates:
                break
        ranked = sorted(candidates.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]

    def perplexity(self, held_out: str) -> float:
        tokens = tokenize(held_out)
        if not tokens:
            return 0.0
        log_probability = 0.0
        for index, target in enumerate(tokens):
            history = " ".join(tokens[max(0, index - self.ngram_order + 1) : index])
            predictions = dict(self.predict(history, top_k=max(1, len(self.vocabulary))))
            probability = predictions.get(target)
            if probability is None:
                probability = 1e-12
            log_probability += math.log(probability)
        return math.exp(-log_probability / len(tokens))
