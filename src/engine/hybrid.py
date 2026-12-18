from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Literal

ProfileName = Literal["general", "conversational", "technical"]

TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclass
class PredictionItem:
    token: str
    score: float
    source: str


@dataclass
class PredictionResult:
    predictions: list[PredictionItem]
    mode_used: str
    profile: ProfileName
    fallback_used: bool = False


@dataclass
class _ProfileModel:
    unigram: dict[str, int] = field(default_factory=dict)
    bigram: dict[tuple[str, str], int] = field(default_factory=dict)
    trigram: dict[tuple[str, str, str], int] = field(default_factory=dict)
    total_tokens: int = 0

    def add_sentence(self, tokens: list[str]) -> None:
        for i, tok in enumerate(tokens):
            self.unigram[tok] = self.unigram.get(tok, 0) + 1
            self.total_tokens += 1
            if i >= 1:
                bg = (tokens[i - 1], tok)
                self.bigram[bg] = self.bigram.get(bg, 0) + 1
            if i >= 2:
                tg = (tokens[i - 2], tokens[i - 1], tok)
                self.trigram[tg] = self.trigram.get(tg, 0) + 1

    def complete_prefix(self, prefix: str, top_k: int) -> list[PredictionItem]:
        matches = [
            (tok, count)
            for tok, count in self.unigram.items()
            if tok.startswith(prefix) and tok != prefix
        ]
        if not matches:
            matches = [
                (tok, count)
                for tok, count in self.unigram.items()
                if tok.startswith(prefix)
            ]
        matches.sort(key=lambda item: (-item[1], item[0]))
        max_count = matches[0][1] if matches else 1
        return [
            PredictionItem(
                token=tok,
                score=round(count / max_count, 3),
                source="trie_prefix",
            )
            for tok, count in matches[:top_k]
        ]

    def predict_next(self, context: list[str], top_k: int) -> tuple[list[PredictionItem], bool]:
        scores: dict[str, float] = {}
        matched_context = False

        if len(context) >= 2:
            w1, w2 = context[-2], context[-1]
            tg_matches = {
                tok: cnt
                for (a, b, tok), cnt in self.trigram.items()
                if a == w1 and b == w2
            }
            if tg_matches:
                matched_context = True
                total = sum(tg_matches.values())
                for tok, cnt in tg_matches.items():
                    scores[tok] = scores.get(tok, 0.0) + 0.70 * (cnt / total)

        if len(context) >= 1:
            w1 = context[-1]
            bg_matches = {
                tok: cnt
                for (a, tok), cnt in self.bigram.items()
                if a == w1
            }
            if bg_matches:
                matched_context = True
                total = sum(bg_matches.values())
                for tok, cnt in bg_matches.items():
                    scores[tok] = scores.get(tok, 0.0) + 0.30 * (cnt / total)

        if not scores:
            # Backoff to top unigrams, clearly marked as fallback
            top_uni = sorted(self.unigram.items(), key=lambda item: (-item[1], item[0]))[:top_k]
            denom = max(self.total_tokens, 1)
            return (
                [
                    PredictionItem(
                        token=tok,
                        score=round(max(cnt / denom, 0.01), 3),
                        source="backoff_unigram",
                    )
                    for tok, cnt in top_uni
                ],
                True,
            )

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        source = "ngram_backoff" if matched_context else "backoff_unigram"
        return (
            [
                PredictionItem(token=tok, score=round(score, 3), source=source)
                for tok, score in ranked
            ],
            not matched_context,
        )


class HybridPredictor:
    """Profile-aware Trie + backoff N-gram predictor."""

    TECH_MARKERS = {
        "fastapi", "uvicorn", "async", "fetch", "pytest", "git", "json",
        "api", "endpoint", "http", "cors", "pydantic", "sql", "docker",
        "trie", "ngram", "backoff", "latency", "pytorch", "token", "cache",
    }
    CONV_MARKERS = {
        "hello", "hi", "hey", "how", "are", "you", "doing", "today",
        "please", "thanks", "thank", "sorry", "tomorrow", "evening", "friend",
    }

    def __init__(self) -> None:
        self.profiles: dict[ProfileName, _ProfileModel] = {
            "general": _ProfileModel(),
            "conversational": _ProfileModel(),
            "technical": _ProfileModel(),
        }

    def _classify_line(self, tokens: list[str]) -> ProfileName:
        token_set = set(tokens)
        if token_set & self.TECH_MARKERS:
            return "technical"
        if token_set & self.CONV_MARKERS:
            return "conversational"
        return "general"

    def fit_lines(self, lines: list[str], forced_profile: ProfileName | None = None) -> None:
        for line in lines:
            tokens = TOKEN_RE.findall(line.lower())
            if not tokens:
                continue
            self.profiles["general"].add_sentence(tokens)
            target = forced_profile or self._classify_line(tokens)
            if target != "general":
                self.profiles[target].add_sentence(tokens)

    def fit_file(self, path: str | Path, forced_profile: ProfileName | None = None) -> None:
        file_path = Path(path)
        if not file_path.exists():
            return
        lines = file_path.read_text(encoding="utf-8").splitlines()
        self.fit_lines(lines, forced_profile=forced_profile)

    def predict(
        self,
        text: str,
        top_k: int = 5,
        mode: Literal["auto", "prefix", "next_word"] = "auto",
        profile: ProfileName = "general",
    ) -> PredictionResult:
        model = self.profiles.get(profile) or self.profiles["general"]
        ends_with_space = text.endswith(" ") or len(text) == 0
        tokens = TOKEN_RE.findall(text.lower())

        if mode == "auto":
            effective_mode = "next_word" if ends_with_space else "prefix"
        else:
            effective_mode = mode

        if effective_mode == "prefix":
            prefix = "" if ends_with_space else (tokens[-1] if tokens else "")
            if not prefix:
                preds, fallback = model.predict_next(tokens, top_k=top_k)
                return PredictionResult(preds, "next_word", profile, fallback)
            preds = model.complete_prefix(prefix, top_k=top_k)
            fallback = len(preds) == 0
            if fallback:
                preds, fallback = model.predict_next(tokens[:-1], top_k=top_k)
            return PredictionResult(preds, "prefix", profile, fallback)

        preds, fallback = model.predict_next(tokens, top_k=top_k)
        return PredictionResult(preds, "next_word", profile, fallback)