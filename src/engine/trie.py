from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrieNode:
    children: dict[str, "TrieNode"] = field(default_factory=dict)
    count: int = 0
    terminal_count: int = 0


@dataclass(frozen=True)
class TrieSuggestion:
    word: str
    count: int


class Trie:
    """A case-insensitive frequency-ranked trie."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self._size = 0

    def insert(self, word: str, count: int = 1) -> None:
        if not word:
            return
        word = word.lower()
        node = self.root
        for char in word:
            node = node.children.setdefault(char, TrieNode())
        node.terminal_count += count
        node.count += count
        self._size += 1

    def __len__(self) -> int:
        return self._size

    def complete_prefix(self, prefix: str, top_k: int = 5) -> list[TrieSuggestion]:
        prefix = prefix.lower()
        node = self.root
        for char in prefix:
            if char not in node.children:
                return []
            node = node.children[char]

        suggestions: list[TrieSuggestion] = []

        def visit(current: TrieNode, word: str) -> None:
            if current.terminal_count:
                suggestions.append(TrieSuggestion(word, current.terminal_count))
            for char, child in current.children.items():
                visit(child, word + char)

        visit(node, prefix)
        suggestions.sort(key=lambda item: (-item.count, item.word))
        return suggestions[:top_k]

    def fit(self, words: list[str]) -> "Trie":
        frequencies: dict[str, int] = {}
        for word in words:
            normalized = word.lower()
            if normalized:
                frequencies[normalized] = frequencies.get(normalized, 0) + 1
        for word, count in frequencies.items():
            self.insert(word, count)
        return self
