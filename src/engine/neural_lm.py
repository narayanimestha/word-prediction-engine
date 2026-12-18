from __future__ import annotations

from pathlib import Path
from typing import Sequence

try:
    import torch
    from torch import Tensor, nn
except ImportError:  # pragma: no cover - exercised only in minimal environments
    torch = None
    nn = None
    Tensor = object


if torch is not None:
    class NextWordLSTM(nn.Module):
        def __init__(self, vocabulary_size: int, embedding_size: int = 64, hidden_size: int = 128) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocabulary_size, embedding_size)
            self.lstm = nn.LSTM(embedding_size, hidden_size, batch_first=True)
            self.output = nn.Linear(hidden_size, vocabulary_size)

        def forward(self, tokens: Tensor) -> Tensor:
            embedded = self.embedding(tokens)
            _, (hidden, _) = self.lstm(embedded)
            return self.output(hidden[-1])
else:
    NextWordLSTM = None  # type: ignore[assignment,misc]


def save_checkpoint(model: object, path: str | Path) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is not installed")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), destination)


def load_checkpoint(model: object, path: str | Path) -> object:
    if torch is None:
        raise RuntimeError("PyTorch is not installed")
    model.load_state_dict(torch.load(Path(path), map_location="cpu"))
    model.eval()
    return model


def train(corpus_path: str, checkpoint_path: str, epochs: int = 3) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is not installed")
    from .ngram import tokenize

    tokens = tokenize(Path(corpus_path).read_text(encoding="utf-8"))
    vocabulary = ["<unk>"] + sorted(set(tokens))
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    encoded = [word_to_id.get(token, 0) for token in tokens]
    if len(encoded) < 2:
        raise ValueError("Corpus needs at least two tokens")
    inputs = torch.tensor([encoded[:-1]], dtype=torch.long)
    targets = torch.tensor([encoded[-1]], dtype=torch.long)
    model = NextWordLSTM(len(vocabulary))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_function = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(inputs)
        loss = loss_function(logits.unsqueeze(0), targets)
        loss.backward()
        optimizer.step()
    save_checkpoint(model, checkpoint_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a compact next-word LSTM")
    parser.add_argument("corpus")
    parser.add_argument("checkpoint")
    parser.add_argument("--epochs", type=int, default=3)
    arguments = parser.parse_args()
    train(arguments.corpus, arguments.checkpoint, arguments.epochs)
