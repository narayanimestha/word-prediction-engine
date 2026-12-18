from src.engine.hybrid import HybridPredictor
from src.engine.ngram import NGramPredictor
from src.engine.trie import Trie
from src.eval.metrics import evaluate_predictions, mrr, top_k_accuracy


def test_trie_prefix_ranking() -> None:
    trie = Trie()
    trie.insert("apple", 2)
    trie.insert("application", 5)
    trie.insert("app", 1)
    suggestions = trie.complete_prefix("app", 3)
    assert [item.word for item in suggestions] == ["application", "apple", "app"]


def test_ngram_backs_off_to_lower_order() -> None:
    model = NGramPredictor(ngram_order=3)
    model.fit("red blue green red blue yellow")
    predictions = dict(model.predict("unknown context", top_k=10))
    assert predictions
    assert "red" in predictions or "blue" in predictions


def test_hybrid_routes_mid_word_and_boundary() -> None:
    trie = Trie().fit(["autocomplete", "automatic", "model"])
    ngram = NGramPredictor(ngram_order=3).fit("machine learning model")
    predictor = HybridPredictor(trie, ngram)
    assert predictor.route("auto") == "prefix"
    assert predictor.route("machine ") == "next_word"
    assert predictor.predict("auto", mode="auto")[0].source == "prefix"


def test_evaluation_metrics() -> None:
    predictions = [["a", "b", "c"], ["x", "y", "z"], ["q", "r", "s"]]
    metrics = evaluate_predictions(predictions, ["b", "z", "missing"])
    assert metrics["top1_accuracy"] == 0
    assert metrics["top3_accuracy"] == 2 / 3
    assert metrics["top5_accuracy"] == 2 / 3
    assert mrr([2, 3, None]) == (1 / 2 + 1 / 3) / 3
    assert top_k_accuracy([1, 4, None], 3) == 1 / 3
