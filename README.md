# Word Prediction & Autocomplete Engine
https://word-prediction-engine.onrender.com/

A modular Python 3.11+ word completion and next-word prediction engine. It uses a frequency-ranked trie for prefix completion, a backoff n-gram model for fast CPU next-word prediction, and a compact optional PyTorch LSTM.

## Project layout

```text
src/engine/   trie, ngram, hybrid, and optional neural model
src/eval/     ranking metrics and latency benchmark
src/api/      FastAPI inference service
web/          zero-build demo client
data/         sample corpus
tests/        pytest unit/API tests
```

## Setup (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

## Run the API

```powershell
uvicorn src.api.app:app --reload
```

Open `http://127.0.0.1:8000/`. Prefix mode is used for a partial final token (for example `autocomp`); next-word mode is used for trailing whitespace or a completed context.

Example calls:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" `
  -H "Content-Type: application/json" `
  -d '{\"text\":\"context aware \",\"top_k\":5,\"mode\":\"auto\"}'

curl.exe -X POST "http://127.0.0.1:8000/predict" `
  -H "Content-Type: application/json" `
  -d '{\"text\":\"autocomp\",\"top_k\":5,\"mode\":\"prefix\"}'
```

## Architecture and trade-offs

The trie is fast and memory-oriented toward prefix lookup and frequency ranking. The n-gram predictor has configurable order and backs off from longer contexts to shorter contexts; it is low latency and easy to deploy, but has limited context depth and sparse higher-order tables. The optional LSTM can capture more sequential structure, but needs a checkpoint/training pipeline and is slower and less interpretable. In this project neural training is optional; the API and Hybrid predictor gracefully use the n-gram fallback when no neural model/checkpoint is active.

## Evaluation

`src/eval/metrics.py` calculates Top-1, Top-3, Top-5 accuracy and MRR. `src/eval/benchmark.py` reports p50/p95 latency and throughput for a callable.

## Custom/domain training

Replace or add text to `data/sample_corpus.txt`, then change `CORPUS_PATH` or train a custom process that creates `Trie().fit(tokenize(corpus))` and `NGramPredictor(ngram_order=3).fit(corpus)`. The API currently loads the sample corpus by default. The optional neural model can be trained from corpus text:

```powershell
python -m src.engine.neural_lm data\sample_corpus.txt checkpoints\next_word.pt --epochs 5
```

For custom text, pass another corpus path. Note that the included checkpoints directory is ignored by Git.

## Trade-offs
A Trie + backoff N-gram stays sub-millisecond on CPU because prefix lookups and table reads avoid tensor overhead; a neural LM is worth adding only when you have larger domain corpora and need longer-range semantics, and corpus coverage directly controls accuracy on out-of-vocabulary queries.

## Credits
Built by Narayani Mestha.
