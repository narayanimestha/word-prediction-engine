# Word Prediction & Autocomplete Engine
https://word-prediction-engine.onrender.com/

A CPU-efficient word prediction and autocomplete service built with FastAPI, a Trie for prefix lookup, and backoff N-gram models for next-word prediction. It includes a clean browser UI with profile filtering (`all`, `conversational`, `technical`), click-to-accept suggestion chips, a `Clear all` control, and an explicit fallback banner when no strong context match is found.

## Features
- **Hybrid prediction engine:** Combines prefix completion with bigram/trigram backoff N-gram scoring (`src/engine/hybrid.py`).
- **Profile-aware responses:** Supports `general` (shown as `all` in the UI), `conversational`, and `technical` profiles while defaulting `POST /predict` to `general`.
- **Clean web interface:** Single-page UI (`web/index.html`) with live typing predictions, click-to-accept chips, a `Clear all` button, latency readout, and `"No exact match found. Showing common words instead."` fallback notice.
- **Zero-GPU deployment:** Runs on standard Python 3 and ships with a tracked corpus (`data/sample_corpus.txt`).

## Project Structure
```text
word-prediction-engine/
├── data/
│   └── sample_corpus.txt
├── src/
│   ├── api/
│   │   └── app.py
│   ├── engine/
│   │   └── hybrid.py
│   └── eval/
├── tests/
├── web/
│   └── index.html
├── requirements.txt
└── README.md

## Credits
Built by Narayani Mestha.
