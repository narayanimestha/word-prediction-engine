from __future__ import annotations

from pathlib import Path
import time
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.engine.hybrid import HybridPredictor, ProfileName

ROOT_DIR = Path(__file__).resolve().parents[2]
CORPUS_PATH = ROOT_DIR / "data" / "sample_corpus.txt"
WEB_INDEX_PATH = ROOT_DIR / "web" / "index.html"

predictor = HybridPredictor()
predictor.fit_file(CORPUS_PATH)

app = FastAPI(title="Word Prediction & Autocomplete Engine")


class PredictRequest(BaseModel):
    text: str = ""
    top_k: int = Field(default=5, ge=1, le=15)
    mode: Literal["auto", "prefix", "next_word"] = "auto"
    profile: ProfileName = "general"


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(WEB_INDEX_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    start = time.perf_counter()
    result = predictor.predict(
        text=req.text,
        top_k=req.top_k,
        mode=req.mode,
        profile=req.profile,
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "predictions": [
            {"token": p.token, "score": p.score, "source": p.source}
            for p in result.predictions
        ],
        "mode_used": result.mode_used,
        "profile": result.profile,
        "fallback_used": result.fallback_used,
        "latency_ms": latency_ms,
    }