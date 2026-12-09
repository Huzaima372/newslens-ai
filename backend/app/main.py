"""NewsLens AI — FastAPI service that classifies news text into World / Sports / Business / Sci/Tech."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from .classifier import Registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ORIGINS = [o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
ORIGIN_REGEX = os.getenv("ALLOWED_ORIGIN_REGEX") or None
MAX_BATCH = 50

app = FastAPI(title="NewsLens AI API", version="1.0.0",
              description="News topic classification (AG News: World, Sports, Business, Sci/Tech).")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_origin_regex=ORIGIN_REGEX,
                   allow_credentials=False, allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])

registry = Registry()


@app.on_event("startup")
def startup() -> None:
    registry.load()


def _clean(v: str) -> str:
    v = " ".join(v.split())
    if not v:
        raise ValueError("Text is empty.")
    return v


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    model: Optional[str] = None

    @field_validator("text")
    @classmethod
    def clean_text(cls, v: str) -> str:
        return _clean(v)


class BatchIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_BATCH)
    model: Optional[str] = None

    @field_validator("texts")
    @classmethod
    def clean_all(cls, v: list[str]) -> list[str]:
        out = [" ".join(t.split())[:5000] for t in v]
        out = [t for t in out if t]
        if not out:
            raise ValueError("All texts are empty.")
        return out


def require_ready() -> None:
    if not registry.ready:
        raise HTTPException(status_code=503, detail=registry.error or "Model not available.")


def run(texts: list[str], model: str | None) -> dict:
    t0 = time.perf_counter()
    try:
        results = registry.classify(texts, model or None)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=f"Unknown model '{model}'. Available: {', '.join(registry.models)}") from exc
    return {"results": results, "processing_time_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.get("/")
def root():
    return {"name": "NewsLens AI API", "docs": "/docs", "health": "/health"}


@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": registry.ready, "models": list(registry.models), "error": registry.error}


@app.get("/api/model-info")
def model_info():
    require_ready()
    info = json.loads(json.dumps(registry.info))
    for m in info.get("models", {}).values():
        m.pop("file", None)
        m.pop("vocab", None)
    info["loaded_models"] = list(registry.models)
    return info


@app.post("/api/classify")
def classify(body: TextIn):
    require_ready()
    out = run([body.text], body.model)
    return {**out["results"][0], "processing_time_ms": out["processing_time_ms"]}


@app.post("/api/classify-batch")
def classify_batch(body: BatchIn):
    require_ready()
    return run(body.texts, body.model)
