# src/ecg/api.py
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ecg.data import CLASSES, DS1, DS2, PACED, list_records
from ecg.predict import load_models, predict_signal, predict_record

STATE = {}
MIN_BEATS, MAX_SAMPLES = 40, 3_000_000          # ~2.3 hours at 360 Hz


@asynccontextmanager
async def lifespan(app):
    STATE["models"], STATE["scaler"] = load_models()     # loaded once, not per request
    yield
    STATE.clear()


app = FastAPI(
    title="ECG arrhythmia classifier",
    description="Classifies heartbeats as N / S / V / F (AAMI). Research model, not a medical device.",
    version="0.1.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    signal: list[float] = Field(..., description="Raw MLII samples")
    r_peaks: list[int] = Field(..., description="R-peak sample positions, ascending")
    fs: int = Field(360, description="Sampling rate; the model needs 360 Hz")
    symbols: list[str] | None = Field(None, description="Optional annotation symbols, one per R-peak")


class BeatPrediction(BaseModel):
    position: int
    label: str
    probabilities: dict[str, float]


class PredictResponse(BaseModel):
    n_beats: int
    counts: dict[str, int]
    beats: list[BeatPrediction]


def _respond(pos, probs):
    labels = [CLASSES[i] for i in probs.argmax(1)]
    beats = [BeatPrediction(position=int(p), label=l,
                            probabilities={c: round(float(x), 4) for c, x in zip(CLASSES, pr)})
             for p, l, pr in zip(pos, labels, probs)]
    return PredictResponse(n_beats=len(beats),
                           counts={c: labels.count(c) for c in CLASSES},
                           beats=beats)


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": len(STATE.get("models", []))}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if req.fs != 360:
        raise HTTPException(422, "The model was trained at 360 Hz; resample first.")
    if len(req.signal) > MAX_SAMPLES:
        raise HTTPException(413, "Signal too long.")
    r = np.asarray(req.r_peaks)
    if len(r) < MIN_BEATS:
        raise HTTPException(422, f"Need at least {MIN_BEATS} beats (timing and reference need context).")
    if np.any(np.diff(r) <= 0):
        raise HTTPException(422, "r_peaks must be strictly ascending.")
    if r.min() < 0 or r.max() >= len(req.signal):
        raise HTTPException(422, "r_peaks fall outside the signal.")
    if req.symbols is not None and len(req.symbols) != len(r):
        raise HTTPException(422, "symbols must have one entry per R-peak.")
    pos, probs = predict_signal(req.signal, r, req.symbols, STATE["models"], STATE["scaler"])
    return _respond(pos, probs)


@app.get("/records")
def records():
    return {"ds1": sorted(DS1 - PACED), "ds2": sorted(DS2 - PACED), "paced_excluded": sorted(PACED)}


@app.post("/predict/record/{rid}", response_model=PredictResponse)
def predict_by_record(rid: str):
    if rid in PACED or rid not in set(list_records()):
        raise HTTPException(404, "Unknown or excluded record.")
    pos, probs = predict_record(rid, STATE["models"], STATE["scaler"])
    return _respond(pos, probs)