"""API sentimen bahasa Indonesia. Jalankan dari folder proyek: uvicorn api.main:app --port 8010"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "models" / "indobert-smsa"))
LABELS_ID = {"positive": "positif", "neutral": "netral", "negative": "negatif"}
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not (MODEL_DIR / "config.json").exists():
        raise RuntimeError(f"Model tidak ditemukan di {MODEL_DIR}. Jalankan notebook-nya dulu.")
    state["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    state["tok"] = AutoTokenizer.from_pretrained(MODEL_DIR)
    state["model"] = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(state["device"]).float().eval()
    temp = MODEL_DIR / "temperature.json"
    state["T"] = json.loads(temp.read_text())["temperature"] if temp.exists() else 1.0
    yield
    state.clear()


app = FastAPI(title="Sentimen Bahasa Indonesia (IndoBERT)", lifespan=lifespan)


class Request(BaseModel):
    text: str = Field(max_length=5000, examples=["Udah nunggu 2 jam, makanannya dingin."])

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("teks tidak boleh kosong")
        return v


class Response(BaseModel):
    label: str
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok", "device": state["device"]}


@app.post("/predict", response_model=Response)
def predict(req: Request):
    enc = state["tok"](req.text, truncation=True, max_length=128, return_tensors="pt").to(state["device"])
    with torch.no_grad():
        prob = (state["model"](**enc).logits[0] / state["T"]).softmax(-1)
    i = int(prob.argmax())
    return Response(label=LABELS_ID[state["model"].config.id2label[i]], confidence=round(float(prob[i]), 4))
