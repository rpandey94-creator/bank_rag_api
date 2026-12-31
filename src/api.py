"""HTTP API. Run: uvicorn src.api:app  then open http://127.0.0.1:8000/docs"""
import logging
import time

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src import generator

app = FastAPI(title="Banking KYC Assistant")
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("kyc")

@app.get("/health")
def health():
    return {"status": "ok"}

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.post("/ask")
def ask(body: Question):
    start = time.perf_counter()
    try:
        answer, pages = generator.generate_answer(body.question)
    except requests.RequestException:
        log.exception("model call failed")
        raise HTTPException(503, "The local model is unavailable. Is Ollama running?")
    # question text is deliberately not logged, as it may contain customer details
    log.info("answered pages=%s seconds=%.2f", pages, time.perf_counter() - start)
    return {"answer": answer, "pages_retrieved": pages}
