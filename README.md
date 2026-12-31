# Banking KYC Assistant: local hybrid RAG
Question answering over the RBI KYC Master Direction, running on your own machine with Llama 3 (Ollama),
so questions are not sent to a cloud LLM.

## How it works
1. The PDF is split into overlapping, page-tagged chunks.
2. **Keyword search** (BM25) and **vector search** (all-MiniLM-L6-v2 + ChromaDB) each rank the chunks.
3. **Reciprocal rank fusion** combines the two rankings.
4. A cross-encoder reranks the top 20 fused results, and Llama 3 answers from the best 5, citing pages and declining if the answer is missing.

## Evaluation
25 hand-written questions with expected pages, including plain-language paraphrases.

| Retriever | hit@1 | hit@5 | MRR@5 |
|---|---|---|---|
| Keyword (BM25) | 0.60 | 0.84 | 0.69 |
| Vector | 0.48 | 0.84 | 0.60 |
| Hybrid (RRF) | 0.60 | 1.00 | 0.72 |
| **Hybrid + rerank** | **0.84** | **1.00** | **0.90** |

**Findings:** Hybrid search brought the right page into the top 5 for every question, but not always first. Reranking raised hit@1 from 0.60 to 0.84. The trade-off is extra computation per query, not yet measured.

This is a small, hand-labelled set, so treat results as indicative. Page hits measure retrieval, not answer correctness.

## API

    uvicorn src.api:app

Open http://127.0.0.1:8000/docs and try `POST /ask`. `evaluate.py` also scores a cross-encoder reranker over the top 20 fused results.

## Production thinking
See [docs/PRODUCTION.md](docs/PRODUCTION.md) for risks, release gates and what is not built yet.

## Run
Install [Ollama](https://ollama.com), then `ollama pull llama3`. Save the RBI KYC Master Direction
as `data/rbi_kyc_master.pdf`.

    pip install -r requirements.txt
    python -m src.ingestion
    python evaluate.py
    python -m src.generator
    python evaluate.py --refusals
    python -m pytest
