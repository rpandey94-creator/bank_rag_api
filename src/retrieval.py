"""Keyword, vector and hybrid (reciprocal rank fusion) retrieval."""
import re
from functools import lru_cache
from rank_bm25 import BM25Okapi
from src.ingestion import COLLECTION, DB_DIR, embedder, load_chunks

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

@lru_cache(maxsize=1)
def bm25_index():
    return BM25Okapi([tokenize(c["text"]) for c in load_chunks()])

def keyword_search(query, k=10):
    scores = bm25_index().get_scores(tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [load_chunks()[i] for i in order if scores[i] > 0]

@lru_cache(maxsize=1)
def vector_store():
    import chromadb
    return chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)

def vector_search(query, k=10):
    found = vector_store().query(query_embeddings=embedder().encode([query]).tolist(), n_results=k)
    by_id = {c["id"]: c for c in load_chunks()}
    return [by_id[i] for i in found["ids"][0]]

def reciprocal_rank_fusion(result_lists, k=5, c=60):
    """Each list adds 1 / (c + rank) to a chunk's score, so agreement ranks higher."""
    scores, chunks = {}, {}
    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            chunks[chunk["id"]] = chunk
            scores[chunk["id"]] = scores.get(chunk["id"], 0) + 1 / (c + rank)
    return [chunks[i] for i in sorted(scores, key=lambda i: -scores[i])[:k]]

def hybrid_search(query, k=5):
    return reciprocal_rank_fusion([vector_search(query), keyword_search(query)], k)

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)

def reranked_search(query, k=5, pool=20):
    """Fuse a wider pool, then let a cross-encoder read each (question, chunk) pair and reorder."""
    candidates = reciprocal_rank_fusion([vector_search(query, pool), keyword_search(query, pool)], pool)
    if not candidates:
        return []
    scores = reranker().predict([(query, c["text"]) for c in candidates])
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return [candidates[i] for i in order[:k]]
