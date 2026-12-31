from fastapi.testclient import TestClient
from src import generator, retrieval
from src.api import app

def test_ask_returns_answer_and_pages(monkeypatch):
    monkeypatch.setattr(generator, "generate_answer", lambda q: ("Every eight years [page 39]", [39]))
    response = TestClient(app).post("/ask", json={"question": "Medium risk KYC?"})
    assert response.json() == {"answer": "Every eight years [page 39]", "pages_retrieved": [39]}

def test_rejects_empty_question():
    assert TestClient(app).post("/ask", json={"question": ""}).status_code == 422

def test_reranker_reorders_candidates(monkeypatch):
    docs = [{"id": "a", "text": "a"}, {"id": "b", "text": "b"}]
    monkeypatch.setattr(retrieval, "vector_search", lambda q, k: docs)
    monkeypatch.setattr(retrieval, "keyword_search", lambda q, k: docs)

    class Fake:
        def predict(self, pairs):
            return [0.1, 0.9]

    monkeypatch.setattr(retrieval, "reranker", lambda: Fake())
    assert [c["id"] for c in retrieval.reranked_search("q")] == ["b", "a"]

def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}
