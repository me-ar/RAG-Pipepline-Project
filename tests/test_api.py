import pytest
from fastapi.testclient import TestClient

from app import main
from app.retriever import NOT_FOUND

client = TestClient(main.app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("body", [{}, {"question": ""}])
def test_query_rejects_missing_or_empty_question(body):
    assert client.post("/query", json=body).status_code == 422


def test_missing_key_returns_503(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    r = client.post("/query", json={"question": "What is the notice period?"})
    assert r.status_code == 503
    assert "GROQ_API_KEY" in r.json()["detail"]


def test_query_returns_answer_with_pages(monkeypatch, chain):
    monkeypatch.setattr(main, "load_chain", lambda: chain)
    body = client.post("/query", json={"question": "notice period"}).json()
    assert body["answer"] == "Thirty days [rules.pdf, p. 2]."
    assert {"source": "rules.pdf", "page": 2} in body["sources"]


def test_empty_store_does_not_call_the_model(monkeypatch, empty_chain):
    monkeypatch.setattr(main, "load_chain", lambda: empty_chain)
    assert client.post("/query", json={"question": "anything"}).json() == {"answer": NOT_FOUND, "sources": []}
