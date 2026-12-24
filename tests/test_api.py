from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from lodestone import engine
from lodestone.api.server import app
from lodestone.generation import NliFaithfulnessScorer
from lodestone.schemas import Chunk, ScoredChunk


@pytest.fixture
def stub(monkeypatch):
    instance = engine.LodestoneEngine(settings=object())
    instance._loaded = True
    hit = ScoredChunk(
        chunk=Chunk(chunk_id="c", doc_id="d", index=0, text="Paris is in France."),
        score=0.75,
        retriever="stub",
    )
    instance.search = Mock(return_value=[hit])
    monkeypatch.setattr(engine, "_engine_instance", instance)
    return instance


def test_health_and_search(stub):
    with TestClient(app) as client:
        assert client.get("/").json()["docs"] == "/docs"
        assert client.get("/health").json() == {"status": "ok", "corpus_loaded": True}
        response = client.post("/search", json={"query": "Paris", "k": 2})
        assert response.status_code == 200
        stub.search.assert_called_once_with("Paris", k=2)
        assert response.json()["results"] == [
            {
                "chunk_id": "c",
                "doc_id": "d",
                "text": "Paris is in France.",
                "score": 0.75,
                "retriever": "stub",
            }
        ]
        assert response.json()["latency_ms"] >= 0
        assert client.post("/search", json={"query": "Paris", "k": 0}).status_code == 422
        assert client.post("/ask", json={"query": ""}).status_code == 422


def test_missing_corpus_stays_unavailable(monkeypatch):
    monkeypatch.setattr(engine, "_engine_instance", None)
    monkeypatch.setattr(engine.LodestoneEngine, "load", Mock(side_effect=FileNotFoundError()))
    with TestClient(app) as client:
        assert client.get("/health").json()["corpus_loaded"] is False
        for route in ("/search", "/ask"):
            response = client.post(route, json={"query": "Paris"})
            assert response.status_code == 503
            assert "make data" in response.json()["detail"]


def test_ask_distinguishes_failure_from_zero(stub):
    predict = Mock(side_effect=[RuntimeError("private detail"), [[1000, 0, 0]]])
    stub._faithfulness_scorer = NliFaithfulnessScorer(scorer=predict)
    body = {"query": "Where is Paris?", "k": 1}
    with TestClient(app) as client:
        unscored = client.post("/ask", json=body).json()
        assert unscored["faithfulness"] is None
        predict.assert_not_called()
        stub.search.assert_called_once_with(body["query"], k=1)
        body["faithfulness"] = True
        failed = client.post("/ask", json=body).json()
        assert failed["text"] == "Paris is in France."
        assert failed["faithfulness"] is None
        assert failed["faithfulness_error"] == "NLI scoring failed"
        assert unscored["faithfulness_error"] is None
        scored = client.post("/ask", json=body).json()
        assert scored["faithfulness"] == 0.0
        assert scored["faithfulness_error"] is None
