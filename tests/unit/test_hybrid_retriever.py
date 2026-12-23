from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from src.retrieval import rag_chain
from src.retrieval.rag_chain import HybridRetriever, LexicalCorpus

REVIEWS = [
    "Shipping was late and the box arrived damaged.",
    "Battery life is excellent.",
    "The colour is lovely.",
]


@pytest.fixture(autouse=True)
def empty_cache():
    rag_chain._retrieval_cache.clear()


@pytest.fixture
def lexical(tmp_path) -> LexicalCorpus:
    path = tmp_path / "corpus.jsonl"
    rows = [{"id": i, "text": text} for i, text in enumerate(REVIEWS)]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return LexicalCorpus(path)


@pytest.fixture
def qdrant() -> QdrantClient:
    """A real Qdrant client that keeps its data in memory. Review i points along axis i."""
    client = QdrantClient(":memory:")
    client.create_collection(
        "reviews", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE)
    )
    client.upsert(
        "reviews",
        points=[
            models.PointStruct(id=i, vector=np.eye(3)[i].tolist(), payload={"text": text})
            for i, text in enumerate(REVIEWS)
        ],
    )
    return client


def embedder(vector: list[float]) -> MagicMock:
    mock = MagicMock()
    mock.encode.return_value = np.array(vector)
    return mock


def test_vector_search_finds_reviews_without_shared_words(qdrant):
    retriever = HybridRetriever(qdrant, embedder([0.1, 0.0, 1.0]), "reviews")

    assert retriever.retrieve("pretty shade", limit=1)[0]["text"] == REVIEWS[2]


def test_a_review_found_by_both_searches_ranks_first(qdrant, lexical):
    retriever = HybridRetriever(qdrant, embedder([0.5, 0.0, 1.0]), "reviews", lexical)

    hits = retriever.retrieve("late shipping", limit=3)

    assert hits[0]["text"] == REVIEWS[0]


def test_falls_back_to_keyword_search_when_qdrant_is_down(lexical, caplog):
    client = MagicMock()
    client.query_points.side_effect = ConnectionError("no route to host")
    retriever = HybridRetriever(client, embedder([1.0, 0.0, 0.0]), "reviews", lexical)

    assert retriever.retrieve("battery", limit=1)[0]["text"] == REVIEWS[1]
    assert "Vector search failed" in caplog.text
