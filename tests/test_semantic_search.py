"""Tests for the Chroma index and ChromaRetriever.

Embeddings are faked and each test gets its own temporary database, so these tests
never reach the real API or the real index.
"""

import random

import pytest

from src.rag import index, retrieve
from src.rag.index import get_collection, index_documents
from src.rag.ingest import Document, load_documents
from src.rag.retrieve import ChromaRetriever, EmptyIndexError, find_month

# Hand-made vectors with known cosine distances from the query:
# Bali 0.0, Phuket 0.2, London 0.4 (beyond MAX_DISTANCE).
QUERY_VECTOR = [1.0, 0.0]
TRIP_VECTORS = {
    "Bali trip": [1.0, 0.0],
    "Phuket trip": [0.8, 0.6],
    "London trip": [0.6, 0.8],
}
TRIPS = [
    Document(id="london", text="London trip", metadata={"month": "May"}),
    Document(id="phuket", text="Phuket trip", metadata={"month": "May"}),
    Document(id="bali", text="Bali trip", metadata={"month": "July"}),
]


def fake_embed_texts(texts, task_type):
    """Return the hand-made vector for known trips and QUERY_VECTOR for queries."""
    return [TRIP_VECTORS.get(text, QUERY_VECTOR) for text in texts]


def random_embed_texts(texts, task_type):
    """Return a different, repeatable vector for each text."""
    generators = [random.Random(text) for text in texts]
    return [[generator.gauss(0, 1) for _ in range(8)] for generator in generators]


@pytest.fixture
def collection(monkeypatch, tmp_path):
    """Return an empty collection in a temporary folder, with embeddings faked."""
    monkeypatch.setattr(index, "CHROMA_PATH", tmp_path)
    monkeypatch.setattr(index, "BATCH_PAUSE_SECONDS", 0)
    monkeypatch.setattr(index, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(retrieve, "embed_texts", fake_embed_texts)
    return get_collection()


@pytest.fixture
def retriever(collection):
    index_documents(TRIPS, collection)
    return ChromaRetriever(collection)


def result_ids(results):
    return [document.id for document in results]


def test_every_trip_is_indexed_once_even_after_a_second_run(collection, monkeypatch):
    monkeypatch.setattr(index, "embed_texts", random_embed_texts)
    documents = load_documents()
    index_documents(documents, collection)
    index_documents(documents, collection)
    assert collection.count() == len(documents) == 137


def test_reindexing_updates_changed_trips(collection):
    index_documents([Document("trip-1", "Old text", {"month": "May"})], collection)
    index_documents([Document("trip-1", "New text", {"month": "May"})], collection)
    assert collection.get(ids=["trip-1"])["documents"] == ["New text"]


def test_closest_trips_come_first_and_distant_ones_are_dropped(retriever):
    assert result_ids(retriever.search("beach holiday")) == ["bali", "phuket"]


def test_results_keep_text_and_metadata(retriever):
    assert retriever.search("beach holiday", top_k=1) == [TRIPS[2]]


def test_month_in_query_excludes_other_months(retriever):
    assert result_ids(retriever.search("beach holiday in May")) == ["phuket"]


def test_blank_query_returns_empty(retriever):
    assert retriever.search("  ") == []


def test_empty_index_tells_the_user_how_to_build_it(collection):
    with pytest.raises(EmptyIndexError, match="python -m src.rag.index"):
        ChromaRetriever(collection)


@pytest.mark.parametrize(
    ("query", "month"),
    [
        ("What hotel trips started in May?", "May"),
        ("trips during late june", "June"),
        ("Where may I go?", None),
        ("anywhere but not in May", None),
        ("trips in May or June", None),
        ("cheap beach holiday", None),
    ],
)
def test_find_month(query, month):
    assert find_month(query) == month
