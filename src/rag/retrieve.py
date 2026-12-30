"""Retrieval over trip documents, by meaning or by keyword.

ChromaRetriever finds trips whose embeddings are closest to the query, so it
matches meaning rather than exact words. When a query names a month, only trips
starting in that month are considered. KeywordRetriever is the baseline: it
ranks trips by shared query terms, weighting rare terms (e.g. a city name)
above common ones (e.g. "trip"), and needs no API key or index.

Both have the same search() interface, so either can be used by callers.

Usage:
    python -m src.rag.retrieve "cheap beach holiday"
"""

import calendar
import math
import re
import sys
from collections import Counter

import chromadb

from src.llm import embed_texts
from src.rag.index import get_collection
from src.rag.ingest import Document, load_documents

DEFAULT_TOP_K = 5
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# Chroma always returns the nearest trips, however unrelated. Measured on eight
# sample questions with gemini-embedding-001: the top five matches were at most
# 0.365 away for travel questions and at least 0.398 away for unrelated ones.
MAX_DISTANCE = 0.38

# Embeddings barely separate one month from another, so a month is matched exactly
# instead. Only phrases like "in May" count, because "may" is also a verb, and
# ranges like "in May or June" are left to semantic search.
MONTH_PATTERN = re.compile(
    r"(?<!not )\b(?:in|during|for)\s+(?:early\s+|mid\s+|late\s+)?"
    rf"({'|'.join(calendar.month_name[1:])})\b"
    r"(?!\s*(?:-|(?:to|or|and|until)\b))",
    re.IGNORECASE,
)


class EmptyIndexError(Exception):
    """Raised when the vector database contains no trips."""


def find_month(query: str) -> str | None:
    """Return the month the query asks for, e.g. "May", or None if there isn't one."""
    match = MONTH_PATTERN.search(query)
    return match.group(1).capitalize() if match else None


class ChromaRetriever:
    """Rank documents by how close their meaning is to the query."""

    def __init__(
        self, collection: chromadb.Collection, max_distance: float = MAX_DISTANCE
    ):
        if collection.count() == 0:
            raise EmptyIndexError(
                "The trip index is empty. Build it with: python -m src.rag.index"
            )
        self._collection = collection
        self._max_distance = max_distance

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[Document]:
        """Return up to top_k documents closest in meaning to the query, best first.

        If the query names a month, only trips starting in it are returned.
        Documents further than max_distance from the query are not returned.
        """
        if not query.strip():
            return []
        month = find_month(query)
        result = self._collection.query(
            query_embeddings=embed_texts([query], "RETRIEVAL_QUERY"),
            n_results=top_k,
            where={"month": month} if month else None,
        )
        # Chroma returns one list per query; only one query is sent.
        matches = zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
        return [
            Document(id=id_, text=text, metadata=dict(metadata))
            for id_, text, metadata, distance in matches
            if distance <= self._max_distance
        ]


def tokenize(text: str) -> set[str]:
    """Return the set of lowercase word tokens in the text."""
    return set(TOKEN_PATTERN.findall(text.lower()))


class KeywordRetriever:
    """Rank documents by shared query terms, weighted by inverse document frequency."""

    def __init__(self, documents: list[Document]):
        self.documents = documents
        self._doc_tokens = [tokenize(doc.text) for doc in documents]
        doc_frequency = Counter(
            token for tokens in self._doc_tokens for token in tokens
        )
        # Terms found in every document (e.g. "trip", "to") get zero weight,
        # so no stop-word list is needed.
        self._idf = {
            token: math.log(len(documents) / count)
            for token, count in doc_frequency.items()
        }

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[Document]:
        """Return up to top_k documents most relevant to the query, best first.

        Documents that share no weighted terms with the query are not returned.
        """
        query_tokens = tokenize(query)
        scored = []
        for document, tokens in zip(self.documents, self._doc_tokens):
            score = sum(self._idf[token] for token in query_tokens & tokens)
            if score > 0:
                scored.append((score, document))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [document for _, document in scored[:top_k]]


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "cheap beach holiday"
    print(f"Query: {query}")
    retrievers = {
        "Keyword search": KeywordRetriever(load_documents()),
        "Semantic search": ChromaRetriever(get_collection()),
    }
    for name, retriever in retrievers.items():
        results = retriever.search(query)
        print(f"\n{name}: {len(results)} matching trips")
        for document in results:
            print(f"  {document.id}: {document.text}")
