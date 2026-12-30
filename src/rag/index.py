"""Index trip documents in a Chroma vector database.

Embeds every trip with Gemini and stores the vectors on disk, so questions
can be matched by meaning. Run once after cloning, and again whenever the
dataset or the document text changes.

Usage:
    python -m src.rag.index
"""

import time

import chromadb

from src.llm import embed_texts
from src.rag.ingest import PROJECT_ROOT, Document, load_documents

CHROMA_PATH = PROJECT_ROOT / ".chroma"
COLLECTION_NAME = "trips"

# The free tier limits embedding requests per minute, and each text in a batch
# may count as one request, so batches are kept small and spaced out.
BATCH_SIZE = 70
BATCH_PAUSE_SECONDS = 60


def get_collection() -> chromadb.Collection:
    """Return the on-disk trips collection, creating it if needed."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        COLLECTION_NAME,
        # Vectors come from Gemini, so Chroma's built-in model is disabled.
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )


def index_documents(documents: list[Document], collection: chromadb.Collection) -> None:
    """Embed the documents and store them in the collection.

    Existing IDs are updated rather than duplicated, so re-running is safe.
    """
    for start in range(0, len(documents), BATCH_SIZE):
        if start > 0:
            time.sleep(BATCH_PAUSE_SECONDS)
        batch = documents[start : start + BATCH_SIZE]
        texts = [document.text for document in batch]
        collection.upsert(
            ids=[document.id for document in batch],
            embeddings=embed_texts(texts, "RETRIEVAL_DOCUMENT"),
            documents=texts,
            metadatas=[document.metadata for document in batch],
        )
        print(f"Indexed {start + len(batch)} of {len(documents)} trips.")


if __name__ == "__main__":
    collection = get_collection()
    index_documents(load_documents(), collection)
    print(f"Trips in the database: {collection.count()}")
