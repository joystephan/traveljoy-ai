"""Tests for src.llm.embed_texts, using a fake client so no request is sent."""

from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors

from src import llm

MODEL_NAME = "test-embedding-model"


@pytest.fixture
def use_fake_client(monkeypatch):
    """Return a function that makes embed_texts call the given embed_content fake."""
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", MODEL_NAME)

    def install(embed_content):
        client = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
        monkeypatch.setattr(llm, "_get_client", lambda: client)

    return install


def response_with(*vectors):
    embeddings = [SimpleNamespace(values=vector) for vector in vectors]
    return SimpleNamespace(embeddings=embeddings)


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "failed"}})


def test_embed_texts_returns_vectors_in_order(use_fake_client):
    requests = []

    def embed_content(**request):
        requests.append(request)
        return response_with([1.0, 0.0], [0.0, 1.0])

    use_fake_client(embed_content)
    vectors = llm.embed_texts(["first", "second"], "RETRIEVAL_DOCUMENT")

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert requests[0]["model"] == MODEL_NAME
    assert requests[0]["contents"] == ["first", "second"]
    assert requests[0]["config"].task_type == "RETRIEVAL_DOCUMENT"


def test_missing_embedding_model_is_reported(monkeypatch):
    monkeypatch.delenv("GEMINI_EMBEDDING_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_EMBEDDING_MODEL"):
        llm.embed_texts(["text"], "RETRIEVAL_QUERY")


def test_missing_vectors_are_rejected(use_fake_client):
    # Storing fewer vectors than texts would link trips to the wrong embeddings.
    use_fake_client(lambda **request: response_with([1.0, 0.0]))
    with pytest.raises(RuntimeError, match="count"):
        llm.embed_texts(["first", "second"], "RETRIEVAL_DOCUMENT")


@pytest.mark.parametrize(
    ("code", "expected_error"), [(429, RuntimeError), (400, errors.APIError)]
)
def test_only_transient_errors_become_runtime_errors(
    use_fake_client, code, expected_error
):
    def embed_content(**request):
        raise api_error(code)

    use_fake_client(embed_content)
    with pytest.raises(expected_error):
        llm.embed_texts(["text"], "RETRIEVAL_QUERY")


@pytest.mark.parametrize("error", [httpx2.ConnectError, httpx2.ReadTimeout])
def test_connection_problems_become_runtime_errors(use_fake_client, error):
    # main.py only shows its friendly message for RuntimeError.
    def embed_content(**request):
        raise error("failed")

    use_fake_client(embed_content)
    with pytest.raises(RuntimeError, match="unreachable"):
        llm.embed_texts(["text"], "RETRIEVAL_QUERY")
