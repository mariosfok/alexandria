"""Unit tests for the LangChain HuggingFaceEmbeddings helper."""

import math

import pytest

from src.embeddings.embedder import get_embeddings


def test_embedder_produces_normalized_multilingual_vectors() -> None:
    try:
        embeddings = get_embeddings()
    except Exception:
        pytest.skip("Embedding model not available (needs internet on first run)")

    query_vector = embeddings.embed_query("Τι είναι η Python;")
    assert len(query_vector) == 384

    # Check that vector norm is ~1.0 because normalize_embeddings=True
    norm = math.sqrt(sum(value * value for value in query_vector))
    assert norm == pytest.approx(1.0, abs=1e-3)

    doc_vectors = embeddings.embed_documents(["a", "b"])
    assert len(doc_vectors) == 2
    assert len(doc_vectors[0]) == 384
