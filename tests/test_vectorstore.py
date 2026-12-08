"""Unit tests for the ChromaDB vector store."""

from pathlib import Path

import pytest

from src.ingestion.loader import Document
from src.vectorstore.chroma_store import ChromaVectorStore, SearchResult


def test_add_and_search_returns_most_similar_first(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        collection_name="test_similarity",
        persist_directory=tmp_path / "chroma",
    )

    docs = [
        Document(
            text="Python is great for machine learning.",
            metadata={"source": "ml.txt", "page": 1, "chunk_index": 0},
        ),
        Document(
            text="Mediterranean pasta with olive oil.",
            metadata={"source": "recipes.txt", "page": 1, "chunk_index": 0},
        ),
    ]
    # Orthogonal unit vectors: doc 0 aligns with [1, 0, 0], doc 1 with [0, 1, 0]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    added = store.add_documents(docs, embeddings)

    assert added == 2
    assert store.count() == 2

    results = store.search(query_embedding=[1.0, 0.0, 0.0], top_k=2)

    assert len(results) == 2
    assert isinstance(results[0], SearchResult)
    assert results[0].document.text == "Python is great for machine learning."
    assert results[0].document.metadata["source"] == "ml.txt"
    assert results[0].score == pytest.approx(1.0, abs=1e-4)
    assert results[0].score > results[1].score


def test_search_respects_top_k(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        collection_name="test_top_k",
        persist_directory=tmp_path / "chroma",
    )

    docs = [
        Document(text=f"Chunk {i}", metadata={"source": "a.txt", "page": 1, "chunk_index": i})
        for i in range(3)
    ]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0],
        [0.0, 1.0, 0.0],
    ]
    store.add_documents(docs, embeddings)

    results = store.search(query_embedding=[1.0, 0.0, 0.0], top_k=2)

    assert len(results) == 2


def test_search_with_metadata_filter(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        collection_name="test_filter",
        persist_directory=tmp_path / "chroma",
    )

    docs = [
        Document(
            text="Exact vector match from python.txt.",
            metadata={"source": "python.txt", "page": 1, "chunk_index": 0},
        ),
        Document(
            text="Filtered target from cooking.txt.",
            metadata={"source": "cooking.txt", "page": 1, "chunk_index": 0},
        ),
    ]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    store.add_documents(docs, embeddings)

    # Even though query matches python.txt, the metadata filter restricts to cooking.txt
    results = store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5,
        where={"source": "cooking.txt"},
    )

    assert len(results) == 1
    assert results[0].document.metadata["source"] == "cooking.txt"


def test_upsert_updates_instead_of_duplicating(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        collection_name="test_upsert",
        persist_directory=tmp_path / "chroma",
    )

    doc_v1 = Document(
        text="Old text.",
        metadata={"source": "notes.txt", "page": 1, "chunk_index": 0},
    )
    doc_v2 = Document(
        text="Updated text.",
        metadata={"source": "notes.txt", "page": 1, "chunk_index": 0},
    )

    store.add_documents([doc_v1], [[1.0, 0.0, 0.0]])
    store.add_documents([doc_v2], [[1.0, 0.0, 0.0]])

    assert store.count() == 1
    results = store.search([1.0, 0.0, 0.0], top_k=1)
    assert results[0].document.text == "Updated text."


def test_persistence_across_store_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "persistent_chroma"

    store_1 = ChromaVectorStore(collection_name="alexandria", persist_directory=db_path)
    store_1.add_documents(
        [Document(text="Saved on disk.", metadata={"source": "disk.txt", "page": 1, "chunk_index": 0})],
        [[1.0, 0.0, 0.0]],
    )

    # Re-open the same folder with a brand new ChromaVectorStore instance
    store_2 = ChromaVectorStore(collection_name="alexandria", persist_directory=db_path)
    assert store_2.count() == 1


def test_empty_store_and_validation_errors(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        collection_name="test_errors",
        persist_directory=tmp_path / "chroma",
    )

    # Searching an empty store returns an empty list instead of crashing
    assert store.search([1.0, 0.0, 0.0], top_k=5) == []
    assert store.add_documents([], []) == 0

    with pytest.raises(ValueError):
        store.add_documents(
            [Document(text="Mismatch", metadata={"source": "x.txt"})],
            [],
        )

    with pytest.raises(ValueError):
        store.search([1.0, 0.0, 0.0], top_k=0)
