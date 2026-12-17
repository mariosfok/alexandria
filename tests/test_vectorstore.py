"""Unit tests for the LangChain ChromaDB vector store helpers."""

from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.vectorstore.chroma_store import (
    add_chunks,
    build_chunk_id,
    delete_document_chunks,
    get_vector_store,
)


class KeywordEmbeddings(Embeddings):
    """Tiny fake Embeddings class for fast offline testing without downloading a model."""

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        if "python" in lowered:
            return [1.0, 0.0, 0.0]
        if "pasta" in lowered or "cooking" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def test_add_and_search_returns_most_similar_first(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_similarity",
        persist_directory=tmp_path / "chroma",
    )

    docs = [
        Document(
            page_content="Python is great for machine learning.",
            metadata={"source": "ml.txt", "page": 1, "chunk_index": 0},
        ),
        Document(
            page_content="Mediterranean pasta with olive oil.",
            metadata={"source": "recipes.txt", "page": 1, "chunk_index": 0},
        ),
    ]
    added = add_chunks(store, docs)

    assert added == 2
    assert len(store.get()["ids"]) == 2

    results = store.similarity_search_with_relevance_scores("python", k=2)

    assert len(results) == 2
    top_doc, top_score = results[0]
    _, second_score = results[1]
    assert top_doc.metadata["source"] == "ml.txt"
    assert top_score == pytest.approx(1.0, abs=1e-3)
    assert top_score > second_score


def test_search_respects_k(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_top_k",
        persist_directory=tmp_path / "chroma",
    )

    docs = [
        Document(
            page_content=f"Python chunk {i}",
            metadata={"source": "a.txt", "page": 1, "chunk_index": i},
        )
        for i in range(3)
    ]
    add_chunks(store, docs)

    results = store.similarity_search_with_relevance_scores("python", k=2)
    assert len(results) == 2


def test_search_with_metadata_filter(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_filter",
        persist_directory=tmp_path / "chroma",
    )

    docs = [
        Document(
            page_content="Python tutorial notes.",
            metadata={"source": "python.txt", "page": 1, "chunk_index": 0},
        ),
        Document(
            page_content="Cooking pasta at home.",
            metadata={"source": "cooking.txt", "page": 1, "chunk_index": 0},
        ),
    ]
    add_chunks(store, docs)

    # Even though query matches python.txt, the filter restricts results to cooking.txt
    results = store.similarity_search_with_relevance_scores(
        "python",
        k=5,
        filter={"source": "cooking.txt"},
    )

    assert len(results) == 1
    assert results[0][0].metadata["source"] == "cooking.txt"


def test_upsert_updates_instead_of_duplicating(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_upsert",
        persist_directory=tmp_path / "chroma",
    )

    doc_v1 = Document(
        page_content="Old python text.",
        metadata={"source": "notes.txt", "page": 1, "chunk_index": 0},
    )
    doc_v2 = Document(
        page_content="Updated python text.",
        metadata={"source": "notes.txt", "page": 1, "chunk_index": 0},
    )

    add_chunks(store, [doc_v1])
    add_chunks(store, [doc_v2])

    stored = store.get()
    assert len(stored["ids"]) == 1
    assert stored["documents"][0] == "Updated python text."


def test_persistence_across_store_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "persistent_chroma"
    embeddings = KeywordEmbeddings()

    store_1 = get_vector_store(
        embeddings=embeddings,
        collection_name="alexandria",
        persist_directory=db_path,
    )
    add_chunks(
        store_1,
        [
            Document(
                page_content="Python saved on disk.",
                metadata={"source": "disk.txt", "page": 1, "chunk_index": 0},
            )
        ],
    )

    # Re-open the same folder with a new Chroma store instance
    store_2 = get_vector_store(
        embeddings=embeddings,
        collection_name="alexandria",
        persist_directory=db_path,
    )
    assert len(store_2.get()["ids"]) == 1


def test_empty_add_and_build_chunk_id(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_empty",
        persist_directory=tmp_path / "chroma",
    )

    assert add_chunks(store, []) == 0

    doc = Document(
        page_content="Sample",
        metadata={"source": "notes.pdf", "page": 3, "chunk_index": 2},
    )
    assert build_chunk_id(doc) == "notes.pdf::p3::c2"


def test_delete_document_chunks_removes_only_matching_source(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_delete",
        persist_directory=tmp_path / "chroma",
    )

    docs = [
        Document(
            page_content="Python note part 1.",
            metadata={"source": "a.txt", "page": 1, "chunk_index": 0},
        ),
        Document(
            page_content="Python note part 2.",
            metadata={"source": "a.txt", "page": 1, "chunk_index": 1},
        ),
        Document(
            page_content="Cooking pasta note.",
            metadata={"source": "b.txt", "page": 1, "chunk_index": 0},
        ),
    ]
    add_chunks(store, docs)

    removed = delete_document_chunks(store, "a.txt")
    assert removed == 2

    remaining = store.get(include=["metadatas"])
    assert len(remaining["ids"]) == 1
    assert remaining["metadatas"][0]["source"] == "b.txt"

    assert delete_document_chunks(store, "missing.txt") == 0
