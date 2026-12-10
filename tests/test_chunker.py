"""Unit tests for the LangChain RecursiveCharacterTextSplitter chunker."""

import pytest
from langchain_core.documents import Document

from src.ingestion.chunker import chunk_documents


def test_splits_document_into_chunks() -> None:
    document = Document(
        page_content="Python is a programming language. " * 20,
        metadata={"source": "python.txt", "page": 1},
    )

    chunks = chunk_documents(
        [document],
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 100 for chunk in chunks)


def test_preserves_metadata() -> None:
    document = Document(
        page_content="A" * 250,
        metadata={"source": "notes.pdf", "page": 3},
    )

    chunks = chunk_documents([document], chunk_size=100, chunk_overlap=20)

    assert chunks[0].metadata["source"] == "notes.pdf"
    assert chunks[0].metadata["page"] == 3
    assert chunks[0].metadata["chunk_index"] == 0


def test_empty_document_returns_no_chunks() -> None:
    document = Document(page_content="   ", metadata={})

    assert chunk_documents([document]) == []


def test_invalid_chunk_size() -> None:
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=0)


def test_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=100, chunk_overlap=100)


def test_short_document_returns_one_chunk() -> None:
    document = Document(
        page_content="Hello Python!",
        metadata={"source": "test.txt"},
    )

    chunks = chunk_documents([document])

    assert len(chunks) == 1
    assert chunks[0].page_content == "Hello Python!"


def test_long_word_does_not_loop_forever() -> None:
    # A short prefix followed by a word longer than chunk_size should still split safely
    document = Document(
        page_content="abc " + "x" * 2000,
        metadata={"source": "long.txt", "page": 1},
    )

    chunks = chunk_documents([document], chunk_size=1000, chunk_overlap=150)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 1000 for chunk in chunks)
