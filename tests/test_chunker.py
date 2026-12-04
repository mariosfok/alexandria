
import pytest

from src.ingestion.loader import Document
from src.ingestion.chunker import chunk_documents


def test_splits_document_into_chunks():
    document = Document(
        text="Python is a programming language. " * 20,
        metadata={"source": "python.txt", "page": 1},
    )

    chunks = chunk_documents(
        [document],
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 100 for chunk in chunks)


def test_preserves_metadata():
    document = Document(
        text="A" * 250,
        metadata={"source": "notes.pdf", "page": 3},
    )

    chunks = chunk_documents([document], 100, 20)

    assert chunks[0].metadata["source"] == "notes.pdf"
    assert chunks[0].metadata["page"] == 3
    assert chunks[0].metadata["chunk_index"] == 0


def test_empty_document_returns_no_chunks():
    document = Document(text="   ", metadata={})

    assert chunk_documents([document]) == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=100, chunk_overlap=100)


def test_short_document_returns_one_chunk():
    document = Document(
        text="Hello Python!",
        metadata={"source": "test.txt"},
    )

    chunks = chunk_documents([document])

    assert len(chunks) == 1
    assert chunks[0].text == "Hello Python!"
