"""Offline unit tests for the end-to-end RAG ingestion and Gemini chain pipeline."""

from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from src.rag import chain as rag_chain
from src.rag.chain import RAGResponse, ask_question, format_docs, get_llm
from src.rag.ingest import ingest_path
from src.vectorstore.chroma_store import add_chunks, get_vector_store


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


def test_ingest_path_indexes_directory_into_chroma(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "python_notes.txt").write_text(
        "Python is widely used for AI and RAG pipelines.",
        encoding="utf-8",
    )

    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_ingest_dir",
        persist_directory=tmp_path / "chroma",
    )

    count = ingest_path(docs_dir, store)

    assert count > 0
    assert len(store.get()["ids"]) == count


def test_format_docs_includes_numbers_and_metadata() -> None:
    docs = [
        Document(
            page_content="RAG stands for Retrieval-Augmented Generation.",
            metadata={"source": "notes.pdf", "page": 2},
        )
    ]

    formatted = format_docs(docs)

    assert "[1] (source: notes.pdf, page: 2)" in formatted
    assert "RAG stands for Retrieval-Augmented Generation." in formatted


def test_ask_question_retrieves_context_and_runs_chain(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_ask_chain",
        persist_directory=tmp_path / "chroma",
    )
    add_chunks(
        store,
        [
            Document(
                page_content="Python is great for machine learning.",
                metadata={"source": "ml.txt", "page": 1, "chunk_index": 0},
            ),
            Document(
                page_content="Mediterranean pasta with olive oil.",
                metadata={"source": "recipes.txt", "page": 1, "chunk_index": 0},
            ),
        ],
    )

    captured_prompts: list[str] = []

    def fake_llm(prompt_value) -> str:
        captured_prompts.append(prompt_value.to_string())
        return "Python is great [1]."

    response = ask_question(
        store=store,
        llm=RunnableLambda(fake_llm),
        question="Why use python?",
        k=1,
    )

    assert isinstance(response, RAGResponse)
    assert response.answer == "Python is great [1]."
    assert len(response.sources) == 1
    assert response.sources[0].metadata["source"] == "ml.txt"
    assert "ml.txt" in captured_prompts[0]
    assert "Why use python?" in captured_prompts[0]


def test_ask_question_empty_store_skips_llm(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_empty_store",
        persist_directory=tmp_path / "chroma",
    )

    def fail_if_called(_prompt_value) -> str:
        raise AssertionError("LLM should not be called when no documents are found")

    response = ask_question(
        store=store,
        llm=RunnableLambda(fail_if_called),
        question="What is Alexandria?",
        k=3,
    )

    assert response.sources == []
    assert "No relevant documents" in response.answer


def test_ask_question_validation_errors(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_validation",
        persist_directory=tmp_path / "chroma",
    )
    dummy_llm = RunnableLambda(lambda _: "unused")

    with pytest.raises(ValueError):
        ask_question(store=store, llm=dummy_llm, question="   ", k=3)

    with pytest.raises(ValueError):
        ask_question(store=store, llm=dummy_llm, question="Valid question?", k=0)


def test_get_llm_missing_api_key_raises_value_error(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(rag_chain, "load_dotenv", lambda: False)

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        get_llm()


def test_reingesting_shorter_file_removes_stale_chunks(tmp_path: Path) -> None:
    file_path = tmp_path / "notes.txt"
    file_path.write_text(
        "Python RAG note sentence one. Python RAG note sentence two. "
        "Python RAG note sentence three. Python RAG note sentence four.",
        encoding="utf-8",
    )

    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_reingest_cleanup",
        persist_directory=tmp_path / "chroma",
    )

    initial_count = ingest_path(file_path, store, chunk_size=50, chunk_overlap=10)
    assert initial_count >= 2

    # Overwrite with much shorter content and re-ingest the same filename
    file_path.write_text("Short updated note.", encoding="utf-8")
    updated_count = ingest_path(file_path, store, chunk_size=50, chunk_overlap=10)

    assert updated_count == 1
    stored = store.get()
    assert len(stored["ids"]) == 1
    assert stored["documents"] == ["Short updated note."]
