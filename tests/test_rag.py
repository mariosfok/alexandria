"""Offline unit tests for the 4-stage Self-Checking RAG pipeline."""

import json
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


def _make_scripted_llm(
    *,
    reason_payload: dict | None = None,
    verify_payload: dict | None = None,
    rewrite_text: str = "python",
    contextualize_text: str | None = None,
) -> tuple[RunnableLambda, list[str]]:
    """Build an offline fake LLM for contextualize, rewrite, reason, and verify prompts."""
    captured_prompts: list[str] = []

    def fake_llm(prompt_value) -> str:
        prompt_text = prompt_value.to_string()
        captured_prompts.append(prompt_text)

        if "standalone question" in prompt_text:
            return contextualize_text or "python"

        if "strict fact-checker" in prompt_text:
            payload = verify_payload or {
                "verified": True,
                "issues": [],
                "final_answer": (reason_payload or {}).get(
                    "draft_answer", "Python is great [1]."
                ),
            }
            return json.dumps(payload)

        if "Rewrite the user's question" in prompt_text:
            return rewrite_text

        payload = reason_payload or {
            "reasoning": "Snippet [1] directly discusses Python.",
            "draft_answer": "Python is great [1].",
        }
        return json.dumps(payload)

    return RunnableLambda(fake_llm), captured_prompts


def test_ask_question_runs_reason_verify_and_filters_cited_sources(tmp_path: Path) -> None:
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
                page_content="Python also powers FastAPI backends.",
                metadata={"source": "web.txt", "page": 2, "chunk_index": 0},
            ),
            Document(
                page_content="Mediterranean pasta with olive oil.",
                metadata={"source": "recipes.txt", "page": 1, "chunk_index": 0},
            ),
        ],
    )

    llm, captured_prompts = _make_scripted_llm(
        reason_payload={
            "reasoning": "Snippet [1] answers the ML question; pasta was filtered out.",
            "draft_answer": "Python is great for ML [1].",
        }
    )

    response = ask_question(
        store=store,
        llm=llm,
        question="Why use python?",
        k=3,
    )

    assert isinstance(response, RAGResponse)
    assert response.answer == "Python is great for ML [1]."
    assert response.verified is True
    assert response.verification_notes == []
    assert response.reasoning == "Snippet [1] answers the ML question; pasta was filtered out."
    # Only the cited [1] source (ml.txt) should remain, not web.txt or recipes.txt
    assert len(response.sources) == 1
    assert response.sources[0].metadata["source"] == "ml.txt"
    assert len(captured_prompts) == 2
    assert "ml.txt" in captured_prompts[0]
    assert "recipes.txt" not in captured_prompts[0]


def test_ask_question_self_check_revises_ungrounded_draft(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_self_check_revise",
        persist_directory=tmp_path / "chroma",
    )
    add_chunks(
        store,
        [
            Document(
                page_content="Python is used for AI.",
                metadata={"source": "ml.txt", "page": 1, "chunk_index": 0},
            )
        ],
    )

    llm, _ = _make_scripted_llm(
        reason_payload={
            "reasoning": "Snippet [1] mentions AI.",
            "draft_answer": "Python was created in 2025 for AI [1].",
        },
        verify_payload={
            "verified": False,
            "issues": ["Unsupported claim: year 2025 is not in the context."],
            "final_answer": "Python is used for AI [1].",
        },
    )

    response = ask_question(store=store, llm=llm, question="What is python used for?", k=2)

    assert response.verified is False
    assert response.verification_notes == ["Unsupported claim: year 2025 is not in the context."]
    assert response.answer == "Python is used for AI [1]."


def test_ask_question_rewrites_query_when_first_search_below_threshold(
    tmp_path: Path,
) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_query_rewrite",
        persist_directory=tmp_path / "chroma",
    )
    add_chunks(
        store,
        [
            Document(
                page_content="Python is a programming language.",
                metadata={"source": "ml.txt", "page": 1, "chunk_index": 0},
            )
        ],
    )

    # "Tell me about coding" embeds as [0, 0, 1] -> cosine 0.0 against python [1, 0, 0].
    # The rewrite returns "python", so the second search finds ml.txt!
    llm, _ = _make_scripted_llm(
        rewrite_text="python",
        reason_payload={
            "reasoning": "After query rewrite, snippet [1] matched.",
            "draft_answer": "Python is a programming language [1].",
        },
    )

    response = ask_question(
        store=store,
        llm=llm,
        question="Tell me about coding",
        k=3,
    )

    assert response.rewritten_query == "python"
    assert len(response.sources) == 1
    assert response.sources[0].metadata["source"] == "ml.txt"
    assert response.answer == "Python is a programming language [1]."


def test_ask_question_falls_back_to_top_k_when_all_scores_below_threshold(
    tmp_path: Path,
) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_smart_fallback",
        persist_directory=tmp_path / "chroma",
    )
    add_chunks(
        store,
        [
            Document(
                page_content="Python is a programming language.",
                metadata={"source": "ml.txt", "page": 1, "chunk_index": 0},
            )
        ],
    )

    # Both the original question and rewrite score 0.0 (< 0.25) against KeywordEmbeddings,
    # yet smart fallback still passes the best chunk to Reason + Self-Check.
    llm, _ = _make_scripted_llm(
        rewrite_text="τι ονομα εχει;",
        reason_payload={
            "reasoning": "Fallback snippet [1] has the relevant name.",
            "draft_answer": "It is called Python [1].",
        },
    )

    response = ask_question(
        store=store,
        llm=llm,
        question="πως λεγεται;",
        k=3,
    )

    assert response.answer == "It is called Python [1]."
    assert len(response.sources) == 1
    assert response.sources[0].metadata["source"] == "ml.txt"
    assert response.rewritten_query == "τι ονομα εχει;"


def test_ask_question_uses_chat_history_for_follow_up(tmp_path: Path) -> None:
    store = get_vector_store(
        embeddings=KeywordEmbeddings(),
        collection_name="test_chat_history",
        persist_directory=tmp_path / "chroma",
    )
    add_chunks(
        store,
        [
            Document(
                page_content="Python is a programming language.",
                metadata={"source": "ml.txt", "page": 1, "chunk_index": 0},
            )
        ],
    )

    llm, captured_prompts = _make_scripted_llm(
        contextualize_text="Πώς λέγεται η γλώσσα Python;",
        reason_payload={
            "reasoning": "Resolved follow-up matched snippet [1].",
            "draft_answer": "Η γλώσσα λέγεται Python [1].",
        },
    )

    history = [
        {"role": "user", "content": "Πες μου για την Python"},
        {"role": "assistant", "content": "Η Python είναι γλώσσα προγραμματισμού."},
    ]

    response = ask_question(
        store=store,
        llm=llm,
        question="πως λεγεται;",
        k=3,
        history=history,
    )

    assert "Πες μου για την Python" in captured_prompts[0]
    assert response.rewritten_query == "Πώς λέγεται η γλώσσα Python;"
    assert response.answer == "Η γλώσσα λέγεται Python [1]."
    assert len(response.sources) == 1
    assert response.sources[0].metadata["source"] == "ml.txt"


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
