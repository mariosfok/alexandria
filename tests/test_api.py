"""Offline unit tests for the FastAPI REST API endpoints."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from src.api.server import create_app
from src.vectorstore.chroma_store import get_vector_store


class SimpleEmbeddings(Embeddings):
    """Lightweight offline embeddings so API tests run fast without downloading models."""

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        if "python" in lowered:
            return [1.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def _make_test_client(tmp_path: Path, answer_text: str = "Python is great [1].") -> TestClient:
    """Create a FastAPI TestClient wired to a temporary Chroma DB and a fake LLM."""
    store = get_vector_store(
        embeddings=SimpleEmbeddings(),
        collection_name="test_api_collection",
        persist_directory=tmp_path / "chroma",
    )

    def fake_llm(prompt_value) -> str:
        prompt_text = prompt_value.to_string()
        if "standalone question" in prompt_text:
            return "What does Alexandria use with python?"
        if "Rewrite the user's question" in prompt_text:
            return "python"
        if "strict fact-checker" in prompt_text:
            return json.dumps(
                {
                    "verified": True,
                    "issues": [],
                    "final_answer": answer_text,
                }
            )
        return json.dumps(
            {
                "reasoning": "Snippet [1] directly supports the answer.",
                "draft_answer": answer_text,
            }
        )

    app = create_app(store=store, llm=RunnableLambda(fake_llm))
    return TestClient(app)


def test_health_endpoint_returns_ok(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "alexandria"}


def test_documents_endpoint_initially_empty(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    response = client.get("/api/documents")

    assert response.status_code == 200
    assert response.json() == {"total_chunks": 0, "files": []}


def test_upload_and_list_documents(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    upload_resp = client.post(
        "/api/upload",
        files=[("files", ("notes.txt", b"Python is used to build Alexandria.", "text/plain"))],
    )

    assert upload_resp.status_code == 200
    body = upload_resp.json()
    assert body["indexed_files"] == ["notes.txt"]
    assert body["chunks_added"] > 0
    assert body["total_chunks"] == body["chunks_added"]

    docs_resp = client.get("/api/documents")
    assert docs_resp.status_code == 200
    assert docs_resp.json()["files"] == ["notes.txt"]


def test_upload_unsupported_file_returns_400(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    response = client.post(
        "/api/upload",
        files=[("files", ("data.csv", b"a,b,c", "text/csv"))],
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_ask_returns_answer_and_sources(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path, answer_text="Alexandria uses Python [1].")

    client.post(
        "/api/upload",
        files=[("files", ("python_guide.txt", b"Alexandria uses Python and FastAPI.", "text/plain"))],
    )

    response = client.post("/api/ask", json={"question": "What does Alexandria use?", "k": 3})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Alexandria uses Python [1]."
    assert data["sources"] == [{"source": "python_guide.txt", "page": 1}]
    assert data["verified"] is True
    assert data["reasoning"] == "Snippet [1] directly supports the answer."
    assert data["verification_notes"] == []


def test_ask_accepts_conversation_history(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path, answer_text="Alexandria uses Python [1].")

    client.post(
        "/api/upload",
        files=[("files", ("python_guide.txt", b"Alexandria uses Python and FastAPI.", "text/plain"))],
    )

    response = client.post(
        "/api/ask",
        json={
            "question": "πως λεγεται;",
            "k": 3,
            "history": [
                {"role": "user", "content": "Tell me about Alexandria"},
                {"role": "assistant", "content": "Alexandria is a RAG app."},
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Alexandria uses Python [1]."
    assert data["sources"] == [{"source": "python_guide.txt", "page": 1}]
    assert data["rewritten_query"] == "What does Alexandria use with python?"


def test_ask_blank_question_returns_400(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    response = client.post("/api/ask", json={"question": "   ", "k": 3})

    assert response.status_code == 400


def test_delete_document_removes_file_and_chunks(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    client.post(
        "/api/upload",
        files=[
            ("files", ("a.txt", b"Python notes inside file A.", "text/plain")),
            ("files", ("b.txt", b"Cooking notes inside file B.", "text/plain")),
        ],
    )

    delete_resp = client.delete("/api/documents/a.txt")
    assert delete_resp.status_code == 200
    body = delete_resp.json()
    assert body["deleted_file"] == "a.txt"
    assert body["chunks_removed"] > 0
    assert body["total_chunks"] > 0

    docs_resp = client.get("/api/documents")
    assert docs_resp.status_code == 200
    assert docs_resp.json()["files"] == ["b.txt"]


def test_delete_missing_document_returns_404(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    response = client.delete("/api/documents/missing.txt")

    assert response.status_code == 404
