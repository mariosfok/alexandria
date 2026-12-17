"""FastAPI server exposing Alexandria's ingestion and Q&A endpoints for the React UI."""

import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_chroma import Chroma
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from src.embeddings.embedder import get_embeddings
from src.ingestion.loader import SUPPORTED_EXTENSIONS
from src.rag.chain import DEFAULT_LLM_MODEL, ask_question, get_llm
from src.rag.ingest import ingest_path
from src.vectorstore.chroma_store import delete_document_chunks, get_vector_store


DEFAULT_PERSIST_DIR = "data/chroma_db"


# --- Pydantic request & response schemas (validate JSON automatically) ---


class ChatMessage(BaseModel):
    """A previous turn in the conversation used to resolve follow-up questions."""

    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    """JSON body expected by POST /api/ask."""

    question: str = Field(..., min_length=1, description="User question in English or Greek.")
    k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve.")
    history: list[ChatMessage] = Field(
        default_factory=list,
        description="Recent conversation turns for follow-up context.",
    )


class SourceItem(BaseModel):
    """A single document citation returned alongside an answer."""

    source: str
    page: int | str


class AskResponse(BaseModel):
    """JSON response returned by POST /api/ask."""

    answer: str
    sources: list[SourceItem]
    reasoning: str = ""
    verified: bool = False
    verification_notes: list[str] = Field(default_factory=list)
    rewritten_query: str | None = None


class DocumentsResponse(BaseModel):
    """Summary of what is currently indexed in ChromaDB."""

    total_chunks: int
    files: list[str]


class UploadResponse(BaseModel):
    """Summary returned after uploading and indexing one or more files."""

    indexed_files: list[str]
    chunks_added: int
    total_chunks: int


class DeleteDocumentResponse(BaseModel):
    """Summary returned after deleting a document from ChromaDB."""

    deleted_file: str
    chunks_removed: int
    total_chunks: int


def _extract_unique_files(store: Chroma) -> tuple[int, list[str]]:
    """Read stored metadata from Chroma and return (total_chunks, sorted_filenames)."""
    data = store.get(include=["metadatas"])
    ids = data.get("ids") or []
    metadatas = data.get("metadatas") or []

    filenames: set[str] = set()
    for meta in metadatas:
        if meta and meta.get("source"):
            filenames.add(str(meta["source"]))

    return len(ids), sorted(filenames)


def create_app(
    store: Chroma | None = None,
    llm: Runnable | None = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Accepting optional `store` and `llm` makes the API easy to test with
    temporary databases and fake models, while defaulting to lazy-loaded
    production instances when run with uvicorn.
    """
    app = FastAPI(
        title="Alexandria API",
        description="REST API for the Alexandria Personal RAG Assistant.",
        version="0.1.0",
    )

    # Allow requests from the React (Vite) dev server running on port 5173
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Hold lazily initialized resources in a simple dict so inner route functions can share them
    state: dict[str, Any] = {
        "store": store,
        "llm": llm,
    }

    def get_store() -> Chroma:
        """Return the Chroma vector store, creating it once on first request."""
        if state["store"] is None:
            embeddings = get_embeddings()
            state["store"] = get_vector_store(
                embeddings=embeddings,
                persist_directory=persist_directory,
            )
        return state["store"]

    def get_chat_llm() -> Runnable:
        """Return the Gemini LLM, creating it once on first request."""
        if state["llm"] is None:
            state["llm"] = get_llm(model_name=DEFAULT_LLM_MODEL)
        return state["llm"]

    @app.get("/api/health")
    def health_check() -> dict[str, str]:
        """Simple endpoint so the frontend can verify that the backend is reachable."""
        return {"status": "ok", "service": "alexandria"}

    @app.get("/api/documents", response_model=DocumentsResponse)
    def list_documents() -> DocumentsResponse:
        """Return the number of indexed chunks and the list of indexed filenames."""
        current_store = get_store()
        total_chunks, files = _extract_unique_files(current_store)
        return DocumentsResponse(total_chunks=total_chunks, files=files)

    @app.delete("/api/documents/{filename}", response_model=DeleteDocumentResponse)
    def delete_document(filename: str) -> DeleteDocumentResponse:
        """Remove all chunks belonging to a specific indexed filename."""
        # Path(...).name strips any directory segments for safety
        safe_name = Path(filename).name
        if not safe_name:
            raise HTTPException(status_code=400, detail="Filename cannot be empty.")

        current_store = get_store()
        chunks_removed = delete_document_chunks(current_store, safe_name)

        if chunks_removed == 0:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{safe_name}' was not found in the knowledge base.",
            )

        total_chunks, _ = _extract_unique_files(current_store)
        return DeleteDocumentResponse(
            deleted_file=safe_name,
            chunks_removed=chunks_removed,
            total_chunks=total_chunks,
        )

    @app.post("/api/upload", response_model=UploadResponse)
    async def upload_documents(files: list[UploadFile] = File(...)) -> UploadResponse:
        """Receive uploaded TXT/PDF files, index them into ChromaDB, and return stats."""
        if not files:
            raise HTTPException(status_code=400, detail="No files were uploaded.")

        current_store = get_store()
        indexed_files: list[str] = []
        chunks_added = 0

        # Save uploaded bytes to a temporary folder using the original filenames
        # so metadata['source'] keeps the real filename
        with tempfile.TemporaryDirectory() as tmp_dir:
            for uploaded in files:
                # Path(...).name strips any directory path for safety
                filename = Path(uploaded.filename or "").name
                extension = Path(filename).suffix.lower()

                if extension not in SUPPORTED_EXTENSIONS:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Unsupported file type '{extension}' for '{filename}'. "
                            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
                        ),
                    )

                file_path = Path(tmp_dir) / filename
                content = await uploaded.read()
                file_path.write_bytes(content)

                chunks_added += ingest_path(file_path, current_store)
                indexed_files.append(filename)

        total_chunks, _ = _extract_unique_files(current_store)
        return UploadResponse(
            indexed_files=indexed_files,
            chunks_added=chunks_added,
            total_chunks=total_chunks,
        )

    @app.post("/api/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        """Retrieve relevant chunks from ChromaDB and generate a grounded answer."""
        if not payload.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        current_store = get_store()

        try:
            current_llm = get_chat_llm()
            response = ask_question(
                store=current_store,
                llm=current_llm,
                question=payload.question,
                k=payload.k,
                history=[msg.model_dump() for msg in payload.history],
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except Exception as err:
            raise HTTPException(status_code=500, detail=f"Failed to generate answer: {err}") from err

        # Deduplicate (source, page) citations while preserving retrieval order
        seen: set[tuple[str, int | str]] = set()
        sources: list[SourceItem] = []
        for doc in response.sources:
            source_name = str(doc.metadata.get("source", "unknown"))
            page: int | str = doc.metadata.get("page", "?")
            key = (source_name, page)
            if key not in seen:
                seen.add(key)
                sources.append(SourceItem(source=source_name, page=page))

        return AskResponse(
            answer=response.answer,
            sources=sources,
            reasoning=response.reasoning,
            verified=response.verified,
            verification_notes=response.verification_notes,
            rewritten_query=response.rewritten_query,
        )

    return app


# Default app instance used when running: uvicorn src.api.server:app --reload
app = create_app()
