"""End-to-end document ingestion pipeline (load -> chunk -> store)."""

from pathlib import Path

from langchain_chroma import Chroma

from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_directory, load_file
from src.vectorstore.chroma_store import add_chunks, delete_document_chunks


def ingest_path(
    path: str | Path,
    store: Chroma,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> int:
    """Load, chunk, and store a single file or a folder of documents in Chroma.

    Returns:
        The number of chunks indexed into the vector store.
    """
    target = Path(path)

    # Stage 1: Load raw TXT/PDF files into LangChain Document objects
    if target.is_dir():
        docs = load_directory(target)
    else:
        docs = load_file(target)

    # Stage 2: Split documents into overlapping chunks while preserving metadata
    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # Remove any old chunks for the same source file(s) so re-indexing a shorter
    # or edited version does not leave stale chunks behind
    sources = {
        str(doc.metadata["source"])
        for doc in docs
        if doc.metadata.get("source")
    }
    for source in sources:
        delete_document_chunks(store, source)

    # Stage 3: Compute embeddings (via store) and upsert chunks with deterministic IDs
    return add_chunks(store, chunks)
