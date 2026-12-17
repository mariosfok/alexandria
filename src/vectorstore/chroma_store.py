"""ChromaDB vector store setup and helpers using LangChain's Chroma integration.

Example search using LangChain directly:
    results = store.similarity_search_with_relevance_scores(
        query,
        k=5,
        filter={"source": "x.pdf"},
    )
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def get_vector_store(
    embeddings: Embeddings,
    collection_name: str = "alexandria",
    persist_directory: str | Path = "data/chroma_db",
) -> Chroma:
    """Create or open a persistent LangChain Chroma vector store."""
    path = Path(persist_directory)
    path.mkdir(parents=True, exist_ok=True)

    # Configure cosine distance to match normalized unit vectors from get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(path),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_chunk_id(document: Document) -> str:
    """Create a deterministic string ID for a document chunk.

    Using a predictable ID (based on source, page, and chunk index) lets us
    safely re-index the same file without creating duplicate entries.
    """
    source = document.metadata.get("source", "unknown")
    page = document.metadata.get("page", 0)
    chunk_index = document.metadata.get("chunk_index", 0)
    return f"{source}::p{page}::c{chunk_index}"


def add_chunks(store: Chroma, chunks: list[Document]) -> int:
    """Add or update chunk Documents in the Chroma store using deterministic IDs.

    Returns:
        The number of chunks stored.
    """
    if not chunks:
        return 0

    ids = [build_chunk_id(chunk) for chunk in chunks]

    # langchain_chroma performs an upsert when IDs are provided, so existing
    # chunks with the same ID are updated instead of duplicated
    store.add_documents(chunks, ids=ids)
    return len(chunks)


def delete_document_chunks(store: Chroma, source: str) -> int:
    """Delete all stored chunks that belong to a given source filename.

    Returns:
        The number of chunks removed from ChromaDB.
    """
    # Query Chroma for only the chunk IDs whose metadata["source"] matches `source`
    matching = store.get(where={"source": source}, include=[])
    ids = matching.get("ids") or []

    if not ids:
        return 0

    # Remove all matching chunk IDs from the vector store
    store.delete(ids=ids)
    return len(ids)
