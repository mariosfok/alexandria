"""ChromaDB vector store for persisting and searching document chunks."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from src.ingestion.loader import Document


@dataclass
class SearchResult:
    """Represents a single retrieved chunk and how closely it matched the query.

    Attributes:
        document: The retrieved Document (text + original metadata).
        score: Cosine similarity score (closer to 1.0 means more similar).
    """

    document: Document
    score: float


def _build_chunk_id(document: Document, fallback_index: int) -> str:
    """Create a deterministic, unique string ID for a document chunk.

    Using a predictable ID (based on source, page, and chunk index) lets us
    safely re-index the same file without creating duplicate entries.
    """
    source = document.metadata.get("source", "unknown")
    page = document.metadata.get("page", 0)
    chunk_index = document.metadata.get("chunk_index", fallback_index)
    return f"{source}::p{page}::c{chunk_index}"


class ChromaVectorStore:
    """Wrapper around a ChromaDB collection for storing and searching chunks."""

    def __init__(
        self,
        collection_name: str = "alexandria",
        persist_directory: str | Path | None = "data/chroma_db",
    ) -> None:
        # Use a persistent folder on disk by default; None creates an in-memory DB
        if persist_directory is not None:
            path = Path(persist_directory)
            path.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(path))
        else:
            self.client = chromadb.EphemeralClient()

        # Configure the collection to measure similarity with cosine distance
        # so it matches the normalized vectors from TextEmbedder
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        documents: list[Document],
        embeddings: list[list[float]],
    ) -> int:
        """Store documents together with their precomputed embeddings.

        Returns:
            The number of documents stored.
        """
        if len(documents) != len(embeddings):
            raise ValueError(
                f"Number of documents ({len(documents)}) must match "
                f"number of embeddings ({len(embeddings)})"
            )

        if not documents:
            return 0

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for index, doc in enumerate(documents):
            ids.append(_build_chunk_id(doc, fallback_index=index))
            texts.append(doc.text)
            # ChromaDB requires non-empty metadata dicts when metadatas are provided
            metadatas.append(doc.metadata if doc.metadata else {"source": "unknown"})

        # upsert = insert if new, or update if the same ID already exists
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return len(documents)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Find the top_k most similar chunks to a query embedding.

        Args:
            query_embedding: Vector representation of the user's question.
            top_k: Maximum number of results to return.
            where: Optional metadata filter (e.g. {"source": "notes.pdf"}).

        Returns:
            A list of SearchResult objects ordered from most to least similar.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        total_stored = self.count()
        if total_stored == 0:
            return []

        # ChromaDB expects n_results <= total items in the collection
        n_results = min(top_k, total_stored)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }

        if where is not None:
            query_kwargs["where"] = where

        raw_results = self.collection.query(**query_kwargs)

        # ChromaDB returns nested lists (one list per query); we sent 1 query, so index [0]
        matched_texts = raw_results["documents"][0]
        matched_metadatas = raw_results["metadatas"][0]
        matched_distances = raw_results["distances"][0]

        search_results: list[SearchResult] = []
        for text, metadata, distance in zip(
            matched_texts, matched_metadatas, matched_distances
        ):
            # For cosine space, ChromaDB returns cosine distance = 1 - cosine_similarity
            similarity_score = 1.0 - float(distance)
            search_results.append(
                SearchResult(
                    document=Document(text=text, metadata=metadata or {}),
                    score=similarity_score,
                )
            )

        return search_results

    def count(self) -> int:
        """Return the total number of chunks stored in the collection."""
        return self.collection.count()
