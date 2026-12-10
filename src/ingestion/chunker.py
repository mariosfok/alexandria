"""Document chunker built with LangChain's RecursiveCharacterTextSplitter."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split LangChain Documents into smaller overlapping chunks while preserving metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size"
        )

    # RecursiveCharacterTextSplitter tries splitting on paragraphs, then lines,
    # then spaces, and only falls back to individual characters if needed
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[Document] = []
    for document in documents:
        # Skip whitespace-only documents
        if not document.page_content.strip():
            continue

        # Split one document at a time so chunk_index restarts at 0 per page/file;
        # split_documents automatically copies the original metadata to every chunk
        pieces = splitter.split_documents([document])
        for index, piece in enumerate(pieces):
            piece.metadata["chunk_index"] = index
            chunks.append(piece)

    return chunks
