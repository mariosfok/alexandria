
from src.ingestion.loader import Document


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """
    Split documents into smaller chunks while preserving metadata.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size"
        )

    chunks = []

    for document in documents:
        text = document.text.strip()

        if not text:
            continue

        start = 0
        chunk_index = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Try to avoid splitting in the middle of a word.
            if end < len(text):
                boundary = max(
                    text.rfind(" ", start, end),
                    text.rfind("\n", start, end),
                )

                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:
                metadata = {
                    **document.metadata,
                    "chunk_index": chunk_index,
                }

                chunks.append(
                    Document(
                        text=chunk_text,
                        metadata=metadata,
                    )
                )

                chunk_index += 1

            if end >= len(text):
                break

            start = end - chunk_overlap

    return chunks
