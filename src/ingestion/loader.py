"""Document loader for extracting text and metadata from TXT and PDF files."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF library for reading PDF files


# File extensions currently supported by Alexandria
SUPPORTED_EXTENSIONS = {".txt", ".pdf"}


@dataclass
class Document:
    """Represents a loaded piece of text along with its source metadata.

    Attributes:
        text: The extracted text content.
        metadata: Extra info used later for filtering and source citations
            (e.g. source filename, file type, page number).
    """

    text: str
    metadata: dict[str, Any]


def load_txt(file_path: Path) -> list[Document]:
    """Read a plain text (.txt) file and return it as a Document list."""
    # Open the file using UTF-8 encoding so Greek and other Unicode characters work
    content = file_path.read_text(encoding="utf-8").strip()

    # Skip empty files so we do not store blank documents later
    if not content:
        return []

    return [
        Document(
            text=content,
            metadata={
                "source": file_path.name,
                "file_type": "txt",
                "page": 1,
            },
        )
    ]


def load_pdf(file_path: Path) -> list[Document]:
    """Read a PDF file and return one Document per non-empty page."""
    documents: list[Document] = []

    # 'with' ensures the PDF file is properly closed even if an error occurs
    with pymupdf.open(file_path) as pdf_doc:
        # start=1 so page numbers match human-readable PDF page numbers
        for page_number, page in enumerate(pdf_doc, start=1):
            page_text = page.get_text("text").strip()

            # Ignore blank pages (e.g. cover images without selectable text)
            if not page_text:
                continue

            documents.append(
                Document(
                    text=page_text,
                    metadata={
                        "source": file_path.name,
                        "file_type": "pdf",
                        "page": page_number,
                    },
                )
            )

    return documents


def load_file(file_path: str | Path) -> list[Document]:
    """Load a single supported file (.txt or .pdf) into Document objects."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    extension = path.suffix.lower()

    if extension == ".txt":
        return load_txt(path)
    if extension == ".pdf":
        return load_pdf(path)

    raise ValueError(
        f"Unsupported file type '{extension}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def load_directory(directory_path: str | Path) -> list[Document]:
    """Load all supported files from a directory (sorted by filename)."""
    dir_path = Path(directory_path)

    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {dir_path}")
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {dir_path}")

    all_documents: list[Document] = []

    # Sort entries so documents are always loaded in a predictable order
    for entry in sorted(dir_path.iterdir()):
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            all_documents.extend(load_file(entry))

    return all_documents
