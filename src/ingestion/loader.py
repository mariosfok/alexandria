"""Document loader for extracting text and metadata from TXT and PDF files using LangChain."""

from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document


# File extensions currently supported by Alexandria
SUPPORTED_EXTENSIONS = {".txt", ".pdf"}


def load_txt(file_path: Path) -> list[Document]:
    """Read a plain text (.txt) file and return it as a LangChain Document list."""
    # TextLoader reads the file into LangChain Document objects (using UTF-8 for Greek/Unicode)
    loaded_docs = TextLoader(str(file_path), encoding="utf-8").load()

    documents: list[Document] = []
    for doc in loaded_docs:
        text = doc.page_content.strip()

        # Skip empty files so we do not store blank documents later
        if not text:
            continue

        # Replace default metadata with clean, consistent keys for citations and filtering
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "file_type": "txt",
                    "page": 1,
                },
            )
        )

    return documents


def load_pdf(file_path: Path) -> list[Document]:
    """Read a PDF file and return one LangChain Document per non-empty page."""
    # PyMuPDFLoader extracts each page as a separate Document with 0-based page numbers
    loaded_pages = PyMuPDFLoader(str(file_path)).load()

    documents: list[Document] = []
    for doc in loaded_pages:
        page_text = doc.page_content.strip()

        # Ignore blank pages (e.g. cover images without selectable text)
        if not page_text:
            continue

        # Convert 0-based PDF page index to 1-based human-readable page number
        page_number = int(doc.metadata.get("page", 0)) + 1

        # Keep only the clean metadata keys we need (Chroma requires simple metadata values)
        documents.append(
            Document(
                page_content=page_text,
                metadata={
                    "source": file_path.name,
                    "file_type": "pdf",
                    "page": page_number,
                },
            )
        )

    return documents


def load_file(file_path: str | Path) -> list[Document]:
    """Load a single supported file (.txt or .pdf) into LangChain Document objects."""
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
