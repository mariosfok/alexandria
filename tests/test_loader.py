"""Unit tests for the LangChain TXT and PDF document loader."""

from pathlib import Path

import pymupdf
import pytest
from langchain_core.documents import Document

from src.ingestion.loader import load_directory, load_file


def _create_sample_pdf(pdf_path: Path, pages_text: list[str]) -> None:
    """Helper that creates a real PDF file with the given text on each page."""
    pdf_doc = pymupdf.open()
    for text in pages_text:
        page = pdf_doc.new_page()
        if text:
            # Insert text near the top-left corner of the PDF page
            page.insert_text((72, 72), text)
    pdf_doc.save(pdf_path)
    pdf_doc.close()


def test_load_txt_returns_document_with_metadata(tmp_path: Path) -> None:
    sample_file = tmp_path / "notes.txt"
    sample_file.write_text("Alexandria is a personal RAG assistant.", encoding="utf-8")

    docs = load_file(sample_file)

    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert docs[0].page_content == "Alexandria is a personal RAG assistant."
    assert docs[0].metadata == {
        "source": "notes.txt",
        "file_type": "txt",
        "page": 1,
    }


def test_load_txt_empty_file_returns_empty_list(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n\t  ", encoding="utf-8")

    docs = load_file(empty_file)

    assert docs == []


def test_load_pdf_returns_one_document_per_non_empty_page(tmp_path: Path) -> None:
    pdf_file = tmp_path / "paper.pdf"
    # Page 2 is intentionally blank to verify blank pages are skipped
    _create_sample_pdf(pdf_file, ["Page one content.", "", "Page three content."])

    docs = load_file(pdf_file)

    assert len(docs) == 2
    assert docs[0].page_content == "Page one content."
    assert docs[0].metadata == {"source": "paper.pdf", "file_type": "pdf", "page": 1}
    assert docs[1].page_content == "Page three content."
    assert docs[1].metadata == {"source": "paper.pdf", "file_type": "pdf", "page": 3}


def test_load_file_missing_raises_file_not_found(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.txt"

    with pytest.raises(FileNotFoundError):
        load_file(missing_file)


def test_load_file_unsupported_extension_raises_value_error(tmp_path: Path) -> None:
    unsupported_file = tmp_path / "data.csv"
    unsupported_file.write_text("a,b,c", encoding="utf-8")

    with pytest.raises(ValueError):
        load_file(unsupported_file)


def test_load_directory_loads_supported_files_and_ignores_others(tmp_path: Path) -> None:
    (tmp_path / "a_notes.txt").write_text("First note.", encoding="utf-8")
    _create_sample_pdf(tmp_path / "b_guide.pdf", ["PDF guide text."])
    # Unsupported file should be silently ignored by load_directory
    (tmp_path / "c_ignored.md").write_text("# Ignored markdown", encoding="utf-8")

    docs = load_directory(tmp_path)

    assert len(docs) == 2
    assert docs[0].metadata["source"] == "a_notes.txt"
    assert docs[1].metadata["source"] == "b_guide.pdf"
