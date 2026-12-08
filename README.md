# Alexandria

> **Status: Work in Progress (Under Active Development)**
> Alexandria is currently being built step by step as a learning and thesis project. Core ingestion, chunking, embedding, and vector storage modules are implemented and tested; the retrieval-to-LLM generation pipeline and user interface are still in development.

A **Personal Knowledge Base Assistant** built with **Retrieval-Augmented Generation (RAG)** from scratch in Python — without high-level RAG frameworks — so every stage of the pipeline is transparent, modular, and easy to understand.

---

## What Alexandria Will Do

Once completed, Alexandria will allow you to build a private, searchable knowledge base from your own documents and ask questions in natural language (supporting both English and Greek):

- **Load Personal Documents:** Import `.txt` and `.pdf` files (single files or entire folders) while preserving metadata such as filename and page number.
- **Chunk & Index Locally:** Split long documents into overlapping chunks and convert them into vector embeddings using a multilingual Sentence-Transformers model.
- **Semantic Search:** Store and query document chunks persistently in a local **ChromaDB** vector database using cosine similarity and optional metadata filtering.
- **Grounded Answers with Citations:** Retrieve the most relevant chunks for a question, pass them as context to an LLM, and generate an answer backed by clear **source citations** (document name and page number).
- **Evaluation:** Measure retrieval quality (e.g., `Precision@K`, `Recall@K`) and iterate on chunking, reranking, and search strategies.

---

## Architecture Overview

```text
Documents (TXT / PDF)
  -> Document Loader (text extraction + metadata)     [Implemented]
  -> Text Chunker (splitting with overlap)            [Implemented]
  -> Embedding Model (text to normalized vectors)     [Implemented]
  -> Vector Store (ChromaDB + cosine similarity)      [Implemented]
  -> Retriever (semantic search, Top-K)               [In Progress]
  -> LLM (answer generation from retrieved context)   [Planned]
  -> Answer + Source Citations                        [Planned]
```

---

## Project Roadmap

- [x] **Phase 1 — Python Foundations**: project structure, dataclasses, file handling, exceptions, virtual environment, unit testing with `pytest`.
- [x] **Phase 2 — Document Processing**: TXT/PDF reading (`PyMuPDF`), metadata extraction, text chunking with overlap.
- [x] **Phase 3 — Embeddings**: multilingual vector representations (`paraphrase-multilingual-MiniLM-L12-v2`).
- [x] **Phase 4 — Vector Database**: persistent ChromaDB store, cosine similarity search, `upsert` deduplication, metadata filtering, Top-K retrieval.
- [ ] **Phase 5 — RAG Pipeline**: end-to-end ingestion script, retriever, prompt construction, LLM integration, source citations, and CLI interface.
- [ ] **Phase 6 — Evaluation & Improvements**: `Precision@K`, `Recall@K`, evaluation dataset, reranking, and hybrid search.

---

## Project Structure

```text
alexandria/
├── src/
│   ├── ingestion/
│   │   ├── loader.py         # TXT & PDF document loading + metadata
│   │   └── chunker.py        # Overlapping text chunker
│   ├── embeddings/
│   │   └── embedder.py       # Multilingual Sentence-Transformers embedder
│   └── vectorstore/
│       └── chroma_store.py   # Persistent ChromaDB vector store
├── tests/
│   ├── test_loader.py
│   ├── test_chunker.py
│   ├── test_embedder.py
│   └── test_vectorstore.py
├── requirements.txt
└── pyproject.toml
```

---

## Getting Started (Development)

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the test suite:**
   ```bash
   pytest -v
   ```
