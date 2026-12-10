# Alexandria

> **Status: Work in Progress (Under Active Development)**
> Core ingestion, chunking, embedding, and vector storage modules are implemented with **LangChain** and tested; the Gemini retrieval-to-generation RAG chain and CLI are up next.

A **Personal Knowledge Base Assistant** built with **Retrieval-Augmented Generation (RAG)** using **LangChain**, **ChromaDB**, **HuggingFace embeddings**, and **Google Gemini** (planned) so every stage is modular, clean, and easy to follow.

---

## What Alexandria Will Do

Once completed, Alexandria will allow you to build a private, searchable knowledge base from your own documents and ask questions in natural language (supporting both English and Greek):

- **Load Personal Documents:** Import `.txt` and `.pdf` files using LangChain's `TextLoader` and `PyMuPDFLoader` while keeping clean metadata (`source`, `file_type`, `page`).
- **Chunk & Index Locally:** Split long documents with `RecursiveCharacterTextSplitter` and convert them into normalized vector embeddings with `HuggingFaceEmbeddings` (`paraphrase-multilingual-MiniLM-L12-v2`).
- **Semantic Search:** Store and query chunks persistently in a local **ChromaDB** store (`langchain-chroma`) using cosine similarity, deterministic IDs (upsert), and metadata filtering.
- **Grounded Answers with Citations:** Retrieve the most relevant chunks, pass them to **Google Gemini** (`langchain-google-genai`), and generate answers backed by **source citations**.
- **Evaluation:** Measure retrieval quality (e.g., `Precision@K`, `Recall@K`) and iterate on chunking, reranking, and search strategies.

---

## Architecture Overview

```text
Documents (TXT / PDF)
  -> LangChain Loaders (TextLoader / PyMuPDFLoader)       [Implemented]
  -> RecursiveCharacterTextSplitter (with overlap)        [Implemented]
  -> HuggingFaceEmbeddings (multilingual, normalized)     [Implemented]
  -> LangChain Chroma (persistent store + cosine search)  [Implemented]
  -> Retriever + Prompt + Google Gemini (langchain-google-genai) [Planned]
  -> Answer + Source Citations                            [Planned]
```

---

## Project Roadmap

- [x] **Phase 1 — Python Foundations**: project structure, virtual environment, unit testing with `pytest`.
- [x] **Phase 2 — Document Processing**: TXT/PDF loading (`TextLoader`, `PyMuPDFLoader`), clean metadata, `RecursiveCharacterTextSplitter`.
- [x] **Phase 3 — Embeddings**: multilingual vector representations via `HuggingFaceEmbeddings`.
- [x] **Phase 4 — Vector Database**: persistent `Chroma` store, cosine similarity search, `upsert` deduplication, metadata filtering.
- [ ] **Phase 5 — RAG Pipeline**: end-to-end ingestion, retriever, prompt template, Google Gemini (`langchain-google-genai`), source citations, and CLI.
- [ ] **Phase 6 — Evaluation & Improvements**: `Precision@K`, `Recall@K`, evaluation dataset, reranking, and hybrid search.

---

## Project Structure

```text
alexandria/
├── src/
│   ├── ingestion/
│   │   ├── loader.py         # LangChain TextLoader & PyMuPDFLoader + clean metadata
│   │   └── chunker.py        # RecursiveCharacterTextSplitter wrapper
│   ├── embeddings/
│   │   └── embedder.py       # HuggingFaceEmbeddings setup
│   └── vectorstore/
│       └── chroma_store.py   # Persistent LangChain Chroma store & upsert helpers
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
