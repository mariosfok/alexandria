# Alexandria

> **Status: Work in Progress (Under Active Development)**
> The full end-to-end RAG pipeline is implemented with **LangChain**, **ChromaDB**, **HuggingFace embeddings**, and **Google Gemini**, along with a CLI (`main.py`). Phase 6 (retrieval evaluation and search improvements) is up next.

A **Personal Knowledge Base Assistant** built with **Retrieval-Augmented Generation (RAG)** using **LangChain**, **ChromaDB**, **HuggingFace embeddings**, and **Google Gemini** so every stage is modular, clean, and easy to follow.

---

## What Alexandria Does

Alexandria lets you build a private, searchable knowledge base from your own documents and ask questions in natural language (supporting both English and Greek):

- **Load Personal Documents:** Import `.txt` and `.pdf` files using LangChain's `TextLoader` and `PyMuPDFLoader` while keeping clean metadata (`source`, `file_type`, `page`).
- **Chunk & Index Locally:** Split long documents with `RecursiveCharacterTextSplitter` and convert them into normalized vector embeddings with `HuggingFaceEmbeddings` (`paraphrase-multilingual-MiniLM-L12-v2`).
- **Semantic Search:** Store and query chunks persistently in a local **ChromaDB** store (`langchain-chroma`) using cosine similarity, deterministic IDs (upsert), and metadata filtering.
- **Grounded Answers with Citations:** Retrieve the most relevant chunks, pass them to **Google Gemini** (`langchain-google-genai`), and generate answers backed by **source citations**.
- **Evaluation (Planned):** Measure retrieval quality (e.g., `Precision@K`, `Recall@K`) and iterate on chunking, reranking, and search strategies.

---

## Architecture Overview

```text
Documents (TXT / PDF)
  -> LangChain Loaders (TextLoader / PyMuPDFLoader)             [Implemented]
  -> RecursiveCharacterTextSplitter (with overlap)              [Implemented]
  -> HuggingFaceEmbeddings (multilingual, normalized)           [Implemented]
  -> LangChain Chroma (persistent store + cosine search)        [Implemented]
  -> Retriever + Prompt + Google Gemini (langchain-google-genai)[Implemented]
  -> Answer + Source Citations + CLI (main.py)                  [Implemented]
```

---

## Project Roadmap

- [x] **Phase 1 — Python Foundations**: project structure, virtual environment, unit testing with `pytest`.
- [x] **Phase 2 — Document Processing**: TXT/PDF loading (`TextLoader`, `PyMuPDFLoader`), clean metadata, `RecursiveCharacterTextSplitter`.
- [x] **Phase 3 — Embeddings**: multilingual vector representations via `HuggingFaceEmbeddings`.
- [x] **Phase 4 — Vector Database**: persistent `Chroma` store, cosine similarity search, `upsert` deduplication, metadata filtering.
- [x] **Phase 5 — RAG Pipeline**: end-to-end ingestion, retriever, prompt template, Google Gemini (`langchain-google-genai`), source citations, and CLI (`main.py`).
- [ ] **Phase 6 — Evaluation & Improvements**: `Precision@K`, `Recall@K`, evaluation dataset, reranking, and hybrid search.

---

## Project Structure

```text
alexandria/
├── app.py                        # Streamlit web UI for uploading docs and chatting
├── main.py                       # CLI for ingesting documents and asking questions
├── .env.example                  # Template for your GOOGLE_API_KEY
├── src/
│   ├── ingestion/
│   │   ├── loader.py             # LangChain TextLoader & PyMuPDFLoader + clean metadata
│   │   └── chunker.py            # RecursiveCharacterTextSplitter wrapper
│   ├── embeddings/
│   │   └── embedder.py           # HuggingFaceEmbeddings setup
│   ├── vectorstore/
│   │   └── chroma_store.py       # Persistent LangChain Chroma store & upsert helpers
│   └── rag/
│       ├── ingest.py             # End-to-end ingestion (load -> chunk -> store)
│       └── chain.py              # Retriever, prompt template, and Gemini LCEL chain
├── tests/
│   ├── test_loader.py
│   ├── test_chunker.py
│   ├── test_embedder.py
│   ├── test_vectorstore.py
│   └── test_rag.py
├── requirements.txt
└── pyproject.toml
```

---

## Getting Started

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

3. **Configure your Google Gemini API key:**
   Copy `.env.example` to `.env` and add your key from Google AI Studio:
   ```text
   GOOGLE_API_KEY=your_real_api_key_here
   ```

4. **Index your documents and ask questions (CLI or Web UI):**
   ```bash
   python main.py ingest documents/
   python main.py ask "What are the main ideas in my notes?"
   ```
   Or launch the Streamlit Web UI:
   ```bash
   streamlit run app.py
   ```

5. **Run the test suite:**
   ```bash
   pytest -v
   ```
