# Alexandria

> **Status: Work in Progress (Under Active Development)**
> The end-to-end RAG pipeline is implemented with **LangChain**, **ChromaDB**, **HuggingFace embeddings**, and **Google Gemini**, exposed via a **FastAPI REST API** (`src/api/server.py`) with a **React (Vite)** web frontend (`frontend/`), plus a **Streamlit Web UI** (`app.py`) and a **CLI** (`main.py`).

A **Personal Knowledge Base Assistant** built with **Retrieval-Augmented Generation (RAG)** using **LangChain**, **ChromaDB**, **HuggingFace embeddings**, **Google Gemini**, **FastAPI**, and **React** so every stage is modular, clean, and easy to follow.

---

## What Alexandria Does

Alexandria lets you build a private, searchable knowledge base from your own documents and ask questions in natural language (supporting both English and Greek):

- **Load Personal Documents:** Import `.txt` and `.pdf` files using LangChain's `TextLoader` and `PyMuPDFLoader` while keeping clean metadata (`source`, `file_type`, `page`).
- **Chunk & Index Locally:** Split long documents with `RecursiveCharacterTextSplitter` and convert them into normalized vector embeddings with `HuggingFaceEmbeddings` (`paraphrase-multilingual-MiniLM-L12-v2`).
- **Semantic Search:** Store and query chunks persistently in a local **ChromaDB** store (`langchain-chroma`) using cosine similarity, deterministic IDs (upsert), and metadata filtering.
- **Grounded Answers with Citations:** Retrieve the most relevant chunks, pass them to **Google Gemini** (`langchain-google-genai`), and generate answers backed by **source citations**.
- **Multiple Interfaces:** Use Alexandria through the **React (Vite) + FastAPI** web app (document upload sidebar, indexed file list, Top-K slider, grounded chat with expandable citations), the **Streamlit Web UI**, or the **CLI**.
- **Evaluation (Planned):** Measure retrieval quality (e.g., `Precision@K`, `Recall@K`) and iterate on chunking, reranking, and search strategies.

---

## Project Structure

```text
alexandria/
├── app.py                            # Streamlit web UI for uploading docs and chatting
├── main.py                           # CLI for ingesting documents and asking questions
├── .env.example                      # Template for your GOOGLE_API_KEY
├── frontend/                         # React (Vite) web frontend
│   └── src/
│       ├── api.js                    # Fetch helpers for FastAPI endpoints
│       ├── App.jsx                   # Root layout & shared state (status, docs, k)
│       ├── index.css                 # Responsive styling & CSS variables
│       └── components/
│           ├── Sidebar.jsx           # TXT/PDF upload, indexed file list, Top-K slider
│           └── ChatArea.jsx          # Grounded Q&A chat & expandable source citations
├── src/
│   ├── api/
│   │   └── server.py                 # FastAPI REST API (/api/health, /documents, /upload, /ask)
│   ├── ingestion/
│   │   ├── loader.py                 # LangChain TextLoader & PyMuPDFLoader + clean metadata
│   │   └── chunker.py                # RecursiveCharacterTextSplitter wrapper
│   ├── embeddings/
│   │   └── embedder.py               # HuggingFaceEmbeddings setup
│   ├── vectorstore/
│   │   └── chroma_store.py           # Persistent LangChain Chroma store & upsert helpers
│   └── rag/
│       ├── ingest.py                 # End-to-end ingestion (load -> chunk -> store)
│       └── chain.py                  # Retriever, prompt template, and Gemini LCEL chain
├── tests/
│   ├── test_api.py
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

1. **Create and activate a Python virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install backend dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your Google Gemini API key:**
   Copy `.env.example` to `.env` and add your key from Google AI Studio:
   ```text
   GOOGLE_API_KEY=your_real_api_key_here
   ```

4. **Run the React + FastAPI Web App (2 terminals):**
   ```bash
   # Terminal 1 — FastAPI backend (Swagger docs at http://localhost:8000/docs)
   uvicorn src.api.server:app --reload

   # Terminal 2 — React (Vite) frontend (opens at http://localhost:5173)
   npm --prefix frontend install
   npm --prefix frontend run dev
   ```

5. **Or run via CLI / Streamlit:**
   ```bash
   # CLI
   python main.py ingest documents/
   python main.py ask "What are the main ideas in my notes?"

   # Streamlit Web UI
   streamlit run app.py
   ```

6. **Run the test suite:**
   ```bash
   pytest -v
   ```
