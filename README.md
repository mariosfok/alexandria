# Alexandria

> **Status: Work in Progress (Under Active Development)**
> The end-to-end **Self-Checking RAG** pipeline is implemented with **LangChain**, **ChromaDB**, **HuggingFace embeddings**, and **Google Gemini**, exposed via a **FastAPI REST API** (`src/api/server.py`) with a **React (Vite)** web frontend (`frontend/`) and a **CLI** (`main.py`).

A **Personal Knowledge Base Assistant** built with **Retrieval-Augmented Generation (RAG)** using **LangChain**, **ChromaDB**, **HuggingFace embeddings**, **Google Gemini**, **FastAPI**, and **React** so every stage is modular, clean, and easy to follow.

---

## What Alexandria Does

Alexandria lets you build a private, searchable knowledge base from your own documents and ask questions in natural language (supporting both English and Greek):

- **Load Personal Documents:** Import `.txt` and `.pdf` files using LangChain's `TextLoader` and `PyMuPDFLoader` while keeping clean metadata (`source`, `file_type`, `page`).
- **Chunk & Index Locally:** Split long documents with `RecursiveCharacterTextSplitter` and convert them into normalized vector embeddings with `HuggingFaceEmbeddings` (`paraphrase-multilingual-MiniLM-L12-v2`).
- **Persistent Vector Store & Clean Re-indexing:** Store and query chunks persistently in a local **ChromaDB** store (`langchain-chroma`) using cosine similarity, deterministic chunk IDs (`{source}::p{page}::c{chunk_index}`), automatic stale-chunk cleanup on re-upload, and document deletion by filename.
- **4-Stage Self-Checking RAG with Conversation Context:**
  - **Follow-up Contextualization:** Resolves follow-up questions using recent chat history before searching.
  - **Stage 1 — Search:** Retrieves relevant chunks with a relevance threshold (`min_score`), automatically rewrites the query once if needed, and falls back to the highest-scoring top-K candidates.
  - **Stage 2 — Reason & Draft:** Generates structured reasoning and a grounded Markdown draft answer with inline `[1]`, `[2]` citations using **Google Gemini** (`langchain-google-genai`).
  - **Stage 3 — Self-Check / Verify:** Fact-checks the draft against the retrieved context for hallucinations and citation accuracy, revising the answer if issues are found.
  - **Stage 4 — Cited Sources:** Filters the returned sources to keep only the documents actually cited in the final answer.
- **Web App & CLI Interfaces:** Use Alexandria through the **React (Vite) + FastAPI** web app (drag-and-drop TXT/PDF upload, indexed file list with delete support, Top-K slider, grounded Markdown chat with styled `[n]` citation pills, `Verified`/`Revised` badges, and expandable `Reasoning & Self-Check` and `Sources` panels) or the **CLI** (`main.py`).
- **Evaluation (Planned):** Measure retrieval quality (e.g., `Precision@K`, `Recall@K`) and iterate on chunking, reranking, and search strategies.

---

## Project Structure

```text
alexandria/
├── main.py                           # CLI for ingesting documents and asking questions
├── .env.example                      # Template for your GOOGLE_API_KEY
├── frontend/                         # React (Vite) web frontend
│   └── src/
│       ├── api.js                    # Fetch helpers for FastAPI endpoints
│       ├── App.jsx                   # Root layout & shared state (status, docs, k)
│       ├── index.css                 # Responsive styling & CSS variables
│       └── components/
│           ├── Sidebar.jsx           # Drag-and-drop upload, file list + delete, Top-K slider
│           ├── ChatArea.jsx          # Grounded Q&A chat, history, Self-Check & Sources panels
│           └── MarkdownAnswer.jsx    # GFM Markdown renderer with styled [n] citation pills
├── src/
│   ├── api/
│   │   └── server.py                 # FastAPI REST API (health, list/delete docs, upload, ask)
│   ├── ingestion/
│   │   ├── loader.py                 # LangChain TextLoader & PyMuPDFLoader + clean metadata
│   │   └── chunker.py                # RecursiveCharacterTextSplitter wrapper
│   ├── embeddings/
│   │   └── embedder.py               # HuggingFaceEmbeddings setup (multilingual MiniLM)
│   ├── vectorstore/
│   │   └── chroma_store.py           # Persistent Chroma store, upsert & delete-by-source helpers
│   └── rag/
│       ├── ingest.py                 # End-to-end ingestion (load -> chunk -> cleanup -> store)
│       └── chain.py                  # 4-stage Self-Checking RAG pipeline & Gemini LCEL chains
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

5. **Or run via CLI:**
   ```bash
   python main.py ingest documents/
   python main.py ask "What are the main ideas in my notes?"
   ```

6. **Run the test suite:**
   ```bash
   pytest -v
   ```
