# Alexandria

A Personal Knowledge Base Assistant built with **Retrieval-Augmented Generation (RAG)** from scratch in Python.

Upload documents (TXT, PDF) and ask questions over them to receive grounded answers with source citations — built step by step without high-level RAG frameworks so every stage of the pipeline is transparent and well understood.

## Architecture Overview

```text
Documents (TXT / PDF)
  -> Document Loader (text extraction + metadata)
  -> Text Chunker (splitting with overlap)
  -> Embedding Model (text to vectors)
  -> Vector Store (ChromaDB)
  -> Retriever (semantic search, Top-K)
  -> LLM (answer generation from retrieved context)
  -> Answer + Source Citations
```

## Learning Roadmap

- [ ] **Phase 1 — Python Foundations**: functions, data structures, classes, file handling, JSON, exceptions, virtual environments.
- [ ] **Phase 2 — Document Processing**: TXT/PDF reading, metadata extraction, cleaning, chunking with overlap.
- [ ] **Phase 3 — Embeddings & Semantic Search**: vector representations, cosine similarity, embedding models.
- [ ] **Phase 4 — Vector Database**: ChromaDB, insert/query, metadata filtering, Top-K retrieval.
- [ ] **Phase 5 — RAG Pipeline**: retrieval, context construction, prompting, local LLM integration, source citations.
- [ ] **Phase 6 — Evaluation & Improvements**: Precision@K, Recall@K, reranking, hybrid search, evaluation datasets.
