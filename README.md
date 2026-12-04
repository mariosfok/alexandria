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
