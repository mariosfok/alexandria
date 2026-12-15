"""Simple CLI entrypoint for indexing documents and asking questions with Alexandria."""

import argparse

from langchain_core.documents import Document

from src.embeddings.embedder import get_embeddings
from src.rag.chain import DEFAULT_LLM_MODEL, ask_question, get_llm
from src.rag.ingest import ingest_path
from src.vectorstore.chroma_store import get_vector_store


def format_sources(sources: list[Document]) -> list[str]:
    """Deduplicate (source, page) pairs while preserving the order they appeared."""
    seen: set[tuple[str, object]] = set()
    formatted: list[str] = []

    for doc in sources:
        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "?")
        key = (source, page)
        if key not in seen:
            seen.add(key)
            formatted.append(f"{source} (page {page})")

    return formatted


def main() -> None:
    """Parse CLI arguments and run either the 'ingest' or 'ask' subcommand."""
    parser = argparse.ArgumentParser(
        description="Alexandria — Personal Knowledge Base Assistant (LangChain + Gemini)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: ingest <path>
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Load, chunk, and index a file or directory into ChromaDB.",
    )
    ingest_parser.add_argument("path", help="Path to a .txt/.pdf file or folder.")
    ingest_parser.add_argument(
        "--persist-dir",
        default="data/chroma_db",
        help="Directory where ChromaDB stores its data (default: data/chroma_db).",
    )
    ingest_parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Maximum characters per chunk (default: 1000).",
    )
    ingest_parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=150,
        help="Overlapping characters between chunks (default: 150).",
    )

    # Subcommand: ask "<question>"
    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a question against your indexed knowledge base.",
    )
    ask_parser.add_argument("question", help="The question to ask in English or Greek.")
    ask_parser.add_argument(
        "-k",
        type=int,
        default=5,
        help="Number of relevant chunks to retrieve (default: 5).",
    )
    ask_parser.add_argument(
        "--model",
        default=DEFAULT_LLM_MODEL,
        help=f"Gemini model name (default: {DEFAULT_LLM_MODEL}).",
    )
    ask_parser.add_argument(
        "--persist-dir",
        default="data/chroma_db",
        help="Directory where ChromaDB stores its data (default: data/chroma_db).",
    )

    args = parser.parse_args()

    # Both subcommands need the same embedding model and persistent Chroma store
    embeddings = get_embeddings()
    store = get_vector_store(embeddings=embeddings, persist_directory=args.persist_dir)

    if args.command == "ingest":
        count = ingest_path(
            path=args.path,
            store=store,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        print(f"Indexed {count} chunks into '{args.persist_dir}'.")
    elif args.command == "ask":
        llm = get_llm(model_name=args.model)
        response = ask_question(store=store, llm=llm, question=args.question, k=args.k)

        print("\nAnswer:")
        print(response.answer)

        sources = format_sources(response.sources)
        if sources:
            print("\nSources:")
            for item in sources:
                print(f"- {item}")


if __name__ == "__main__":
    main()
