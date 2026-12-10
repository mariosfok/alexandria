"""Embedding helper using LangChain's HuggingFaceEmbeddings wrapper."""

from langchain_huggingface import HuggingFaceEmbeddings


# Multilingual model that supports both English and Greek text
DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def get_embeddings(model_name: str = DEFAULT_MODEL_NAME) -> HuggingFaceEmbeddings:
    """Create and return a LangChain HuggingFaceEmbeddings instance.

    The returned object implements LangChain's Embeddings interface, providing
    `.embed_documents(texts)` for batch indexing and `.embed_query(text)` for queries.
    """
    # normalize_embeddings=True scales vectors to unit length (1.0) for cosine similarity
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )
