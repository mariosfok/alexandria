
from sentence_transformers import SentenceTransformer


class TextEmbedder:

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return [
            [float(value) for value in embedding]
            for embedding in embeddings
        ]

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Query cannot be empty")

        embeddings = self.model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return [float(value) for value in embeddings[0]]
