
from src.embeddings.embedder import TextEmbedder


class FakeModel:

    def encode(self, texts, **kwargs):
        return [
            [float(len(text)), 1.0, 2.0]
            for text in texts
        ]


def test_embed_documents():
    embedder = TextEmbedder.__new__(TextEmbedder)
    embedder.model = FakeModel()

    result = embedder.embed_documents(
        ["Python is great", "I love AI"]
    )

    assert len(result) == 2
    assert len(result[0]) == 3


def test_embed_query():
    embedder = TextEmbedder.__new__(TextEmbedder)
    embedder.model = FakeModel()

    result = embedder.embed_query("What is Python?")

    assert len(result) == 3
    assert all(isinstance(value, float) for value in result)


def test_empty_documents():
    embedder = TextEmbedder.__new__(TextEmbedder)
    embedder.model = FakeModel()

    assert embedder.embed_documents([]) == []


def test_empty_query():
    embedder = TextEmbedder.__new__(TextEmbedder)
    embedder.model = FakeModel()

    try:
        embedder.embed_query("   ")
        assert False, "Expected ValueError"
    except ValueError:
        pass
