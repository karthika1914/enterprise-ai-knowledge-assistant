
import numpy as np

from app.retrieval.embeddings import Embedder


def test_embedder_returns_correct_dimension():
    embedder = Embedder()
    assert embedder.dimension > 0


def test_document_embeddings_are_normalized():
    embedder = Embedder()
    embeddings = embedder.embed_documents(
        ["Artificial intelligence is useful."]
    )

    assert embeddings.shape[0] == 1
    assert np.isclose(np.linalg.norm(embeddings[0]), 1.0, atol=1e-5)


def test_query_embedding_is_normalized():
    embedder = Embedder()
    embedding = embedder.embed_query("What is artificial intelligence?")

    assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-5)
