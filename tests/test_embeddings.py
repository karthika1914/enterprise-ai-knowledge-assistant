"""Tests for the embedding wrapper."""

import numpy as np
import pytest

from app.retrieval.embeddings import Embedder


@pytest.fixture(scope="module")
def embedder():
    return Embedder()  # loaded once and shared by every test in this file


def test_dimension_is_positive(embedder):
    assert embedder.dimension > 0


def test_document_embeddings_are_normalized(embedder):
    vectors = embedder.embed_documents(["Artificial intelligence is useful."])
    assert vectors.shape == (1, embedder.dimension)
    assert np.isclose(np.linalg.norm(vectors[0]), 1.0, atol=1e-5)


def test_query_embedding_is_normalized(embedder):
    vector = embedder.embed_query("What is artificial intelligence?")
    assert np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5)


def test_related_text_scores_higher_than_unrelated(embedder):
    docs = embedder.embed_documents(
        [
            "Staff are entitled to 24 vacation days per year.",
            "The cat sat on the mat.",
        ]
    )
    query = embedder.embed_query("How many days of annual leave do employees get?")
    related, unrelated = docs @ query
    assert related > unrelated