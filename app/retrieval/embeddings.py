"""Turn text into vectors with a Hugging Face sentence-transformers model."""

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Wraps an embedding model so the rest of the app never touches it directly."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        # Only bge models are trained to expect this instruction on queries.
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed many passages. Returns an array of shape (len(texts), dimension)."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,  # length 1, so dot product = cosine similarity
            show_progress_bar=len(texts) > 50,
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one search question. Returns an array of shape (dimension,)."""
        return self.model.encode(
            self.query_prefix + query,
            normalize_embeddings=True,
        )