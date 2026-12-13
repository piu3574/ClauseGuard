"""
Embedding provider interface + default implementation.

Design:
  - EmbeddingProvider is a simple abstract base class.  Swap it out in
    config or dependency injection without touching the rest of the code.
  - SentenceTransformerEmbedder is the default local provider using
    all-MiniLM-L6-v2, which produces exactly 384-dimensional vectors —
    matching the VECTOR(384) column in policy_chunks.
  - The provider is verified at construction time: if it produces a
    dimension mismatch against EXPECTED_DIMS it raises immediately so the
    problem surfaces at startup, not at query time.

To switch providers later:
  1. Implement EmbeddingProvider.
  2. Set EMBEDDING_PROVIDER in .env (when wiring is added).
  3. Ensure the new model also outputs 384 dims, or add a migration to
     alter the vector column size.
"""

from __future__ import annotations

import abc
import asyncio
from functools import lru_cache
from threading import RLock
from typing import Callable

import numpy as np

# Dimension expected by the existing VECTOR(384) pgvector column.
EXPECTED_DIMS = 384
_EMBEDDING_LOCK = RLock()


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class EmbeddingProvider(abc.ABC):
    """
    All embedding providers must implement this interface.
    `embed` accepts a list of strings and returns a 2-D float32 numpy array
    of shape (len(texts), dims).
    """

    @abc.abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return embeddings with shape (N, dims), dtype float32."""

    @property
    @abc.abstractmethod
    def dims(self) -> int:
        """Number of dimensions produced by this provider."""

    def count_tokens(self, text: str) -> int:
        """Count model input tokens, including special tokens when available."""
        raise NotImplementedError("This embedding provider does not expose its tokenizer.")

    @property
    def max_sequence_length(self) -> int | None:
        """Maximum input length before the provider truncates, if known."""
        return None


# ---------------------------------------------------------------------------
# Default provider: local sentence-transformers
# ---------------------------------------------------------------------------

class SentenceTransformerEmbedder(EmbeddingProvider):
    """
    Local embedder using sentence-transformers all-MiniLM-L6-v2.

    - No API key required.
    - Model is downloaded once to ~/.cache/huggingface on first use.
    - Produces 384-dimensional float32 vectors.
    - CPU inference is used by default; GPU is used automatically if available.
    """

    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        # Import deferred so tests can patch this class without loading torch
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, local_files_only=True)
        self._dims = self._verify_dims()

    def _verify_dims(self) -> int:
        """Encode a single test sentence and confirm dimensions match the schema."""
        test_vec = self._model.encode(["dimension check"])
        actual = int(test_vec.shape[1])
        if actual != EXPECTED_DIMS:
            raise RuntimeError(
                f"Embedding model '{self.MODEL_NAME}' produces {actual}-dimensional "
                f"vectors but the database schema expects {EXPECTED_DIMS}. "
                f"Either change the model or run a migration to ALTER the vector column."
            )
        return actual

    @property
    def dims(self) -> int:
        return self._dims

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Encode a batch of texts.

        Returns:
            np.ndarray of shape (len(texts), 384), dtype float32.
        """
        if not texts:
            return np.empty((0, self._dims), dtype=np.float32)

        vectors = self._model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,  # unit vectors → cosine sim = dot product
        )
        return vectors.astype(np.float32)

    def count_tokens(self, text: str) -> int:
        """Count with the same local tokenizer used by all-MiniLM-L6-v2."""
        tokenizer = getattr(self._model, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Sentence Transformers did not expose its tokenizer.")
        return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))

    @property
    def max_sequence_length(self) -> int:
        return int(self._model.max_seq_length)


# ---------------------------------------------------------------------------
# Module-level singleton — loaded lazily so tests can run without torch
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_embedder() -> EmbeddingProvider:
    """Return the shared embedder instance (created on first call)."""
    return SentenceTransformerEmbedder()


async def embed_texts_async(
    texts: list[str],
    *,
    provider: EmbeddingProvider | None = None,
    provider_factory: Callable[[], EmbeddingProvider] | None = None,
) -> np.ndarray:
    """Run model loading and synchronous embedding outside the async event loop.

    The lock preserves the prior serialized access to the shared local model and
    prevents concurrent first-use calls from loading multiple model instances.
    No database/session objects are passed to the worker thread.
    """
    def run_embedding() -> np.ndarray:
        with _EMBEDDING_LOCK:
            selected = provider or (provider_factory or get_embedder)()
            return selected.embed(texts)

    return await asyncio.to_thread(run_embedding)
