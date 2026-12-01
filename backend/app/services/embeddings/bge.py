import math
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.models.chunk import Chunk

DEFAULT_MODEL_NAME = "BAAI/bge-base-en-v1.5"
DEFAULT_MODEL_VERSION = "v1.5"
DEFAULT_EMBEDDING_DIMENSION = 768
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_ENCODER_CACHE: dict[tuple[str, str | None, str | None], Any] = {}
_ENCODER_CACHE_LOCK = threading.Lock()


class _SentenceEncoder(Protocol):
    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> Any: ...


@dataclass(frozen=True)
class EmbeddingVector:
    vector: list[float]
    model_name: str
    model_version: str
    dimension: int


@dataclass(frozen=True)
class ChunkEmbedding:
    chunk_id: uuid.UUID
    embedding: EmbeddingVector


class BGEEmbedder:
    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        model_version: str | None = None,
        revision: str | None = None,
        batch_size: int = 32,
        device: str | None = None,
        expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        encoder: _SentenceEncoder | None = None,
        encoder_factory: Callable[..., _SentenceEncoder] | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Embedding model name cannot be empty.")
        if model_version is not None and not model_version.strip():
            raise ValueError("Embedding model version cannot be empty.")
        if revision is not None and not revision.strip():
            raise ValueError("Embedding model revision cannot be empty.")
        if batch_size < 1:
            raise ValueError("Embedding batch size must be positive.")
        if expected_dimension < 1:
            raise ValueError("Expected embedding dimension must be positive.")

        self.model_name = model_name
        self.model_version = model_version or revision or (
            DEFAULT_MODEL_VERSION
            if model_name == DEFAULT_MODEL_NAME
            else model_name
        )
        self.revision = revision
        self.batch_size = batch_size
        self.device = device
        self.expected_dimension = expected_dimension
        self._encoder = encoder
        self._encoder_factory = encoder_factory

    def _get_encoder(self) -> _SentenceEncoder:
        if self._encoder is not None:
            return self._encoder

        options: dict[str, Any] = {}
        if self.revision is not None:
            options["revision"] = self.revision
        if self.device is not None:
            options["device"] = self.device

        if self._encoder_factory is not None:
            self._encoder = self._encoder_factory(self.model_name, **options)
            return self._encoder

        cache_key = (self.model_name, self.revision, self.device)
        with _ENCODER_CACHE_LOCK:
            cached = _ENCODER_CACHE.get(cache_key)
            if cached is None:
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as error:
                    raise RuntimeError(
                        "BGE embedding requires sentence-transformers. "
                        "Install the backend dependencies before loading the model."
                    ) from error
                cached = SentenceTransformer(self.model_name, **options)
                _ENCODER_CACHE[cache_key] = cached
            self._encoder = cached
        return self._encoder

    def _encode(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding input must contain non-empty strings.")

        encoded = self._get_encoder().encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        rows = encoded.tolist() if hasattr(encoded, "tolist") else encoded
        if len(rows) != len(texts):
            raise ValueError(
                f"Embedding model returned {len(rows)} vectors for {len(texts)} inputs."
            )

        results: list[EmbeddingVector] = []
        for row in rows:
            vector = [float(value) for value in row]
            dimension = len(vector)
            if dimension != self.expected_dimension:
                raise ValueError(
                    f"Embedding model returned dimension {dimension}; "
                    f"expected {self.expected_dimension}."
                )
            if not all(math.isfinite(value) for value in vector):
                raise ValueError("Embedding model returned non-finite values.")

            norm = math.sqrt(sum(value * value for value in vector))
            if norm == 0:
                raise ValueError("Embedding model returned a zero vector.")
            normalized = [value / norm for value in vector]
            results.append(
                EmbeddingVector(
                    vector=normalized,
                    model_name=self.model_name,
                    model_version=self.model_version,
                    dimension=dimension,
                )
            )
        return results

    def embed_passages(self, passages: Sequence[str]) -> list[EmbeddingVector]:
        """Embed passage text as-is; passage instructions must not be added."""
        return self._encode(passages)

    def embed_chunks(self, chunks: Sequence[Chunk]) -> list[ChunkEmbedding]:
        """Embed chunks exclusively from their contextual `embed_text` field."""
        for chunk in chunks:
            if not chunk.embed_text or not chunk.embed_text.strip():
                raise ValueError(f"Chunk {chunk.id} has no embed_text.")

        embeddings = self._encode([chunk.embed_text for chunk in chunks])
        return [
            ChunkEmbedding(chunk_id=chunk.id, embedding=embedding)
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

    def embed_query(self, query: str) -> EmbeddingVector:
        if not query.strip():
            raise ValueError("Embedding query cannot be empty.")
        return self._encode([f"{QUERY_INSTRUCTION}{query}"])[0]
