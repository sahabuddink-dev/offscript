import hashlib
import os
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.models.chunk import Chunk
from app.services.embeddings import BGEEmbedder, ChunkEmbedding

DEFAULT_CHROMA_HOST = "localhost"
DEFAULT_CHROMA_PORT = 8005
DEFAULT_UPSERT_BATCH_SIZE = 128


@dataclass(frozen=True)
class DenseSearchResult:
    chunk_id: uuid.UUID
    score: float
    doc_id: uuid.UUID
    doc_version: int
    content_type: str
    page_start: int | None = None
    owner_id: uuid.UUID | None = None
    distance: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page(self) -> int | None:
        return self.page_start

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.metadata:
            return self.metadata[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


class _Collection(Protocol):
    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, str | int]],
    ) -> Any: ...

    def delete(
        self,
        *,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> Any: ...

    def get(
        self,
        *,
        where: dict[str, Any],
        include: list[str],
    ) -> dict[str, Any]: ...

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]: ...


class _ChromaClient(Protocol):
    def get_or_create_collection(
        self,
        *,
        name: str,
        metadata: dict[str, str],
    ) -> _Collection: ...

    def get_collection(
        self,
        *,
        name: str,
    ) -> _Collection: ...


def _collection_name(model_name: str, model_version: str) -> str:
    identity = f"{model_name}:{model_version}"
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", identity).strip("._-").lower()
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"offscript_{slug[:40]}_{digest}"


def _build_document_filter(allowed_document_ids: Sequence[uuid.UUID | str]) -> dict[str, Any]:
    cleaned_ids = [str(doc_id).strip() for doc_id in allowed_document_ids if str(doc_id).strip()]
    unique_ids = list(dict.fromkeys(cleaned_ids))
    if not unique_ids:
        return {}
    if len(unique_ids) == 1:
        return {"doc_id": unique_ids[0]}
    return {"doc_id": {"$in": unique_ids}}


class ChromaVectorIndex:
    """Persist BGE vectors and retrieval metadata in a model-versioned collection."""

    def __init__(
        self,
        embedder: BGEEmbedder | Any | None = None,
        *,
        client: _ChromaClient | None = None,
        host: str | None = None,
        port: int | None = None,
        batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
        client_factory: Callable[..., _ChromaClient] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Chroma upsert batch size must be positive.")
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("ChromaDB port must be between 1 and 65535.")

        self.embedder = embedder or BGEEmbedder()
        self.batch_size = batch_size
        self.host = host or os.getenv("CHROMA_HOST", DEFAULT_CHROMA_HOST)
        configured_port = os.getenv("CHROMA_PORT")
        self.port = port or (int(configured_port) if configured_port else DEFAULT_CHROMA_PORT)
        self._client = client
        self._client_factory = client_factory
        self._collection: _Collection | None = None

    @property
    def collection_name(self) -> str:
        return _collection_name(self.embedder.model_name, self.embedder.model_version)

    def _get_client(self) -> _ChromaClient:
        if self._client is not None:
            return self._client
        factory = self._client_factory
        if factory is None:
            try:
                import chromadb
            except ImportError as error:
                raise RuntimeError(
                    "ChromaDB indexing requires the chromadb package."
                ) from error
            factory = chromadb.HttpClient
        self._client = factory(host=self.host, port=self.port)
        return self._client

    def _get_collection(self) -> _Collection:
        if self._collection is not None:
            return self._collection
        client = self._get_client()
        self._collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "embedding_model": self.embedder.model_name,
                "embedding_model_version": self.embedder.model_version,
                "hnsw:space": "cosine",
            },
        )
        return self._collection

    def _get_existing_collection(self) -> _Collection | None:
        if self._collection is not None:
            return self._collection

        client = self._get_client()
        if hasattr(client, "get_collection"):
            try:
                self._collection = client.get_collection(name=self.collection_name)
                return self._collection
            except Exception:
                return None

        if hasattr(client, "collections") and self.collection_name not in client.collections:
            return None

        try:
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "embedding_model": self.embedder.model_name,
                    "embedding_model_version": self.embedder.model_version,
                    "hnsw:space": "cosine",
                },
            )
            return self._collection
        except Exception:
            return None

    @staticmethod
    def _metadata(chunk: Chunk) -> dict[str, str | int]:
        metadata: dict[str, str | int] = {
            "doc_id": str(chunk.doc_id),
            "doc_version": chunk.doc_version,
            "content_type": chunk.content_type,
        }
        if chunk.owner_id is not None:
            metadata["owner_id"] = str(chunk.owner_id)
        if chunk.page_start is not None:
            metadata["page_start"] = chunk.page_start
        return metadata

    @staticmethod
    def _version_filter(doc_id: uuid.UUID, doc_version: int) -> dict[str, Any]:
        return {
            "$and": [
                {"doc_id": str(doc_id)},
                {"doc_version": doc_version},
            ]
        }

    def upsert_chunks(self, chunks: Sequence[Chunk]) -> int:
        """Embed and upsert chunks in batches; chunk text is never sent to Chroma."""
        collection = self._get_collection()
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            embedded: list[ChunkEmbedding] = self.embedder.embed_chunks(batch)
            if [result.chunk_id for result in embedded] != [chunk.id for chunk in batch]:
                raise ValueError("Embedder results do not match the input chunk IDs and order.")
            collection.upsert(
                ids=[str(chunk.id) for chunk in batch],
                embeddings=[result.embedding.vector for result in embedded],
                metadatas=[self._metadata(chunk) for chunk in batch],
            )
        return len(chunks)

    def delete_document_version(self, doc_id: uuid.UUID, doc_version: int) -> None:
        if doc_version < 1:
            raise ValueError("Document version must be a positive integer.")
        self._get_collection().delete(
            where=self._version_filter(doc_id, doc_version),
        )

    def delete_document(self, doc_id: uuid.UUID) -> None:
        """Delete all vector embeddings for this document across all versions."""
        self._get_collection().delete(
            where={"doc_id": str(doc_id)},
        )

    def reindex_document_version(
        self,
        chunks: Sequence[Chunk],
        *,
        doc_id: uuid.UUID,
        doc_version: int,
    ) -> int:
        """Upsert current chunks, then remove stale IDs from this document version."""
        if doc_version < 1:
            raise ValueError("Document version must be a positive integer.")
        if any(chunk.doc_id != doc_id or chunk.doc_version != doc_version for chunk in chunks):
            raise ValueError("Reindex input must match the requested document and version.")

        indexable_chunks = [
            chunk
            for chunk in chunks
            if not getattr(chunk, "is_parent", False) and (chunk.embed_text or "").strip()
        ]
        collection = self._get_collection()
        version_filter = self._version_filter(doc_id, doc_version)
        existing_ids = collection.get(
            where=version_filter,
            include=["metadatas"],
        )["ids"]
        current_ids = {str(chunk.id) for chunk in indexable_chunks}

        if indexable_chunks:
            self.upsert_chunks(indexable_chunks)
        stale_ids = [chunk_id for chunk_id in existing_ids if chunk_id not in current_ids]
        if stale_ids:
            collection.delete(ids=stale_ids)
        return len(indexable_chunks)

    def query_similarity(
        self,
        query_vector: Sequence[float],
        top_k: int | Sequence[uuid.UUID | str] = 10,
        allowed_document_ids: Sequence[uuid.UUID | str] | None = None,
    ) -> list[DenseSearchResult]:
        """Perform dense vector search against ChromaDB filtered by authorized document IDs.

        Chunk text is never retrieved or returned; PostgreSQL remains the single source of truth.
        An empty or missing allowed_document_ids scope fails closed and returns an empty list.
        """
        # Support positional query_similarity(query_vector, allowed_document_ids)
        if not isinstance(top_k, int) and isinstance(top_k, Sequence):
            allowed_document_ids = top_k
            top_k = 10

        if query_vector is None or len(query_vector) == 0:
            raise ValueError("Query vector cannot be empty.")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("Search limit top_k must be positive.")
        if not allowed_document_ids:
            return []

        doc_filter = _build_document_filter(allowed_document_ids)
        if not doc_filter:
            return []

        collection = self._get_existing_collection()
        if collection is None:
            return []

        effective_top_k = top_k
        if hasattr(collection, "count"):
            try:
                total_count = collection.count()
                if total_count == 0:
                    return []
                effective_top_k = min(top_k, total_count)
            except Exception:
                pass

        query_embedding = [float(v) for v in query_vector]
        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=effective_top_k,
                where=doc_filter,
                include=["metadatas", "distances"],
            )
        except Exception as error:
            error_msg = str(error).lower()
            if "empty" in error_msg or "0 elements" in error_msg or "no elements" in error_msg:
                return []
            raise

        ids_list = results.get("ids") or []
        if not ids_list or not ids_list[0]:
            return []

        chunk_ids = ids_list[0]
        distances_list = results.get("distances") or []
        distances = (
            distances_list[0]
            if distances_list and distances_list[0] is not None
            else [None] * len(chunk_ids)
        )
        metadatas_list = results.get("metadatas") or []
        metadatas = (
            metadatas_list[0]
            if metadatas_list and metadatas_list[0] is not None
            else [{}] * len(chunk_ids)
        )

        search_results: list[DenseSearchResult] = []
        for raw_id, dist, meta in zip(chunk_ids, distances, metadatas, strict=False):
            meta_dict = meta or {}
            dist_float = float(dist) if dist is not None else None
            score = 1.0 - dist_float if dist_float is not None else 0.0

            raw_doc_id = meta_dict.get("doc_id")
            doc_id = uuid.UUID(str(raw_doc_id)) if raw_doc_id else uuid.UUID(int=0)

            raw_owner_id = meta_dict.get("owner_id")
            owner_id = uuid.UUID(str(raw_owner_id)) if raw_owner_id else None

            page_start = meta_dict.get("page_start")
            page_start_int = int(page_start) if page_start is not None else None

            doc_version = int(meta_dict.get("doc_version", 1))
            content_type = str(meta_dict.get("content_type", "unknown"))

            search_results.append(
                DenseSearchResult(
                    chunk_id=uuid.UUID(str(raw_id)),
                    score=score,
                    doc_id=doc_id,
                    doc_version=doc_version,
                    content_type=content_type,
                    page_start=page_start_int,
                    owner_id=owner_id,
                    distance=dist_float,
                    metadata=meta_dict,
                )
            )

        search_results.sort(key=lambda item: item.score, reverse=True)
        return search_results
