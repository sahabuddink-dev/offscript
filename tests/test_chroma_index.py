import math
import sys
import unittest
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models.chunk import Chunk
from app.services.embeddings.bge import ChunkEmbedding, EmbeddingVector
from app.services.vector_index import ChromaVectorIndex, DenseSearchResult


class FakeEmbedder:
    def __init__(self, *, model_name="BAAI/bge-base-en-v1.5", model_version="v1.5"):
        self.model_name = model_name
        self.model_version = model_version
        self.calls = []

    def embed_chunks(self, chunks):
        self.calls.append([chunk.id for chunk in chunks])
        return [
            ChunkEmbedding(
                chunk_id=chunk.id,
                embedding=EmbeddingVector(
                    vector=[0.6, 0.8],
                    model_name=self.model_name,
                    model_version=self.model_version,
                    dimension=2,
                ),
            )
            for chunk in chunks
        ]


class FakeCollection:
    def __init__(self):
        self.records = {}
        self.upsert_calls = []
        self.delete_calls = []
        self.query_calls = []

    def count(self):
        return len(self.records)

    def upsert(self, *, ids, embeddings, metadatas):
        self.upsert_calls.append(
            {"ids": ids, "embeddings": embeddings, "metadatas": metadatas}
        )
        for chunk_id, embedding, metadata in zip(ids, embeddings, metadatas, strict=True):
            self.records[chunk_id] = {"embedding": embedding, "metadata": metadata}

    def delete(self, *, ids=None, where=None):
        self.delete_calls.append({"ids": ids, "where": where})
        if ids is not None:
            for chunk_id in ids:
                self.records.pop(chunk_id, None)
            return
        for chunk_id, record in list(self.records.items()):
            if self._matches(record["metadata"], where):
                del self.records[chunk_id]

    def get(self, *, where, include):
        self.asserted_include = include
        return {
            "ids": [
                chunk_id
                for chunk_id, record in self.records.items()
                if self._matches(record["metadata"], where)
            ]
        }

    def query(self, *, query_embeddings, n_results, where=None, include=None):
        self.query_calls.append(
            {
                "query_embeddings": query_embeddings,
                "n_results": n_results,
                "where": where,
                "include": include,
            }
        )
        q_vec = query_embeddings[0] if query_embeddings else []
        matched = []
        for chunk_id, record in self.records.items():
            if where and not self._matches(record["metadata"], where):
                continue
            dist = self._cosine_distance(q_vec, record["embedding"])
            matched.append((chunk_id, dist, record["metadata"]))

        matched.sort(key=lambda item: item[1])
        matched = matched[:n_results]

        return {
            "ids": [[m[0] for m in matched]],
            "distances": [[m[1] for m in matched]],
            "metadatas": [[m[2] for m in matched]],
        }

    @staticmethod
    def _cosine_distance(vec1, vec2):
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 1.0
        dot = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        if norm1 == 0 or norm2 == 0:
            return 1.0
        cos_sim = dot / (norm1 * norm2)
        return max(0.0, min(2.0, 1.0 - cos_sim))

    @staticmethod
    def _matches(metadata, where):
        if not where:
            return True
        for key, condition in where.items():
            if key == "$and":
                if not all(FakeCollection._matches(metadata, cond) for cond in condition):
                    return False
            elif key == "$or":
                if not any(FakeCollection._matches(metadata, cond) for cond in condition):
                    return False
            elif isinstance(condition, dict):
                val = metadata.get(key)
                if "$in" in condition and val not in condition["$in"]:
                    return False
                if "$eq" in condition and val != condition["$eq"]:
                    return False
            else:
                if metadata.get(key) != condition:
                    return False
        return True


class FakeClient:
    def __init__(self):
        self.collections = {}
        self.collection_metadata = {}

    def get_or_create_collection(self, *, name, metadata):
        self.collection_metadata[name] = metadata
        return self.collections.setdefault(name, FakeCollection())

    def get_collection(self, *, name):
        if name not in self.collections:
            raise ValueError(f"Collection {name} does not exist.")
        return self.collections[name]


def make_chunk(
    *,
    chunk_id=None,
    doc_id=None,
    doc_version=1,
    owner_id=None,
    page_start=2,
):
    return Chunk(
        id=chunk_id or uuid.uuid4(),
        doc_id=doc_id or uuid.uuid4(),
        doc_version=doc_version,
        owner_id=owner_id,
        page_start=page_start,
        page_end=page_start,
        section_path="section",
        content_type="paragraph",
        text="original text stays in PostgreSQL",
        embed_text="title | section | contextual embedding text",
        token_count=5,
        element_ids=[],
        strategy="structure_aware",
    )


class ChromaVectorIndexTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeClient()
        self.embedder = FakeEmbedder()
        self.index = ChromaVectorIndex(
            self.embedder,
            client=self.client,
            batch_size=2,
        )

    def test_upsert_batches_embeddings_and_does_not_store_text(self):
        doc_id = uuid.uuid4()
        owner_id = uuid.uuid4()
        chunks = [
            make_chunk(doc_id=doc_id, owner_id=owner_id, page_start=page)
            for page in range(1, 4)
        ]

        count = self.index.upsert_chunks(chunks)

        collection = self.client.collections[self.index.collection_name]
        self.assertEqual(count, 3)
        self.assertEqual(self.embedder.calls, [[chunk.id for chunk in chunks[:2]], [chunks[2].id]])
        self.assertEqual(len(collection.upsert_calls), 2)
        stored = collection.records[str(chunks[0].id)]
        self.assertEqual(
            stored["metadata"],
            {
                "doc_id": str(doc_id),
                "doc_version": 1,
                "owner_id": str(owner_id),
                "page_start": 1,
                "content_type": "paragraph",
            },
        )
        self.assertNotIn("text", stored)
        self.assertNotIn("document", stored)

    def test_collection_isolated_by_model_name_and_version(self):
        first_collection = self.index.collection_name
        changed_version = ChromaVectorIndex(
            FakeEmbedder(model_version="v2"),
            client=self.client,
        ).collection_name
        changed_model = ChromaVectorIndex(
            FakeEmbedder(model_name="BAAI/other", model_version="v1.5"),
            client=self.client,
        ).collection_name

        self.assertNotEqual(first_collection, changed_version)
        self.assertNotEqual(first_collection, changed_model)
        self.assertTrue(first_collection.startswith("offscript_"))

        self.index.upsert_chunks([make_chunk()])
        version_two_index = ChromaVectorIndex(
            FakeEmbedder(model_version="v2"),
            client=self.client,
        )
        version_two_index.upsert_chunks([make_chunk()])
        self.assertIn(first_collection, self.client.collections)
        self.assertIn(changed_version, self.client.collections)
        self.assertNotEqual(
            self.client.collections[first_collection],
            self.client.collections[changed_version],
        )

    def test_delete_is_scoped_to_document_version(self):
        doc_id = uuid.uuid4()
        chunks = [
            make_chunk(doc_id=doc_id, doc_version=1),
            make_chunk(doc_id=doc_id, doc_version=2),
            make_chunk(doc_id=uuid.uuid4(), doc_version=1),
        ]
        self.index.upsert_chunks(chunks)

        self.index.delete_document_version(doc_id, 1)

        collection = self.client.collections[self.index.collection_name]
        self.assertEqual(
            set(collection.records),
            {str(chunks[1].id), str(chunks[2].id)},
        )
        self.assertEqual(
            collection.delete_calls[-1]["where"],
            {
                "$and": [
                    {"doc_id": str(doc_id)},
                    {"doc_version": 1},
                ]
            },
        )

    def test_reindex_upserts_current_chunks_and_removes_stale_ids(self):
        doc_id = uuid.uuid4()
        stale = make_chunk(doc_id=doc_id)
        retained = make_chunk(doc_id=doc_id, page_start=4)
        other_version = make_chunk(doc_id=doc_id, doc_version=2)
        self.index.upsert_chunks([stale, retained, other_version])

        replacement = make_chunk(
            doc_id=doc_id,
            chunk_id=retained.id,
            page_start=8,
        )
        added = make_chunk(doc_id=doc_id, page_start=9)
        count = self.index.reindex_document_version(
            [replacement, added],
            doc_id=doc_id,
            doc_version=1,
        )

        collection = self.client.collections[self.index.collection_name]
        self.assertEqual(count, 2)
        self.assertEqual(
            set(collection.records),
            {str(retained.id), str(added.id), str(other_version.id)},
        )
        self.assertEqual(
            collection.records[str(retained.id)]["metadata"]["page_start"],
            8,
        )
        self.assertNotIn(str(stale.id), collection.records)

    def test_reindex_rejects_chunks_from_another_version(self):
        doc_id = uuid.uuid4()
        with self.assertRaisesRegex(ValueError, "match the requested document"):
            self.index.reindex_document_version(
                [make_chunk(doc_id=doc_id, doc_version=2)],
                doc_id=doc_id,
                doc_version=1,
            )

    def test_unset_optional_metadata_is_omitted(self):
        chunk = make_chunk(owner_id=None, page_start=None)

        self.index.upsert_chunks([chunk])

        metadata = self.client.collections[self.index.collection_name].records[
            str(chunk.id)
        ]["metadata"]
        self.assertNotIn("owner_id", metadata)
        self.assertNotIn("page_start", metadata)

    def test_query_similarity_returns_ranked_results(self):
        doc_id = uuid.uuid4()
        chunk_close = make_chunk(doc_id=doc_id)
        chunk_mid = make_chunk(doc_id=doc_id)
        chunk_far = make_chunk(doc_id=doc_id)

        class MultiVectorEmbedder(FakeEmbedder):
            def embed_chunks(self, chunks):
                vector_map = {
                    chunk_close.id: [0.6, 0.8],
                    chunk_mid.id: [0.0, 1.0],
                    chunk_far.id: [-0.6, -0.8],
                }
                return [
                    ChunkEmbedding(
                        chunk_id=c.id,
                        embedding=EmbeddingVector(
                            vector=vector_map[c.id],
                            model_name=self.model_name,
                            model_version=self.model_version,
                            dimension=2,
                        ),
                    )
                    for c in chunks
                ]

        index = ChromaVectorIndex(
            MultiVectorEmbedder(),
            client=self.client,
        )
        index.upsert_chunks([chunk_close, chunk_mid, chunk_far])

        results = index.query_similarity(
            query_vector=[0.6, 0.8],
            top_k=2,
            allowed_document_ids=[doc_id],
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].chunk_id, chunk_close.id)
        self.assertEqual(results[1].chunk_id, chunk_mid.id)
        self.assertAlmostEqual(results[0].score, 1.0, places=4)
        self.assertAlmostEqual(results[0].distance, 0.0, places=4)
        self.assertAlmostEqual(results[1].score, 0.8, places=4)
        self.assertAlmostEqual(results[1].distance, 0.2, places=4)
        self.assertGreater(results[0].score, results[1].score)

    def test_query_similarity_returns_metadata_without_chunk_text(self):
        doc_id = uuid.uuid4()
        owner_id = uuid.uuid4()
        chunk = make_chunk(
            doc_id=doc_id,
            doc_version=3,
            owner_id=owner_id,
            page_start=12,
        )
        chunk.content_type = "table"

        self.index.upsert_chunks([chunk])

        results = self.index.query_similarity(
            query_vector=[0.6, 0.8],
            top_k=5,
            allowed_document_ids=[doc_id],
        )

        self.assertEqual(len(results), 1)
        res = results[0]
        self.assertIsInstance(res, DenseSearchResult)
        self.assertEqual(res.chunk_id, chunk.id)
        self.assertEqual(res.doc_id, doc_id)
        self.assertEqual(res.doc_version, 3)
        self.assertEqual(res.page_start, 12)
        self.assertEqual(res.page, 12)
        self.assertEqual(res.content_type, "table")
        self.assertEqual(res.owner_id, owner_id)
        self.assertIsInstance(res.score, float)
        self.assertIsInstance(res.distance, float)
        self.assertFalse(hasattr(res, "text"))
        self.assertNotIn("text", res.metadata)

        self.assertEqual(res["chunk_id"], chunk.id)
        self.assertEqual(res["doc_id"], doc_id)
        self.assertEqual(res["page"], 12)
        self.assertEqual(res.get("page_start"), 12)
        self.assertEqual(res.get("nonexistent", "default_val"), "default_val")

    def test_query_similarity_applies_document_filtering(self):
        doc_1 = uuid.uuid4()
        doc_2 = uuid.uuid4()
        doc_3 = uuid.uuid4()

        chunk_1 = make_chunk(doc_id=doc_1)
        chunk_2 = make_chunk(doc_id=doc_2)
        chunk_3 = make_chunk(doc_id=doc_3)

        self.index.upsert_chunks([chunk_1, chunk_2, chunk_3])

        res_single = self.index.query_similarity(
            query_vector=[0.6, 0.8],
            top_k=10,
            allowed_document_ids=[doc_1],
        )
        self.assertEqual(len(res_single), 1)
        self.assertEqual(res_single[0].chunk_id, chunk_1.id)
        collection = self.client.collections[self.index.collection_name]
        self.assertEqual(collection.query_calls[-1]["where"], {"doc_id": str(doc_1)})

        res_multi = self.index.query_similarity(
            query_vector=[0.6, 0.8],
            top_k=10,
            allowed_document_ids=[doc_1, doc_2],
        )
        self.assertEqual(len(res_multi), 2)
        chunk_ids = {r.chunk_id for r in res_multi}
        self.assertEqual(chunk_ids, {chunk_1.id, chunk_2.id})
        self.assertNotIn(chunk_3.id, chunk_ids)
        self.assertEqual(
            collection.query_calls[-1]["where"],
            {"doc_id": {"$in": [str(doc_1), str(doc_2)]}},
        )

    def test_query_similarity_empty_permissions_fails_closed(self):
        chunk = make_chunk()
        self.index.upsert_chunks([chunk])
        collection = self.client.collections[self.index.collection_name]
        collection.query_calls.clear()

        res_empty = self.index.query_similarity(
            query_vector=[0.6, 0.8],
            top_k=5,
            allowed_document_ids=[],
        )
        self.assertEqual(res_empty, [])
        self.assertEqual(len(collection.query_calls), 0)

        res_none = self.index.query_similarity(
            query_vector=[0.6, 0.8],
            top_k=5,
            allowed_document_ids=None,
        )
        self.assertEqual(res_none, [])
        self.assertEqual(len(collection.query_calls), 0)

    def test_query_similarity_missing_collection_returns_empty(self):
        fresh_client = FakeClient()
        fresh_index = ChromaVectorIndex(
            FakeEmbedder(model_name="BAAI/bge-base-en-v1.5", model_version="v_unindexed"),
            client=fresh_client,
        )

        results = fresh_index.query_similarity(
            query_vector=[0.6, 0.8],
            top_k=5,
            allowed_document_ids=[uuid.uuid4()],
        )
        self.assertEqual(results, [])

    def test_query_similarity_validates_inputs(self):
        doc_id = uuid.uuid4()
        with self.assertRaisesRegex(ValueError, "Query vector cannot be empty"):
            self.index.query_similarity([], top_k=5, allowed_document_ids=[doc_id])

        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.index.query_similarity([0.6, 0.8], top_k=0, allowed_document_ids=[doc_id])

        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.index.query_similarity([0.6, 0.8], top_k=-1, allowed_document_ids=[doc_id])


if __name__ == "__main__":
    unittest.main()
