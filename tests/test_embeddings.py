import math
import sys
import unittest
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models.chunk import Chunk
from app.services.embeddings import BGEEmbedder
from app.services.embeddings.bge import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_MODEL_NAME,
    QUERY_INSTRUCTION,
)


class FakeEncoder:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = []

    def encode(
        self,
        sentences,
        *,
        batch_size,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar,
    ):
        self.calls.append(
            {
                "sentences": list(sentences),
                "batch_size": batch_size,
                "convert_to_numpy": convert_to_numpy,
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
            }
        )
        return self.vectors[: len(sentences)]


class BGEEmbedderTests(unittest.TestCase):
    def test_default_model_and_dimension_match_bge_base(self):
        encoder = FakeEncoder([[1.0] * DEFAULT_EMBEDDING_DIMENSION])
        embedder = BGEEmbedder(encoder=encoder)

        result = embedder.embed_passages(["A passage"])

        self.assertEqual(embedder.model_name, DEFAULT_MODEL_NAME)
        self.assertEqual(result[0].dimension, 768)
        self.assertEqual(result[0].model_version, "v1.5")
        self.assertAlmostEqual(math.sqrt(sum(value**2 for value in result[0].vector)), 1.0)

    def test_vectors_are_normalized_even_when_encoder_output_is_not(self):
        embedder = BGEEmbedder(
            encoder=FakeEncoder([[3.0, 4.0]]),
            expected_dimension=2,
        )

        result = embedder.embed_passages(["passage"])[0]

        self.assertEqual(result.vector, [0.6, 0.8])

    def test_batch_encoding_passes_batch_size_and_keeps_model_version(self):
        encoder = FakeEncoder([[3.0, 4.0], [0.0, 2.0], [5.0, 12.0]])
        embedder = BGEEmbedder(
            model_name="org/custom-embedding",
            revision="commit-sha",
            batch_size=2,
            expected_dimension=2,
            encoder=encoder,
        )

        results = embedder.embed_passages(["one", "two", "three"])

        self.assertEqual(len(results), 3)
        self.assertEqual(encoder.calls[0]["sentences"], ["one", "two", "three"])
        self.assertEqual(encoder.calls[0]["batch_size"], 2)
        self.assertTrue(encoder.calls[0]["normalize_embeddings"])
        self.assertEqual(results[0].model_version, "commit-sha")

    def test_model_name_revision_and_device_configure_lazy_model_loading(self):
        created = {}

        def factory(model_name, **options):
            created["model_name"] = model_name
            created["options"] = options
            return FakeEncoder([[1.0, 0.0]])

        embedder = BGEEmbedder(
            model_name="org/custom-embedding",
            revision="revision-123",
            device="cpu",
            expected_dimension=2,
            encoder_factory=factory,
        )

        result = embedder.embed_passages(["passage"])

        self.assertEqual(created["model_name"], "org/custom-embedding")
        self.assertEqual(created["options"], {"revision": "revision-123", "device": "cpu"})
        self.assertEqual(result[0].model_name, "org/custom-embedding")

    def test_query_is_prefixed_but_passages_and_chunk_embed_text_are_not(self):
        encoder = FakeEncoder([[1.0, 0.0]] * 3)
        embedder = BGEEmbedder(
            expected_dimension=2,
            encoder=encoder,
        )
        chunk = Chunk(
            id=uuid.uuid4(),
            doc_id=uuid.uuid4(),
            doc_version=1,
            section_path="section",
            content_type="paragraph",
            text="citation text",
            embed_text="title | section | contextual embedding text",
            token_count=2,
            element_ids=[],
            strategy="structure_aware",
        )

        embedder.embed_passages(["plain passage"])
        chunk_result = embedder.embed_chunks([chunk])
        embedder.embed_query("find relevant passages")

        self.assertEqual(encoder.calls[0]["sentences"], ["plain passage"])
        self.assertEqual(
            encoder.calls[1]["sentences"],
            ["title | section | contextual embedding text"],
        )
        self.assertEqual(
            encoder.calls[2]["sentences"],
            [f"{QUERY_INSTRUCTION}find relevant passages"],
        )
        self.assertEqual(chunk_result[0].chunk_id, chunk.id)
        self.assertEqual(chunk_result[0].embedding.dimension, 2)

    def test_chunk_embedding_rejects_missing_embed_text_without_falling_back(self):
        chunk = Chunk(
            id=uuid.uuid4(),
            doc_id=uuid.uuid4(),
            doc_version=1,
            section_path="section",
            content_type="paragraph",
            text="raw text must not be used",
            embed_text="",
            token_count=0,
            element_ids=[],
            strategy="structure_aware",
        )
        encoder = FakeEncoder([])
        embedder = BGEEmbedder(expected_dimension=2, encoder=encoder)

        with self.assertRaisesRegex(ValueError, "has no embed_text"):
            embedder.embed_chunks([chunk])
        self.assertEqual(encoder.calls, [])


if __name__ == "__main__":
    unittest.main()
