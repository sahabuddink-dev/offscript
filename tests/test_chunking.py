import sys
import unittest
import uuid
from pathlib import Path

from sqlalchemy.sql.dml import Delete

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models import Chunk, Document
from app.models.processing import DocumentContent
from app.services.chunking.chunker import (
    STRATEGY_NAME,
    build_chunks_for_document,
    chunk_document_content,
    persist_chunks_for_document,
)


class FakeQueryResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class FakeExecutionResult:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class FakeSession:
    def __init__(self, document, rows, chunks=None):
        self.document = document
        self.rows = rows
        self.chunks = list(chunks or [])
        self.flush_count = 0

    def get(self, model, value):
        if model.__name__ == "Document":
            return self.document if self.document.id == value else None
        return None

    def scalars(self, query):
        return FakeQueryResult(self.rows)

    def execute(self, statement):
        if isinstance(statement, Delete):
            params = statement.compile().params
            doc_id = next(value for key, value in params.items() if key.startswith("doc_id"))
            doc_version = next(
                value for key, value in params.items() if key.startswith("doc_version")
            )
            self.chunks = [
                chunk
                for chunk in self.chunks
                if (chunk.doc_id, chunk.doc_version) != (doc_id, doc_version)
            ]
            return FakeExecutionResult(None)
        return FakeExecutionResult(self.document)

    def add_all(self, records):
        self.chunks.extend(records)

    def flush(self):
        self.flush_count += 1


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.document = Document(
            id=uuid.uuid4(),
            filename="Quarterly Report.pdf",
            stored_filename="report.pdf",
            file_type="pdf",
            file_size=100,
            file_path="/tmp/report.pdf",
            status="uploaded",
        )

    def test_structure_aware_prose_chunks_are_built_from_document_content(self):
        item_one = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="heading",
            content={"text": "Introduction"},
            page_number=1,
            content_order=1,
            source={"parser": "pymupdf"},
        )
        item_two = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="paragraph",
            content={"text": "A short paragraph about product revenue growth across the quarter."},
            page_number=1,
            content_order=2,
            source={"parser": "pymupdf"},
        )
        item_three = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="paragraph",
            content={"text": "A second paragraph with additional operating details and stronger context for retrieval."},
            page_number=1,
            content_order=3,
            source={"parser": "pymupdf"},
        )

        chunks = chunk_document_content(
            [item_one, item_two, item_three],
            document_title=self.document.filename,
            strategy_name="structure_aware",
        )

        self.assertTrue(chunks)
        self.assertTrue(all("embed_text" in chunk for chunk in chunks))
        self.assertIn("Introduction", chunks[0]["embed_text"])
        self.assertTrue(chunks[0]["text"])

    def test_table_content_is_kept_in_single_chunk_when_small(self):
        item = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="table",
            content={
                "headers": ["Month", "Revenue"],
                "rows": [["Jan", "100"], ["Feb", "200"], ["Mar", "300"]],
            },
            page_number=2,
            content_order=1,
            source={"parser": "pymupdf"},
        )

        chunks = chunk_document_content(
            [item],
            document_title=self.document.filename,
            strategy_name="structure_aware",
        )

        self.assertTrue(chunks)
        self.assertEqual(chunks[0]["content_type"], "table")
        self.assertIn("Month", chunks[0]["text"])

    def test_build_chunks_for_document_creates_chunk_records(self):
        item = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="paragraph",
            content={"text": "Quarterly revenue increased steadily in every operating segment during the last period."},
            page_number=3,
            content_order=1,
            source={"parser": "pymupdf"},
        )
        session = FakeSession(self.document, [item])

        chunk_records = build_chunks_for_document(session, self.document.id)

        self.assertTrue(chunk_records)
        self.assertEqual(chunk_records[0].doc_id, self.document.id)
        self.assertEqual(chunk_records[0].strategy, STRATEGY_NAME)
        self.assertTrue(chunk_records[0].embed_text)

    def test_persistence_replaces_same_document_version_without_duplicates(self):
        owner_id = uuid.uuid4()
        item = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="paragraph",
            content={"text": "Preserve this original source text for citations."},
            page_number=4,
            content_order=1,
            source={"parser": "pymupdf"},
        )
        previous = Chunk(
            doc_id=self.document.id,
            doc_version=1,
            owner_id=owner_id,
            page_start=1,
            page_end=1,
            section_path="old",
            content_type="paragraph",
            text="stale chunk",
            embed_text="stale context",
            token_count=2,
            element_ids=[uuid.uuid4()],
            strategy="old_strategy",
        )
        other_version = Chunk(
            doc_id=self.document.id,
            doc_version=2,
            owner_id=owner_id,
            page_start=1,
            page_end=1,
            section_path="retained",
            content_type="paragraph",
            text="other version",
            embed_text="other version context",
            token_count=2,
            element_ids=[uuid.uuid4()],
            strategy="structure_aware",
        )
        session = FakeSession(self.document, [item], [previous, other_version])

        first_result = persist_chunks_for_document(
            session,
            self.document.id,
            doc_version=1,
            owner_id=owner_id,
            strategy_name="custom_strategy",
        )
        second_result = persist_chunks_for_document(
            session,
            self.document.id,
            doc_version=1,
            owner_id=owner_id,
            strategy_name="custom_strategy",
        )

        first_children = [c for c in first_result if not c.is_parent]
        second_children = [c for c in second_result if not c.is_parent]
        self.assertEqual(len(first_children), 1)
        self.assertEqual(len(second_children), 1)
        persisted = next(
            chunk for chunk in session.chunks if chunk.doc_version == 1 and not chunk.is_parent
        )
        self.assertEqual(persisted.doc_id, self.document.id)
        self.assertEqual(persisted.owner_id, owner_id)
        self.assertEqual(persisted.page_start, 4)
        self.assertEqual(persisted.page_end, 4)
        self.assertEqual(persisted.element_ids, [item.id])
        self.assertEqual(persisted.text, "Preserve this original source text for citations.")
        self.assertIn(self.document.filename, persisted.embed_text)
        self.assertEqual(persisted.strategy, "custom_strategy")
        self.assertEqual(session.flush_count, 2)

    def test_prose_chunks_keep_section_boundaries_and_element_page_ranges(self):
        first = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="paragraph",
            content={"text": " ".join(["first"] * 420)},
            page_number=1,
            content_order=1,
            source={},
        )
        second = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="paragraph",
            content={"text": "additional page two words"},
            page_number=2,
            content_order=2,
            source={},
        )
        third = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="paragraph",
            content={"text": "second section text"},
            page_number=3,
            content_order=4,
            source={},
        )
        section_items = [
            DocumentContent(
                id=uuid.uuid4(),
                document_id=self.document.id,
                content_type="heading",
                content={"text": "First"},
                page_number=1,
                content_order=0,
                source={},
            ),
            first,
            DocumentContent(
                id=uuid.uuid4(),
                document_id=self.document.id,
                content_type="heading",
                content={"text": "Second"},
                page_number=3,
                content_order=3,
                source={},
            ),
            third,
        ]
        section_items.insert(2, second)

        chunks = chunk_document_content(
            section_items,
            document_title=self.document.filename,
        )

        self.assertEqual(
            [chunk["section_path"] for chunk in chunks],
            ["First", "First", "Second"],
        )
        self.assertEqual(chunks[0]["page_start"], 1)
        self.assertEqual(chunks[0]["page_end"], 1)
        self.assertEqual(chunks[0]["element_ids"], [first.id])
        self.assertEqual(chunks[1]["page_start"], 1)
        self.assertEqual(chunks[1]["page_end"], 2)
        self.assertEqual(chunks[1]["element_ids"], [first.id, second.id])
        self.assertEqual(chunks[2]["page_start"], 3)
        self.assertEqual(chunks[2]["page_end"], 3)
        self.assertEqual(chunks[2]["element_ids"], [third.id])

    def test_chunk_model_is_registered_with_all_blueprint_fields(self):
        required_fields = {
            "id",
            "doc_id",
            "doc_version",
            "owner_id",
            "page_start",
            "page_end",
            "section_path",
            "content_type",
            "text",
            "embed_text",
            "token_count",
            "element_ids",
            "tsv",
        }

        self.assertTrue(required_fields.issubset(Chunk.__table__.columns.keys()))
        self.assertIn("document_chunks", Chunk.metadata.tables)

    def test_chunking_rejects_mixed_document_content(self):
        first = DocumentContent(
            id=uuid.uuid4(),
            document_id=self.document.id,
            content_type="paragraph",
            content={"text": "first document"},
            content_order=1,
            source={},
        )
        second = DocumentContent(
            id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            content_type="paragraph",
            content={"text": "second document"},
            content_order=2,
            source={},
        )

        with self.assertRaisesRegex(ValueError, "exactly one document"):
            chunk_document_content(
                [first, second],
                document_title=self.document.filename,
            )


if __name__ == "__main__":
    unittest.main()
