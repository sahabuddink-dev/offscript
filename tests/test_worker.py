"""Unit tests for the RQ durable background worker."""
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.workers.document_worker import (
    DEFAULT_JOB_TIMEOUT,
    DEFAULT_MAX_RETRIES,
    QUEUE_NAME,
    enqueue_processing,
    get_queue,
)


class TestWorkerQueue(unittest.TestCase):
    def test_enqueue_processing_creates_job_with_retries(self):
        doc_id = uuid.uuid4()
        owner_id = uuid.uuid4()

        mock_queue = MagicMock()
        mock_job = MagicMock()
        mock_job.id = "rq-job-12345"
        mock_queue.enqueue.return_value = mock_job

        with patch("app.workers.document_worker.get_queue", return_value=mock_queue):
            job = enqueue_processing(doc_id, owner_id=owner_id)

            self.assertEqual(job.id, "rq-job-12345")
            mock_queue.enqueue.assert_called_once()
            call_args, call_kwargs = mock_queue.enqueue.call_args

            # Check target function and arguments
            self.assertEqual(call_args[1], doc_id)
            self.assertIsNone(call_args[2])  # vector_index is None
            self.assertEqual(call_kwargs["owner_id"], owner_id)
            self.assertEqual(call_kwargs["job_timeout"], DEFAULT_JOB_TIMEOUT)
            self.assertIn("retry", call_kwargs)
            self.assertEqual(call_kwargs["retry"].max, DEFAULT_MAX_RETRIES)

    def test_get_queue_uses_custom_connection(self):
        mock_conn = MagicMock()
        q = get_queue(mock_conn)
        self.assertEqual(q.name, QUEUE_NAME)
        self.assertEqual(q.connection, mock_conn)


if __name__ == "__main__":
    unittest.main()
