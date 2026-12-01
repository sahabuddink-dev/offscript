"""Unit tests for Observability, Request Correlation, and Metrics (Module 5)."""
import json
import logging
import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.core.logging import StructuredJsonFormatter, redact_sensitive_data
from app.core.metrics import MetricsCollector
from app.main import app


class TestObservability(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_request_id_in_response_headers(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertIn("x-request-id", res.headers)
        req_id = res.headers["x-request-id"]
        # Verify it is a valid UUID
        parsed_uuid = uuid.UUID(req_id)
        self.assertIsNotNone(parsed_uuid)

    def test_custom_request_id_propagated(self):
        custom_id = str(uuid.uuid4())
        res = self.client.get("/health", headers={"x-request-id": custom_id})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("x-request-id"), custom_id)
        self.assertIn("model_ready", res.json())

    def test_metrics_endpoint_snapshot(self):
        res = self.client.get("/api/metrics")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["service"], "offscript-api")
        self.assertIn("uptime_seconds", data)
        self.assertIn("requests", data)
        self.assertIn("latencies_ms", data)
        self.assertIn("token_usage_and_cost", data)
        self.assertIn("semantic_cache", data)
        self.assertGreater(data["requests"]["total"], 0)

    def test_sensitive_data_redaction(self):
        sensitive_payload = {
            "username": "alice",
            "password": "supersecretpassword123",
            "access_token": "jwt.header.payload.signature",
            "doc_text": "Classified confidential corporate strategy",
            "nested": {
                "api_key": "AIzaSySecretApiKey",
                "normal_field": "public_value",
            },
        }

        scrubbed = redact_sensitive_data(sensitive_payload)
        self.assertEqual(scrubbed["username"], "alice")
        self.assertEqual(scrubbed["password"], "[REDACTED]")
        self.assertEqual(scrubbed["access_token"], "[REDACTED]")
        self.assertEqual(scrubbed["doc_text"], "[REDACTED]")
        self.assertEqual(scrubbed["nested"]["api_key"], "[REDACTED]")
        self.assertEqual(scrubbed["nested"]["normal_field"], "public_value")

    def test_structured_json_formatter(self):
        formatter = StructuredJsonFormatter()
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="User %s logged in successfully",
            args=("admin",),
            exc_info=None,
        )
        formatted = formatter.format(record)
        log_obj = json.loads(formatted)
        self.assertEqual(log_obj["level"], "INFO")
        self.assertEqual(log_obj["logger"], "test_logger")
        self.assertEqual(log_obj["message"], "User admin logged in successfully")
        self.assertIn("timestamp", log_obj)


if __name__ == "__main__":
    unittest.main()
