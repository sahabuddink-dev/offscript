"""RQ durable background worker for document processing.

Usage
-----
Start the worker from the backend directory::

    ../.venv/bin/python -m app.workers.run_worker

Or via the Docker Compose worker service defined in ``docker-compose.yml``.

The worker pulls jobs from the ``document_processing`` queue backed by Redis.
Processing is **idempotent**: ``process_document`` checks whether the job is
already in a terminal state before doing any work (unless ``force=True``).
"""
from __future__ import annotations

import logging
import os
import uuid

from redis import Redis
from rq import Queue
from rq.job import Job

logger = logging.getLogger(__name__)

REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME: str = "document_processing"
DEFAULT_JOB_TIMEOUT: int = 600  # seconds
DEFAULT_MAX_RETRIES: int = 3
DEFAULT_RETRY_INTERVALS: list[int] = [30, 60, 120]  # seconds between retries


def get_redis_connection() -> Redis:
    """Return a Redis connection from REDIS_URL."""
    return Redis.from_url(REDIS_URL)


def get_queue(connection: Redis | None = None) -> Queue:
    """Return the document-processing RQ queue."""
    conn = connection or get_redis_connection()
    return Queue(QUEUE_NAME, connection=conn)


def enqueue_processing(
    document_id: uuid.UUID,
    owner_id: uuid.UUID | None = None,
    *,
    connection: Redis | None = None,
    job_timeout: int = DEFAULT_JOB_TIMEOUT,
) -> Job:
    """Enqueue a document for durable background processing via RQ.

    Parameters
    ----------
    document_id:
        UUID of the document to process.
    owner_id:
        UUID of the document owner — passed into the pipeline so chunks
        are attributed correctly.
    connection:
        Optional pre-existing Redis connection (useful in tests).
    job_timeout:
        Maximum seconds the job is allowed to run before being killed.

    Returns
    -------
    rq.job.Job
        The enqueued RQ job.
    """
    from rq import Retry  # local import avoids hard dependency at module load

    from app.services.document_processing.pipeline import process_document

    q = get_queue(connection)
    job = q.enqueue(
        process_document,
        document_id,
        None,  # vector_index — resolved inside pipeline
        owner_id=owner_id,
        job_timeout=job_timeout,
        retry=Retry(max=DEFAULT_MAX_RETRIES, interval=DEFAULT_RETRY_INTERVALS),
    )
    logger.info(
        "Enqueued document processing job %s for document %s", job.id, document_id
    )
    return job


def recover_stale_jobs(
    timeout_seconds: int = 900,
    *,
    connection: Redis | None = None,
) -> int:
    """Recover jobs that were left in 'processing' state due to an unexpected worker crash.

    Scans the database for jobs with status='processing' whose started_at timestamp
    is older than `timeout_seconds`. Marks them as failed with an explanatory
    message so they can be retried idempotently.

    Returns
    -------
    int
        Count of recovered stale jobs.
    """
    from datetime import datetime, timezone, timedelta
    from sqlalchemy import select
    from app.database.connection import SessionLocal
    from app.models.processing import DocumentProcessing

    recovered = 0
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=timeout_seconds)

    try:
        with SessionLocal() as db:
            stale_jobs = db.scalars(
                select(DocumentProcessing).where(
                    DocumentProcessing.status == "processing",
                    DocumentProcessing.started_at < cutoff,
                )
            ).all()

            for job in stale_jobs:
                logger.warning(
                    "Recovering stale document processing job for document %s (started at %s)",
                    job.document_id,
                    job.started_at,
                )
                job.status = "failed"
                job.error_message = (
                    "Processing timed out or worker process terminated unexpectedly."
                )
                job.completed_at = datetime.now(timezone.utc)
                recovered += 1

            if recovered > 0:
                db.commit()
    except Exception as exc:
        logger.exception("Error while checking for stale processing jobs: %s", exc)

    return recovered
