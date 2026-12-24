"""Entry point for the RQ worker process.

Run as::

    python -m app.workers.run_worker

The worker listens on the ``document_processing`` queue and processes one
document at a time (adjust ``num_workers`` or add more worker containers to
scale horizontally).
"""
from __future__ import annotations

import logging
import sys

from rq import SimpleWorker, Worker

from app.workers.document_worker import QUEUE_NAME, get_redis_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def main() -> None:
    conn = get_redis_connection()
    # Recover any stale jobs from previous crashes before starting work loop
    from app.workers.document_worker import recover_stale_jobs
    recovered_count = recover_stale_jobs(connection=conn)
    if recovered_count:
        logger.info("Recovered %d stale document processing jobs on startup", recovered_count)

    worker_cls = SimpleWorker if sys.platform == "darwin" else Worker
    worker = worker_cls(queues=[QUEUE_NAME], connection=conn)
    logger.info("OffScript RQ worker starting — queue: %s", QUEUE_NAME)
    worker.work(with_scheduler=True)


if __name__ == "__main__":
    main()
