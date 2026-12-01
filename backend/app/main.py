
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.document import router as document_router
from app.api.metrics import router as metrics_router
from app.api.processing import router as processing_router
from app.api.retrieval import router as retrieval_router
from app.core.logging import setup_structured_logging
from app.core.middleware import ObservabilityMiddleware
from app.database.base import Base
from app.database.connection import engine
# Import all models so SQLAlchemy registers them before create_all
from app.models import Chunk, Document, DocumentContent, DocumentProcessing  # noqa: F401
from app.models.chat import ChatMessage, ChatSession  # noqa: F401
from app.models.user import DocumentShare, User  # noqa: F401


@asynccontextmanager
async def lifespan(app: FastAPI):
    # NOTE: Alembic manages schema migrations in production.
    # Base.metadata.create_all is kept here for development convenience
    # (e.g. sqlite-backed unit tests and first-run local dev without Alembic).
    Base.metadata.create_all(bind=engine)
    setup_structured_logging()

    app.state.model_ready = False
    if os.getenv("SKIP_MODEL_WARMUP", "").lower() not in ("1", "true", "yes"):
        try:
            from app.services.embeddings import BGEEmbedder
            from app.services.reranking import BGEReranker

            embedder = BGEEmbedder()
            embedder.embed_query("warmup")
            reranker = BGEReranker()
            reranker.rerank(
                "warmup",
                [{"chunk_id": "00000000-0000-0000-0000-000000000000", "text": "warmup", "doc_id": "00000000-0000-0000-0000-000000000000", "doc_version": 1, "content_type": "paragraph"}],
                top_n=1,
            )
            app.state.model_ready = True
        except Exception as exc:
            logging.getLogger(__name__).warning("Model warmup skipped/failed: %s", exc)

    yield

    # Application shutdown


app = FastAPI(
    title="OffScript API",
    description="Enterprise Document Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(ObservabilityMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router, prefix="/api/auth", tags=["auth"])
app.include_router(chat_router, prefix="/api/chat", tags=["chat"])
app.include_router(document_router, prefix="/api/documents", tags=["documents"])
app.include_router(metrics_router, prefix="/api/metrics", tags=["metrics"])
app.include_router(metrics_router, prefix="/metrics", tags=["metrics"])
app.include_router(
    processing_router,
    prefix="/api/documents",
    tags=["document-processing"],
)
app.include_router(retrieval_router, prefix="/api/retrieval", tags=["retrieval"])


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Welcome to OffScript API",
        "status": "running",
    }


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "healthy",
        "model_ready": bool(getattr(app.state, "model_ready", False)),
    }

