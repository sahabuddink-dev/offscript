"""Alembic environment configuration for OffScript."""
from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import engine_from_config, pool

# Load .env file from root or backend directory if present
load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

# ---------------------------------------------------------------------------
# Import Base and all models so SQLAlchemy's MetaData knows every table.
# ---------------------------------------------------------------------------
from app.database.base import Base  # noqa: F401
from app.models import Chunk, Document, DocumentContent, DocumentProcessing  # noqa: F401
from app.models.chat import ChatMessage, ChatSession  # noqa: F401
from app.models.user import DocumentShare, User  # noqa: F401

# ---------------------------------------------------------------------------
# Alembic Config object (alembic.ini values)
# ---------------------------------------------------------------------------
config = context.config

# Override sqlalchemy.url from the environment so credentials never land in
# version control.
database_url = os.getenv("DATABASE_URL")
if not database_url:
    database_url = "postgresql+psycopg://offscript_user:change_this_password@localhost:5433/offscript_db"
elif database_url.startswith("postgresql://"):
    database_url = database_url.replace("postgresql://", "postgresql+psycopg://", 1)
config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (no live DB connection)."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (live DB connection)."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
