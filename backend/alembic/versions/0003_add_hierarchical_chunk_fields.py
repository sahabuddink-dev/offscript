"""Add hierarchical parent-child and quality fields to document_chunks.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-01
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "document_chunks",
        sa.Column(
            "parent_chunk_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("document_chunks.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column(
        "document_chunks",
        sa.Column("heading_level", sa.Integer(), nullable=True),
    )
    op.add_column(
        "document_chunks",
        sa.Column("token_count_real", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "document_chunks",
        sa.Column("has_noise_ratio", sa.Float(), nullable=False, server_default="0.0"),
    )
    op.add_column(
        "document_chunks",
        sa.Column("is_parent", sa.Boolean(), nullable=False, server_default=sa.text("false")),
    )
    op.create_index(
        "ix_document_chunks_parent_chunk_id",
        "document_chunks",
        ["parent_chunk_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_document_chunks_parent_chunk_id", table_name="document_chunks")
    op.drop_column("document_chunks", "is_parent")
    op.drop_column("document_chunks", "has_noise_ratio")
    op.drop_column("document_chunks", "token_count_real")
    op.drop_column("document_chunks", "heading_level")
    op.drop_column("document_chunks", "parent_chunk_id")
