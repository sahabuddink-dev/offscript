CREATE INDEX IF NOT EXISTS ix_document_chunks_text_fts
    ON document_chunks
    USING GIN (to_tsvector('english', text));
