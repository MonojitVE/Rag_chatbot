-- Run this once against your database (docker-compose up will give you a
-- fresh Postgres instance to run it against).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    doc_id       TEXT NOT NULL,
    content_type TEXT NOT NULL CHECK (content_type IN ('text', 'image')),
    text_content TEXT,
    image_path   TEXT,
    page_number  INT,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding    VECTOR(512) NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Approximate nearest-neighbour index for fast cosine similarity search.
-- (Needs pgvector >= 0.5.0; the ankane/pgvector docker image used in
-- docker-compose.yml ships a recent enough version.)
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Speeds up metadata filtering, e.g. tags @> '["finance"]' or source lookups.
CREATE INDEX IF NOT EXISTS chunks_metadata_idx
    ON chunks USING gin (metadata);

CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS chunks_content_type_idx ON chunks (content_type);
CREATE INDEX IF NOT EXISTS chunks_page_number_idx ON chunks (page_number);
