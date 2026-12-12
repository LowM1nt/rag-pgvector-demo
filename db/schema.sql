-- Versão "produção" do índice: PostgreSQL + pgvector.
-- A demo roda em memória (app/store.py); este schema é o mesmo desenho
-- gravado no banco, com embedding denso de um modelo de verdade.
--
-- Subir o banco:  docker compose up -d   (imagem pgvector/pgvector:pg16)

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    doc_id      TEXT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    position    INT  NOT NULL,
    text        TEXT NOT NULL,
    -- 384 = dimensão de modelos leves (ex.: all-MiniLM-L6-v2).
    -- Ajuste para a dimensão do modelo que você usar.
    embedding   vector(384) NOT NULL,
    UNIQUE (doc_id, position)
);

-- HNSW: busca aproximada rápida por cosseno, mesmo com milhões de linhas.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Busca: os 3 trechos mais parecidos com o vetor da pergunta.
-- :query_embedding é o vetor gerado pelo mesmo modelo dos documentos.
-- SELECT c.doc_id, d.title, c.text,
--        1 - (c.embedding <=> :query_embedding) AS score
-- FROM chunks c
-- JOIN documents d ON d.id = c.doc_id
-- ORDER BY c.embedding <=> :query_embedding
-- LIMIT 3;
