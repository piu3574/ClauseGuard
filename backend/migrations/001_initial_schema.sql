-- =============================================================================
-- ClauseGuard — Initial Schema Migration
-- Migration : 001_initial_schema
-- Run manually in the Supabase SQL editor or via psql.
-- Never run destructive migrations automatically.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- Extensions
-- ---------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS "pgcrypto";   -- gen_random_uuid()
CREATE EXTENSION IF NOT EXISTS "vector";     -- pgvector for 384-dim embeddings
CREATE EXTENSION IF NOT EXISTS "pg_trgm";    -- trigram index for full-text search

-- ---------------------------------------------------------------------------
-- ENUM types
-- ---------------------------------------------------------------------------
DO $$ BEGIN
    CREATE TYPE document_type AS ENUM ('vendor_contract', 'policy');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE analysis_status AS ENUM ('pending', 'running', 'completed', 'failed');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE finding_severity AS ENUM ('critical', 'high', 'medium', 'low', 'info');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE review_decision_type AS ENUM ('accept', 'reject', 'escalate', 'waive');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

-- ---------------------------------------------------------------------------
-- documents
-- Top-level record for every uploaded file (contract or policy).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            TEXT        NOT NULL,
    doc_type        document_type NOT NULL,
    storage_path    TEXT,                          -- future: object store key
    file_hash       TEXT,                          -- SHA-256 of original file
    page_count      INTEGER,
    uploaded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata        JSONB       NOT NULL DEFAULT '{}'::JSONB
);

-- ---------------------------------------------------------------------------
-- document_pages
-- One row per physical page; stores raw extracted text.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS document_pages (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number     INTEGER     NOT NULL,
    raw_text        TEXT        NOT NULL DEFAULT '',
    UNIQUE (document_id, page_number)
);

CREATE INDEX IF NOT EXISTS idx_document_pages_document_id
    ON document_pages (document_id);

-- ---------------------------------------------------------------------------
-- policy_requirements
-- High-level requirement headings extracted from a policy document.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS policy_requirements (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_ref     TEXT,                          -- e.g. "3.2.1"
    title           TEXT        NOT NULL,
    description     TEXT        NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_policy_requirements_document_id
    ON policy_requirements (document_id);

-- ---------------------------------------------------------------------------
-- policy_chunks
-- Overlapping text chunks from policy documents used for semantic search.
-- Stores both a vector embedding and a tsvector for hybrid retrieval.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS policy_chunks (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id         UUID        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    policy_requirement_id UUID      REFERENCES policy_requirements(id) ON DELETE SET NULL,
    page_number         INTEGER     NOT NULL,
    chunk_index         INTEGER     NOT NULL,       -- order within the page
    chunk_text          TEXT        NOT NULL,
    embedding           VECTOR(384),                -- sentence-transformers all-MiniLM-L6-v2
    fts_vector          TSVECTOR,                   -- populated by trigger below
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, page_number, chunk_index)
);

-- Vector similarity index (IVFFlat — switch to HNSW once pgvector ≥ 0.5)
CREATE INDEX IF NOT EXISTS idx_policy_chunks_embedding
    ON policy_chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- Full-text search index
CREATE INDEX IF NOT EXISTS idx_policy_chunks_fts
    ON policy_chunks USING GIN (fts_vector);

-- Trigram index for LIKE / ILIKE queries
CREATE INDEX IF NOT EXISTS idx_policy_chunks_trgm
    ON policy_chunks USING GIN (chunk_text gin_trgm_ops);

-- Trigger: keep fts_vector in sync with chunk_text
CREATE OR REPLACE FUNCTION policy_chunks_fts_update() RETURNS trigger AS $$
BEGIN
    NEW.fts_vector := to_tsvector('english', COALESCE(NEW.chunk_text, ''));
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_policy_chunks_fts ON policy_chunks;
CREATE TRIGGER trg_policy_chunks_fts
    BEFORE INSERT OR UPDATE OF chunk_text ON policy_chunks
    FOR EACH ROW EXECUTE FUNCTION policy_chunks_fts_update();

-- ---------------------------------------------------------------------------
-- contract_clauses
-- Individual clauses parsed from a vendor contract.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS contract_clauses (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number     INTEGER     NOT NULL,
    clause_index    INTEGER     NOT NULL,           -- order within the document
    clause_text     TEXT        NOT NULL,
    section_ref     TEXT,                           -- e.g. "Section 4(b)"
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, clause_index)
);

CREATE INDEX IF NOT EXISTS idx_contract_clauses_document_id
    ON contract_clauses (document_id);

-- ---------------------------------------------------------------------------
-- analysis_runs
-- One run = one contract evaluated against one policy document.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS analysis_runs (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    contract_document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    policy_document_id   UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    status              analysis_status NOT NULL DEFAULT 'pending',
    llm_model           TEXT,                       -- model identifier used
    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,
    error_message       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_analysis_runs_contract
    ON analysis_runs (contract_document_id);

CREATE INDEX IF NOT EXISTS idx_analysis_runs_policy
    ON analysis_runs (policy_document_id);

-- ---------------------------------------------------------------------------
-- findings
-- A single compliance gap identified during an analysis run.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS findings (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_run_id         UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    policy_requirement_id   UUID REFERENCES policy_requirements(id) ON DELETE SET NULL,
    contract_clause_id      UUID REFERENCES contract_clauses(id) ON DELETE SET NULL,
    severity                finding_severity NOT NULL DEFAULT 'medium',
    summary                 TEXT NOT NULL,          -- short human-readable headline
    explanation             TEXT NOT NULL DEFAULT '', -- LLM-generated rationale
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_findings_analysis_run_id
    ON findings (analysis_run_id);

CREATE INDEX IF NOT EXISTS idx_findings_severity
    ON findings (severity);

-- ---------------------------------------------------------------------------
-- evidence_links
-- Maps each finding to one or more source passages (policy or contract).
-- This is what enables "source-grounded findings with page-level evidence".
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS evidence_links (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    finding_id      UUID    NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
    document_id     UUID    NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number     INTEGER NOT NULL,
    passage_text    TEXT    NOT NULL,               -- verbatim excerpt shown in UI
    similarity_score FLOAT,                         -- cosine similarity (0–1) when from vector search
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_evidence_links_finding_id
    ON evidence_links (finding_id);

CREATE INDEX IF NOT EXISTS idx_evidence_links_document_page
    ON evidence_links (document_id, page_number);

-- ---------------------------------------------------------------------------
-- review_decisions
-- Human reviewer decisions on individual findings.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS review_decisions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    finding_id      UUID    NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
    decision        review_decision_type NOT NULL,
    notes           TEXT,
    decided_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (finding_id)   -- one active decision per finding
);

CREATE INDEX IF NOT EXISTS idx_review_decisions_finding_id
    ON review_decisions (finding_id);

-- =============================================================================
-- End of migration 001_initial_schema
-- =============================================================================
