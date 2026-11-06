-- =============================================================================
-- ClauseGuard — Policy-wide analysis and finding traceability
-- Migration : 002_policy_analysis
-- Run manually after 001_initial_schema.sql in the Supabase SQL editor or psql.
-- No existing documents, runs, findings, or evidence links are deleted.
-- =============================================================================

ALTER TYPE finding_severity ADD VALUE IF NOT EXISTS 'unassessed';

CREATE TABLE IF NOT EXISTS analysis_batches (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    policy_document_id  UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    status              TEXT NOT NULL DEFAULT 'running',
    error_message       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at        TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_analysis_batches_policy
    ON analysis_batches (policy_document_id);

ALTER TABLE analysis_runs
    ADD COLUMN IF NOT EXISTS batch_id UUID;

DO $$ BEGIN
    ALTER TABLE analysis_runs
        ADD CONSTRAINT fk_analysis_runs_batch
        FOREIGN KEY (batch_id) REFERENCES analysis_batches(id) ON DELETE CASCADE;
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

CREATE INDEX IF NOT EXISTS idx_analysis_runs_batch_id
    ON analysis_runs (batch_id);

ALTER TABLE policy_requirements
    ADD COLUMN IF NOT EXISTS source_chunk_id UUID;

DO $$ BEGIN
    ALTER TABLE policy_requirements
        ADD CONSTRAINT fk_policy_requirements_source_chunk
        FOREIGN KEY (source_chunk_id) REFERENCES policy_chunks(id) ON DELETE SET NULL;
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

ALTER TABLE findings
    ADD COLUMN IF NOT EXISTS requirement_text TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS compliance_status TEXT NOT NULL DEFAULT 'NEEDS_REVIEW',
    ADD COLUMN IF NOT EXISTS risk_category TEXT NOT NULL DEFAULT 'Other contractual obligation',
    ADD COLUMN IF NOT EXISTS risk_explanation TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS contract_commitment TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS matching_elements TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS gap_summary TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS recommended_action TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS evaluation_method TEXT NOT NULL DEFAULT 'legacy';

UPDATE findings
SET compliance_status = CASE
    WHEN summary LIKE 'COMPLIANT:%' THEN 'COMPLIANT'
    WHEN summary LIKE 'NON_COMPLIANT:%' THEN 'NON_COMPLIANT'
    ELSE 'NEEDS_REVIEW'
END
WHERE evaluation_method = 'legacy';

DO $$ BEGIN
    ALTER TABLE findings
        ADD CONSTRAINT ck_findings_compliance_status CHECK (
            compliance_status IN ('COMPLIANT', 'PARTIAL', 'NEEDS_REVIEW', 'NON_COMPLIANT')
        );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

CREATE INDEX IF NOT EXISTS idx_findings_compliance_status
    ON findings (compliance_status);

CREATE INDEX IF NOT EXISTS idx_findings_risk_category
    ON findings (risk_category);

ALTER TABLE evidence_links
    ADD COLUMN IF NOT EXISTS chunk_id UUID;

DO $$ BEGIN
    ALTER TABLE evidence_links
        ADD CONSTRAINT fk_evidence_links_chunk
        FOREIGN KEY (chunk_id) REFERENCES policy_chunks(id) ON DELETE SET NULL;
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

CREATE INDEX IF NOT EXISTS idx_evidence_links_chunk_id
    ON evidence_links (chunk_id);

-- =============================================================================
-- End of migration 002_policy_analysis
-- =============================================================================