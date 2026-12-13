-- ClauseGuard — exact source ranges and validation state for finding evidence
-- Run manually after migrations 001 through 004.

ALTER TABLE evidence_links
    ADD COLUMN IF NOT EXISTS start_offset INTEGER,
    ADD COLUMN IF NOT EXISTS end_offset INTEGER,
    ADD COLUMN IF NOT EXISTS mapping_status TEXT NOT NULL DEFAULT 'UNAVAILABLE';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_evidence_links_source_offsets'
          AND conrelid = 'evidence_links'::regclass
    ) THEN
        ALTER TABLE evidence_links
            ADD CONSTRAINT ck_evidence_links_source_offsets
            CHECK (
                (start_offset IS NULL AND end_offset IS NULL)
                OR (start_offset IS NOT NULL AND end_offset IS NOT NULL
                    AND start_offset >= 0 AND end_offset > start_offset)
            );
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_evidence_links_mapping_status'
          AND conrelid = 'evidence_links'::regclass
    ) THEN
        ALTER TABLE evidence_links
            ADD CONSTRAINT ck_evidence_links_mapping_status
            CHECK (mapping_status IN ('VALIDATED', 'UNAVAILABLE', 'INVALID'));
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_evidence_links_mapping_offsets'
          AND conrelid = 'evidence_links'::regclass
    ) THEN
        ALTER TABLE evidence_links
            ADD CONSTRAINT ck_evidence_links_mapping_offsets
            CHECK (
                (mapping_status = 'VALIDATED' AND start_offset IS NOT NULL AND end_offset IS NOT NULL)
                OR (mapping_status IN ('UNAVAILABLE', 'INVALID')
                    AND start_offset IS NULL AND end_offset IS NULL)
            );
    END IF;
END $$;
