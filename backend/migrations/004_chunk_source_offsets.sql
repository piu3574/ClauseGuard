-- ClauseGuard — exact source offsets for page-local policy chunks
-- Migration : 004_chunk_source_offsets
-- Run manually after migrations 001, 002, and 003.
-- Existing chunks remain valid with NULL offsets until reprocessed.

ALTER TABLE policy_chunks
    ADD COLUMN IF NOT EXISTS start_offset INTEGER,
    ADD COLUMN IF NOT EXISTS end_offset INTEGER;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'ck_policy_chunks_source_offsets'
          AND conrelid = 'policy_chunks'::regclass
    ) THEN
        ALTER TABLE policy_chunks
            ADD CONSTRAINT ck_policy_chunks_source_offsets
            CHECK (
                (start_offset IS NULL AND end_offset IS NULL)
                OR (
                    start_offset IS NOT NULL AND end_offset IS NOT NULL
                    AND start_offset >= 0 AND end_offset > start_offset
                )
            );
    END IF;
END $$;
