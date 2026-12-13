-- ClauseGuard — exact word locations for canonical extracted page text
-- Migration : 003_page_word_coordinates
-- Run manually after 001_initial_schema.sql and 002_policy_analysis.sql.
-- Existing page text and records are preserved; new fields remain NULL until
-- pages are uploaded again or explicitly reprocessed by a future tool.

ALTER TABLE document_pages
    ADD COLUMN IF NOT EXISTS word_map JSONB,
    ADD COLUMN IF NOT EXISTS page_geometry JSONB;

COMMENT ON COLUMN document_pages.word_map IS
    'PyMuPDF word text, bbox, block/line/word indices, and exact raw_text offsets; null locations mean alignment was uncertain.';
COMMENT ON COLUMN document_pages.page_geometry IS
    'PDF displayed width/height, PyMuPDF rotation matrix, rotation, coordinate-space label, mediabox, and cropbox.';
