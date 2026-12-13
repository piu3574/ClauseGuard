# ClauseGuard

**Evidence-led policy and vendor contract review**

ClauseGuard extracts requirements from organizational policy PDFs, retrieves related passages from vendor contracts, and presents compliance findings with source citations. It is a review aid, not legal advice or a replacement for human review.

## What it does

- Extracts selectable PDF text page by page with PyMuPDF.
- Prepares documents with page-local, structure-aware paragraph and sentence chunks. Chunks use the actual all-MiniLM-L6-v2 tokenizer, target at most 200 wordpieces including special tokens, and retain exact half-open source offsets. Chunks do not overlap.
- Generates normalized 384-dimensional embeddings with Sentence Transformers.
- Retrieves contract passages through PostgreSQL full-text search and pgvector semantic search, then combines the ranked results with Reciprocal Rank Fusion (RRF, k=60).
- Extracts policy requirements and assesses contracts using source-grounded LLM analysis, with deterministic checks for supported numeric requirements.
- Validates evidence references against source records before saving citations.
- Shows saved findings alongside the original policy and contract PDFs. Only evidence with validated source offsets and reliable word coordinates is highlighted; unavailable mappings remain text without a fabricated highlight.

## Workflow

1. Upload policy and contract PDFs. The backend extracts each page's text and stores the original PDF.
2. Prepare each document. Page text is divided at structural, paragraph, and sentence boundaries, then embedded and stored in PostgreSQL.
3. Extract assessable requirements from the prepared policy. Candidate sentence references are checked against their source chunks.
4. Search the selected contract for each requirement with pgvector and PostgreSQL full-text search. RRF merges the two rankings.
5. Assess retrieved evidence, validate citations, and save the analysis.
6. Review findings and compare policy and contract PDFs side by side.

## Compliance statuses

- **COMPLIANT** — the evidence supports every material part of the requirement.
- **PARTIAL** — the contract supports some parts, or differs on a material condition.
- **NON_COMPLIANT** — the contract clearly contradicts or fails an explicit requirement.
- **NEEDS_REVIEW** — evidence is missing, ambiguous, unrelated, or insufficient to support another status.

## Architecture

~~~mermaid
flowchart LR
    UI[React + Vite] --> API[FastAPI]
    API --> PDF[PyMuPDF extraction]
    PDF --> P[(PostgreSQL + pgvector)]
    API --> S[(Local original PDF storage)]
    P --> C[Page-local structure-aware chunking]
    C --> E[Sentence Transformers<br/>all-MiniLM-L6-v2<br/>384 dimensions]
    E --> P
    P --> R[Vector + PostgreSQL full-text retrieval]
    R --> F[RRF]
    F --> A[Deterministic checks + LLM assessment]
    L[Gemini, Ollama, or OpenAI-compatible provider] <--> A
    L <--> X[Policy requirement extraction]
    X --> V[Source and evidence validation]
    A --> V --> P
    P --> UI
    UI -->|loopback PDF endpoint| S
~~~

## Technology

| Area | Implementation |
|---|---|
| Backend | Python, FastAPI, Uvicorn, SQLAlchemy async |
| Frontend | React, Vite, React Router |
| Database and retrieval | PostgreSQL, pgvector, PostgreSQL full-text search, RRF |
| PDF handling | PyMuPDF extraction; PDF.js rendering in the comparison viewer |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2, 384 dimensions |
| LLM providers | Google Gemini via the Google Gen AI SDK, Ollama, or an OpenAI-compatible API |

## Local setup (Windows)

Prerequisites: PowerShell, Python 3.10, Node.js ^20.19.0 or >=22.12.0, and PostgreSQL with pgvector, pg_trgm, and pgcrypto. The all-MiniLM-L6-v2 model must be cached locally because the backend loads it in local-only mode.

From the project root:

~~~powershell
py -3.10 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
if (-not (Test-Path -LiteralPath backend\.env)) {
    Copy-Item backend\.env.example backend\.env
} else {
    Write-Host 'backend\.env already exists; leaving it unchanged.'
}
~~~

Cache the embedding model once while internet access is available, before starting the backend:

~~~powershell
backend\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
~~~

Edit backend\.env locally. Set DATABASE_URL to your PostgreSQL URI using the postgresql+psycopg:// scheme. Do not commit the file. Apply the SQL migrations manually, in order, to the intended database:

1. backend/migrations/001_initial_schema.sql
2. backend/migrations/002_policy_analysis.sql
3. backend/migrations/003_page_word_coordinates.sql
4. backend/migrations/004_chunk_source_offsets.sql
5. backend/migrations/005_evidence_source_provenance.sql

There is no automated migration runner. Review the target database before applying SQL.

Choose one LLM provider in backend\.env:

- Local Ollama: LLM_PROVIDER=ollama, OLLAMA_MODEL=qwen2.5:3b. Install Ollama and pull that model with ollama pull qwen2.5:3b.
- Gemini: LLM_PROVIDER=gemini, GEMINI_API_KEY=..., and optionally GEMINI_MODEL.
- OpenAI-compatible: LLM_PROVIDER=openai_compatible, with LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL.

Important settings (environment values override these defaults):

| Setting | Default | Notes |
|---|---:|---|
| PUBLIC_DEMO_READ_ONLY | false | Rejects API writes and scopes public document and saved-analysis reads to allowlists. |
| PUBLIC_DEMO_PDF_DOCUMENT_IDS | empty | Comma-separated UUIDs for approved public sample documents and PDFs. |
| PUBLIC_DEMO_ANALYSIS_IDS | empty | Comma-separated UUIDs for approved saved analyses shown in public mode. |
| CORS_ALLOWED_ORIGINS | localhost:5173, 127.0.0.1:5173 | Comma-separated exact frontend origins; localhost origins remain available. Wildcards are rejected. |
| MAX_UPLOAD_BYTES | 20971520 | 20 MiB upload limit |
| CHUNK_MAX_TOKENS | 200 | Tokenizer-aware chunk target; configurable from 1 to 200 |
| DOCUMENT_STORAGE_DIR | backend/storage/pdfs | Local original-PDF storage directory |
| LOCAL_PDF_DOWNLOAD_ENABLED | false | Enables loopback-only original PDF access in local mode |
| GEMINI_TIMEOUT_SECONDS | 60 | Per-attempt Gemini timeout |
| LLM_PROVIDER_STAGE_DEADLINE_SECONDS | 120 | Shared provider-call budget for one analysis; maximum 240 |

Gemini and OpenAI-compatible providers send selected policy and contract text to their configured external service. Review its data-handling terms before use. The tracked Windows launcher below deliberately selects Ollama. To run another provider on Windows, set its variables in backend\.env and start Uvicorn with the Windows Selector event-loop policy:

~~~powershell
Set-Location backend
$launcher = @'
import asyncio
asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import uvicorn
uvicorn.run("app.main:app", host="127.0.0.1", port=8002)
'@
$launcher | .\.venv\Scripts\python.exe -
~~~

For the local Ollama setup, from the project root run the tracked launcher:

~~~powershell
powershell -ExecutionPolicy Bypass -File .\backend\start_test_backend_8002.ps1
~~~

The launcher binds to 127.0.0.1:8002, refuses an occupied port, and selects Ollama. Check backend and database health:

~~~powershell
curl.exe http://127.0.0.1:8002/api/health
curl.exe http://127.0.0.1:8002/api/health/db
~~~

In a second PowerShell window:

~~~powershell
Set-Location frontend
npm ci
npm run dev
~~~

Open http://127.0.0.1:5173. Vite proxies /api to the backend at 127.0.0.1:8002.

## Use the application

1. Upload one policy and one or more vendor contracts in **Documents**.
2. Select **Prepare** for each document to create chunks and embeddings.
3. Start **New analysis**, select the policy and contracts, and submit.
4. Follow the saved job status in **Analysis history**.
5. Open the analysis comparison to review findings and navigate the source PDFs.

For a one-off assessment of a manually entered requirement, use **Single-requirement analysis**. This is separate from policy-wide requirement extraction and saved batch analysis.

The document-processing endpoint replaces chunks for the selected document when reprocessing. Review existing evidence links before reprocessing documents with saved analyses.

## API

All API routes are currently unauthenticated. Interactive documentation is available at http://127.0.0.1:8002/api/docs.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Backend health |
| GET | /api/health/db | Read-only database connectivity check |
| POST | /api/documents/policy | Upload a policy PDF |
| POST | /api/documents/contract | Upload a vendor contract PDF |
| GET | /api/documents | List document metadata |
| GET | /api/documents/{document_id} | Read document metadata and extracted pages |
| POST | /api/documents/{document_id}/process | Prepare or replace document chunks and embeddings |
| GET | /api/documents/{document_id}/pdf | Retrieve local loopback PDFs or explicitly allowlisted public demo PDFs |
| POST | /api/retrieval/search | Hybrid evidence search |
| POST | /api/analyses | Assess one manually supplied requirement |
| POST | /api/policy-analyses/jobs | Queue a policy-wide analysis |
| GET | /api/policy-analyses/{analysis_id} | Read saved status, findings, and citations |

The PDF retrieval endpoint is unauthenticated. In local mode it requires LOCAL_PDF_DOWNLOAD_ENABLED=true and a loopback caller. In public demo mode it serves only UUIDs in PUBLIC_DEMO_PDF_DOCUMENT_IDS. Public mode also scopes document pages and saved analyses to their configured allowlists. Use a separate database containing only approved sample materials; this is not authentication or tenant isolation.

For a Linux hosting service that supplies a PORT variable, start the API from backend with `uvicorn app.main:app --host 0.0.0.0 --port $PORT`. Configure the frontend's VITE_API_BASE_URL at build time to the API origin ending in `/api`, and set CORS_ALLOWED_ORIGINS to the exact frontend origin.

## Tests

Run backend unit and route tests from the project root, excluding the live test that uses fixed IDs and port 8001:

~~~powershell
backend\.venv\Scripts\python.exe -m pytest backend\tests -v --ignore=backend\tests\test_e2e_live.py
~~~

Run frontend checks from frontend:

~~~powershell
npm test
npm run lint
npm run build
~~~

The live integration test can create database records when its target backend is available. Use it only with a reviewed disposable database.

## Limitations and safety

- The configured upload limit defaults to 20 MiB. Upload reads the PDF bytes into memory. A recent 50-page synthetic pair analysis timed out during policy analysis, so successful 50-page end-to-end support is not verified.
- Queued analysis runs in FastAPI's in-process background task and has a 240-second overall limit. It is not a durable job queue; a server restart can interrupt a job. Provider calls also have a shared 120-second stage budget by default.
- A long policy may require multiple LLM extraction batches. Truncated output can require splitting a batch, adding more provider calls.
- Scanned/image-only PDFs are rejected; OCR is not implemented. Extraction does not reliably interpret complex tables or all multi-column layouts.
- Evidence without a verified source mapping is shown as text and is not highlighted. Old pages or chunks may have no word map or offsets until reprocessed.
- Authentication, authorization, and tenant isolation are not implemented. Keep the unauthenticated API bound to 127.0.0.1; do not expose it to a LAN or the public internet.
- Results can be incomplete or wrong. Review the original documents before relying on a finding; ClauseGuard is not legal advice.

No license file is currently included.
