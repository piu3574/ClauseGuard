# ClauseGuard

### AI-powered policy and contract compliance review

**ClauseGuard** compares requirements extracted from an organization's policy PDFs with evidence retrieved from vendor contract PDFs, then saves findings with page- and chunk-linked citations.

ClauseGuard is built for evidence-led review: a model can help interpret a requirement, but the backend validates source references and derives citations from the original retrieved records.

## The problem

Organizations often review vendor agreements manually against internal security and privacy policies. That work is repetitive, difficult to scale, and easy to lose traceability for: a conclusion is useful only if a reviewer can find the exact policy and contract passages behind it.

ClauseGuard brings document preparation, evidence retrieval, assessment, and saved review history into one workflow. It is a review aid, not a legal opinion or a substitute for human approval.

## Features

- Upload policy and vendor contract PDFs and extract text page by page.
- Prepare documents into overlapping text chunks with normalized 384-dimensional embeddings.
- Retrieve evidence using PostgreSQL full-text search and pgvector cosine similarity, then combine rankings with Reciprocal Rank Fusion (RRF).
- Extract policy requirements with sentence-level source references that are checked against the supplied policy chunks.
- Assess multiple requirements for each selected contract, including deterministic checks for supported numeric notification periods and model-based assessments for other requirements.
- Validate assessment evidence against the excerpts allowed for that requirement; derive citation text, document IDs, chunk IDs, and page numbers from original source records.
- Fail closed to `NEEDS_REVIEW` when evidence is missing, malformed, or outside the requirement's allowed sources.
- Persist policy-wide analysis batches, vendor runs, findings, and evidence links in PostgreSQL.
- Review saved analyses, history, and side-by-side extracted-page evidence in the React interface.

## How ClauseGuard works

1. **Upload:** The user labels a PDF as a policy or vendor contract. FastAPI validates the upload and PyMuPDF extracts text with one-based page numbers. The database stores document metadata and extracted page text.
2. **Prepare:** The user prepares the uploaded document. ClauseGuard splits page text into character-based overlapping chunks, generates embeddings with `all-MiniLM-L6-v2`, and stores chunk text, page metadata, and vectors in `policy_chunks`.
3. **Extract policy requirements:** The analysis workflow loads the prepared policy chunks. The configured LLM returns candidate requirements with source sentence IDs. ClauseGuard checks IDs against the exact source chunk and retrieves the source sentence text itself.
4. **Retrieve contract evidence:** Each requirement is embedded and searched against the selected contract using semantic and full-text retrieval. The two ranked result sets are fused with RRF.
5. **Assess:** Supported numeric notification checks may be evaluated deterministically. Remaining requirements for a contract are sent in a structured batch to the configured LLM provider.
6. **Validate and cite:** The backend checks that every cited excerpt index is permitted for that requirement. It maps accepted references back to the original retrieved records and constructs citations from those records; model-generated source text is not trusted as a citation.
7. **Persist and review:** ClauseGuard saves the batch, vendor run, findings, and evidence links. The frontend displays status, findings, citations, and extracted source pages, and lets a reviewer reopen saved analyses from history.

## Architecture

```mermaid
flowchart TD
    User[Reviewer]
    UI[React + Vite web app]
    API[FastAPI API]
    PDF[PyMuPDF page extraction]
    Chunk[Page-aware overlapping chunking]
    Embed[Sentence Transformers<br/>all-MiniLM-L6-v2<br/>384 dimensions]
    DB[(PostgreSQL + pgvector)]
    Extract[Policy requirement extraction<br/>sentence IDs validated against source]
    Search[Hybrid retrieval<br/>vector + PostgreSQL full-text]
    RRF[RRF ranking]
    Assess[Deterministic checks +<br/>batched LLM assessment]
    Validate[Requirement-scoped evidence validation<br/>and citation construction]
    LLM[Ollama qwen2.5:3b<br/>or OpenAI-compatible provider]

    User --> UI
    UI -->|/api via Vite proxy| API
    API --> PDF --> DB
    DB --> Chunk --> Embed --> DB
    API --> Extract
    Extract <--> LLM
    Extract --> Search
    Search --> Embed
    Search --> DB
    Search --> RRF --> Assess
    Assess <--> LLM
    Assess --> Validate --> DB
    DB -->|history, findings, evidence| API --> UI
```

## Technology stack

| Area | Technology | Role |
|---|---|---|
| Backend API | Python, FastAPI, Uvicorn | HTTP endpoints, validation, and application lifecycle |
| Frontend | React, Vite, React Router | Document workspace, analysis setup, history, and evidence views |
| Database | PostgreSQL (Supabase-supported), pgvector, `pg_trgm` | Persistent documents, page text, chunks, embeddings, runs, findings, and evidence |
| Database access | SQLAlchemy async, psycopg 3 | Async engine, sessions, and persistence |
| PDF processing | PyMuPDF (`fitz`) | Page-by-page text extraction |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` | Local 384-dimensional normalized vectors |
| LLM providers | Ollama or OpenAI-compatible chat API | Structured policy extraction and contract assessment |
| Testing | pytest, pytest-asyncio, HTTPX, Node.js test runner | Backend and frontend tests |

## RAG, hybrid retrieval, and RRF

ClauseGuard stores each prepared text chunk with its document, page number, and embedding. At analysis time, each requirement is embedded with the same model and normalization used for stored chunks.

For each retrieval query, the backend runs two searches:

- **Semantic search:** pgvector cosine distance ranks chunks by vector similarity.
- **Full-text search:** PostgreSQL's English text-search vector ranks lexical matches.

The retrieval service fetches candidates from both paths and merges their ranks with Reciprocal Rank Fusion using `k = 60`. RRF combines rank positions without requiring the vector distance and text-search scores to share a scale. The requested `top_k` is applied after fusion; document type and document ID filters constrain the search when supplied.

The trigram extension/index is created by the initial migration, but the current hybrid retrieval path uses vector similarity and PostgreSQL full-text search.

## Evidence validation and citation traceability

- Policy extraction uses sentence IDs scoped to the exact chunk given to the model. Unknown or missing IDs and malformed results are rejected. The backend obtains the original sentence text from the chunk rather than accepting model-written evidence text.
- Contract assessment uses excerpt indices scoped to each individual requirement. An index from another requirement's allowed set is rejected.
- Accepted citations are constructed from original retrieval records and include document ID, chunk ID, page number, document type, and quoted source text.
- Missing or invalid evidence does not produce an unsupported compliance verdict; the finding fails closed to `NEEDS_REVIEW` where applicable.
- The comparison page displays extracted page text and citation metadata. The application does not currently serve the original PDF bytes in that view.

## Screenshots

No verified screenshots are currently included. Add real captures before release; do not use these labels as image assets.

- **Dashboard:** `[Screenshot placeholder — add a real dashboard capture]`
- **Document library:** `[Screenshot placeholder — add a real document-library capture]`
- **Saved analysis and evidence comparison:** `[Screenshot placeholder — add a real finding and citation capture]`

## Project structure

```text
ClauseGuard/
├── backend/
│   ├── app/
│   │   ├── api/routes/       # health, documents, embeddings, retrieval, analyses
│   │   ├── core/             # Pydantic settings
│   │   ├── db/               # SQLAlchemy models, async engine, session dependency
│   │   ├── schemas/          # API request and response models
│   │   └── services/         # PDF extraction, chunking, embeddings, retrieval, analysis
│   ├── migrations/           # Ordered SQL migrations (001, 002)
│   ├── tests/                # Unit and opt-in live integration tests
│   ├── test_artifacts/       # Test support files
│   ├── .env.example          # Safe configuration template
│   ├── requirements.txt
│   └── start_test_backend_8002.ps1  # Windows Selector-loop, Ollama test launcher
├── frontend/
│   ├── src/
│   │   ├── components/       # Shared layout, notices, citations, status UI
│   │   ├── pages/            # Dashboard, documents, analyses, history, comparison
│   │   └── services/         # API client and comparison/filter helpers
│   ├── .env.example
│   ├── package.json
│   ├── package-lock.json
│   ├── index.html
│   ├── eslint.config.js
│   ├── postcss.config.js
│   ├── tailwind.config.js
│   └── vite.config.js        # Development server and /api proxy to port 8002
├── diagnose_local_llm.ps1   # Local-provider diagnostic
├── e2e_test.ps1             # Legacy live runner; review before use
├── run_analysis.py          # Local analysis helper
├── .gitignore
└── README.md
```

Generated caches and local outputs (including `.venv`, `node_modules`, `dist`, Python caches, and root-level diagnostic output files) are omitted from the tree. Review local diagnostic artifacts before publishing a public repository.

## Prerequisites

- Windows 10/11 with PowerShell.
- Python 3.10 or later. The code uses Python 3.10 type syntax.
- Node.js compatible with Vite 7. The locked frontend dependency requires Node.js `^20.19.0` or `>=22.12.0`, and npm.
- A PostgreSQL database with permission to install/use `pgvector`, `pg_trgm`, and `pgcrypto` extensions. Supabase PostgreSQL is supported.
- Ollama with `qwen2.5:3b` pulled for the recommended local configuration, or an OpenAI-compatible endpoint and API key.
- The `all-MiniLM-L6-v2` model present in the local Hugging Face cache. ClauseGuard loads it with `local_files_only=True`; application startup does not download it.

CPU-only operation is supported. On an 8 GB CPU-only laptop, local LLM inference can take several minutes, especially for larger policies. Prefer small, text-based PDFs for an interactive demonstration.

## Windows installation and setup

Run these commands from the project root in PowerShell.

### 1. Create the backend environment and install dependencies

```powershell
py -3.10 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### 2. Configure the backend

```powershell
Copy-Item backend\.env.example backend\.env
```

Edit `backend\.env` locally. Do not commit it. Set `DATABASE_URL` to the Supabase/PostgreSQL URI using the SQLAlchemy psycopg scheme shown below. Set `LLM_PROVIDER_TYPE=ollama` for local inference.

```dotenv
DATABASE_URL=postgresql+psycopg://USER:URL_ENCODED_PASSWORD@HOST:PORT/DATABASE
DEBUG=false
MAX_UPLOAD_BYTES=20971520
CHUNK_SIZE=500
CHUNK_OVERLAP=50

LLM_PROVIDER_TYPE=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_TIMEOUT=120.0
```

The database URL is a placeholder; use the URI for your own database and URL-encode special characters in database usernames/passwords. Environment variables supplied to the process take precedence over values in `backend\.env`. The code default for `LLM_PROVIDER_TYPE` is `openai_compatible`, so set it explicitly when using Ollama. The example file and Windows test launcher select Ollama.

For an OpenAI-compatible provider instead, set `LLM_PROVIDER_TYPE=openai_compatible`, then configure these variables:

```dotenv
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=YOUR_API_KEY
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.0
LLM_MAX_TOKENS=2048
```

Keep API keys private and use only an endpoint approved for the documents being reviewed. Provider-specific analysis calls may use code-defined output limits.

`frontend\.env.example` contains `VITE_API_BASE_URL=/api`. This is the normal local setting; Vite proxies `/api` to the backend on port `8002`.

### 3. Set up PostgreSQL and pgvector

The repository uses ordered SQL scripts rather than Alembic. Apply these files to the intended database, in order, using the Supabase SQL Editor or a PostgreSQL client with the required extension permissions:

1. `backend/migrations/001_initial_schema.sql`
2. `backend/migrations/002_policy_analysis.sql`

The initial migration enables `pgcrypto`, `vector`, and `pg_trgm`, and creates the document, page, requirement, chunk, run, finding, evidence, and review-decision tables. The second migration adds policy-analysis batches, source-chunk links, and expanded finding fields. Review the SQL and confirm the target database before applying migrations, especially for any non-development environment.

The application expects an async SQLAlchemy URL with the `postgresql+psycopg://` scheme. Check `/api/health/db` after startup; it performs a read-only `SELECT 1`.

### 4. Install and prepare Ollama

Install Ollama for Windows, start the Ollama application (or run `ollama serve` if its local service is not already running), and pull the configured model:

```powershell
ollama pull qwen2.5:3b
ollama list
```

The backend launcher selects `LLM_PROVIDER_TYPE=ollama` and `OLLAMA_MODEL=qwen2.5:3b`. The Ollama base URL defaults to `http://localhost:11434`.

### 5. Cache the embedding model

The backend deliberately loads the embedding model in local-only mode. If the model is not already in the current Windows user's Hugging Face cache, populate that cache once while internet access is available:

```powershell
backend\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

This downloads only the embedding model into the standard Hugging Face cache. The application itself then loads the cached model offline and verifies that it produces 384-dimensional vectors.

### 6. Start the backend

In a dedicated PowerShell window, from the project root:

```powershell
powershell -ExecutionPolicy Bypass -File .\backend\start_test_backend_8002.ps1
```

This Windows launcher sets `WindowsSelectorEventLoopPolicy` before Uvicorn creates its event loop, sets the local Ollama provider/model, and binds the test backend to `127.0.0.1:8002`. It refuses to start if port `8002` is already occupied. The backend still loads database configuration from `backend\.env`.

Check service and database health in another terminal:

```powershell
curl.exe http://127.0.0.1:8002/api/health
curl.exe http://127.0.0.1:8002/api/health/db
```

Interactive API documentation is at `http://127.0.0.1:8002/api/docs`.

On non-Windows systems, after configuring the environment and database, the backend can be started from `backend` with:

```shell
uvicorn app.main:app --host 127.0.0.1 --port 8002
```

### 7. Start the frontend

In a second PowerShell window:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. The Vite config binds to `127.0.0.1:5173` and proxies API requests to `http://127.0.0.1:8002`.

## Using the application

1. Open **Documents** and upload one policy PDF and one or more vendor contract PDFs.
2. For each uploaded document, select **Prepare** to create searchable chunks and embeddings. Uploading extracts page text; preparation makes those pages available to retrieval.
3. Open **New analysis**, select the policy and contract documents, and choose the number of chunks to retrieve per requirement (`top_k`, 1–20).
4. Start the policy analysis. The UI uses the queued endpoint, receives a saved analysis ID, and polls the persisted batch status while work continues.
5. Open the completed entry in **Analysis history** to review findings by vendor. Use **Compare evidence** to see citation metadata and extracted page text.
6. Treat `NEEDS_REVIEW` as an explicit review state. Confirm material findings against the source documents before making legal, procurement, or security decisions.

The single-requirement workflow is available separately under **Single-requirement analysis**. It evaluates one supplied requirement and returns its result in the current browser flow; it is not part of the policy-wide analysis history listing.

## API reference

All routes are currently unauthenticated. Request/response schemas are also available at `/api/docs` and `/api/openapi.json`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Process liveness check |
| `GET` | `/api/health/db` | Database connectivity check (`SELECT 1`) |
| `POST` | `/api/documents/policy` | Upload a policy PDF as multipart form field `file` |
| `POST` | `/api/documents/contract` | Upload a vendor contract PDF as multipart form field `file` |
| `GET` | `/api/documents` | List document metadata |
| `GET` | `/api/documents/{document_id}` | Get document metadata and extracted page text |
| `POST` | `/api/documents/{document_id}/process` | Create or replace searchable chunks and embeddings for a document |
| `POST` | `/api/retrieval/search` | Hybrid search for a text query |
| `POST` | `/api/analyses` | Evaluate one manually supplied requirement against one policy and contract |
| `POST` | `/api/policy-analyses` | Run a policy-wide analysis synchronously; returns saved detail on success |
| `POST` | `/api/policy-analyses/jobs` | Create a persisted batch and run it in a FastAPI background task; returns HTTP `202` and an `analysis_id` |
| `GET` | `/api/policy-analyses` | List persisted policy-analysis summaries (`limit` 1–100, default 50) |
| `GET` | `/api/policy-analyses/{analysis_id}` | Retrieve batch status, vendor runs, findings, and citations |

### Request examples

Upload PDFs from the directory containing the files (the field name is `file`):

```powershell
curl.exe -F "file=@policy.pdf;type=application/pdf" http://127.0.0.1:8002/api/documents/policy
curl.exe -F "file=@vendor-contract.pdf;type=application/pdf" http://127.0.0.1:8002/api/documents/contract
```

Prepare each document using the `id` returned by upload:

```powershell
$documentId = "PASTE_DOCUMENT_ID_FROM_UPLOAD_RESPONSE"
curl.exe -X POST "http://127.0.0.1:8002/api/documents/$documentId/process"
```

Search retrieved evidence:

```json
{
  "query": "security incident notification within 48 hours",
  "top_k": 5,
  "doc_type": "vendor_contract"
}
```

Start a policy-wide job:

```json
{
  "policy_document_id": "<policy-uuid>",
  "contract_document_ids": ["<contract-uuid>"],
  "top_k": 5
}
```

The same request body is used by `POST /api/policy-analyses` and `POST /api/policy-analyses/jobs`. For a job, poll `GET /api/policy-analyses/{analysis_id}` until the status is `completed`, `partial`, or `failed`.

Single-requirement request:

```json
{
  "policy_document_id": "<policy-uuid>",
  "contract_document_id": "<contract-uuid>",
  "requirement_text": "Notify the organization of a covered breach within 48 hours.",
  "top_k": 5
}
```

## Testing

### Backend unit and route tests

Run from the project root. The normal safe command explicitly excludes the live E2E module:

```powershell
backend\.venv\Scripts\python.exe -m pytest backend\tests -v --ignore=backend\tests\test_e2e_live.py
```

### Frontend tests, lint, and production build

```powershell
Set-Location frontend
npm test
npm run lint
npm run build
```

### Live integration tests — review before running

`backend/tests/test_e2e_live.py` targets `127.0.0.1:8001` and uses fixed document IDs. It is skipped only when that backend is unreachable. When the backend is reachable, the module makes multiple policy-analysis POST requests and can create persistent database records; it may also take several minutes. Run it only against a disposable test database after reviewing the IDs and ensuring the selected service is the intended test backend.

The root-level `e2e_test.ps1` is a legacy runner that also targets port `8001` and writes `e2e_result.txt`. Do not include either live runner in a routine unit-test command or point it at production data.

## Security and privacy

- Authentication and authorization are not implemented. Do not expose this API to the public internet or an untrusted network.
- The API can return extracted page text and retrieved chunk text. Protect access to the backend and database accordingly.
- Keep `backend/.env` and provider keys out of source control. Use `backend/.env.example` only as a template.
- With Ollama, inference is sent to the configured local Ollama service. With an OpenAI-compatible provider, prompts and selected document excerpts are sent to that configured endpoint; confirm its privacy and retention terms before use.
- The default Windows launcher binds the backend to loopback. Do not change that binding for a shared or public deployment without adding authentication, authorization, transport security, and operational controls.

## Known limitations

- Scanned/image-only PDFs are rejected; OCR is not implemented.
- PDF ingestion extracts selectable text, not tables or layout semantics. Complex page layouts may need manual review.
- There is no authentication, authorization, tenant isolation, or user-level audit trail.
- The queued analysis endpoint uses FastAPI in-process background tasks, not a durable job queue. A backend shutdown during a job can interrupt work; job progress is limited to the persisted overall status.
- Local Ollama inference on CPU can be slow. Larger policies may require multiple sequential extraction calls; the queued endpoint avoids holding the browser's initial request open but does not make model inference faster.
- Citation traceability points to extracted text, chunk IDs, and page numbers; the comparison interface does not render or annotate the original PDF.
- The live E2E tests are coupled to fixed IDs and port `8001`; they are not suitable for a shared or production database.
- No license file is currently present.

## Future improvements

These are not implemented features:

- Add authentication, roles, tenant isolation, and access auditing before any multi-user deployment.
- Move long-running analyses to a durable worker queue with explicit progress, cancellation, idempotency, and restart recovery.
- Add OCR for scanned PDFs and improve extraction for tables and multi-column layouts.
- Replace fixed-ID live integration tests with isolated fixtures and disposable database setup/teardown.
- Add CI checks, structured operational dashboards, and release automation.
- Add a real screenshot set and select a project license.

## License

No `LICENSE` file was found in the project. Select and add a license before publishing a GitHub release. Until then, the repository does not state a license grant; do not assume permission to use, modify, or redistribute it.
