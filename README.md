<div align="center">

# 🛡️ ClauseGuard

**Evidence-led policy and vendor contract compliance review**

[![Live Demo](https://img.shields.io/badge/Live_Demo-clause--guard--jet.vercel.app-102B25?style=for-the-badge&logo=vercel&logoColor=white)](https://clause-guard-jet.vercel.app/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791?style=for-the-badge&logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

ClauseGuard extracts assessable requirements from organizational policy PDFs, retrieves related passages from vendor contracts using hybrid search, and presents compliance findings linked to validated source citations.

> **Disclaimer:** ClauseGuard is a review aid—not legal advice or a replacement for human legal review.

</div>

---

## 🌐 Live Public Demo

👉 **[Open ClauseGuard Live Demo](https://clause-guard-jet.vercel.app/)**

The live deployment runs in **read-only public demo mode** (`PUBLIC_DEMO_READ_ONLY=true`) with preloaded sample documents and a completed compliance analysis so you can:
- Browse the sample organizational policy and vendor contract PDFs.
- Inspect requirement-level findings, risk severities, and gap explanations.
- Compare policy and contract evidence side by side in the interactive PDF viewer with validated word-level highlights.

*(Uploads, document processing, and new analysis runs are disabled in the public demo.)*

---

## ✨ Key Capabilities

- **Page-level PDF extraction** — Extracts selectable text, page geometry, and word bounding-box coordinates with PyMuPDF.
- **Structure-aware chunking** — Splits page text at structural, paragraph, and sentence boundaries using the `all-MiniLM-L6-v2` tokenizer (targeting at most 200 wordpieces including special tokens, without overlap) while preserving exact half-open source offsets.
- **Hybrid retrieval (Vector + FTS + RRF)** — Generates normalized 384-dimensional embeddings with Sentence Transformers and merges pgvector cosine similarity with PostgreSQL full-text search using Reciprocal Rank Fusion (`k=60`).
- **Source-grounded assessment** — Extracts policy requirements and evaluates contracts via deterministic numeric checks and LLM assessment (Gemini, Ollama, or OpenAI-compatible providers).
- **Validated evidence provenance** — Verifies citations against source chunks and page offsets before persistence. Only evidence with validated offsets and reliable word coordinates is highlighted in the PDF viewer; unmapped evidence remains text-only without fabricated highlights.

---

## 📊 Compliance Statuses

| Status | Meaning |
|---|---|
| **COMPLIANT** | Retrieved evidence supports every material part of the requirement. |
| **PARTIAL** | The contract addresses some parts of the requirement or differs on a material condition. |
| **NON_COMPLIANT** | The contract clearly contradicts or fails an explicit requirement. |
| **NEEDS_REVIEW** | Evidence is missing, ambiguous, unrelated, or insufficient to support another status. |

---

## 🏗️ Workflow & Architecture

1. **Upload** policy and vendor contract PDFs (`PyMuPDF` extracts page text, geometry, and word maps; original PDFs are stored under generated UUID keys).
2. **Prepare** each document into offset-anchored chunks and 384-dimensional embeddings stored in PostgreSQL + `pgvector`.
3. **Extract** assessable obligations from the prepared policy and validate source chunk references.
4. **Retrieve** relevant contract passages via `pgvector` + PostgreSQL full-text search merged with RRF.
5. **Assess** each requirement, validate evidence provenance, and persist findings.
6. **Review** findings and inspect policy vs. contract PDFs side by side in the comparison viewer.

```mermaid
flowchart LR
    UI[React + Vite + PDF.js] --> API[FastAPI]
    API --> PDF[PyMuPDF extraction]
    PDF --> P[(PostgreSQL + pgvector)]
    API --> S[(Original PDF storage)]
    P --> C[Page-local structure-aware chunking]
    C --> E[Sentence Transformers<br/>all-MiniLM-L6-v2 · 384 dims]
    E --> P
    P --> R[Vector + PostgreSQL FTS retrieval]
    R --> F[RRF]
    F --> A[Deterministic checks + LLM assessment]
    L[Gemini, Ollama, or OpenAI-compatible] <--> A
    L <--> X[Policy requirement extraction]
    X --> V[Source & evidence validation]
    A --> V --> P
    P --> UI
    UI -->|PDF endpoint| S
```

---

## 🧰 Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, Vite, React Router, Tailwind CSS, PDF.js (`pdfjs-dist`) |
| **Backend** | Python 3.11, FastAPI, Uvicorn, SQLAlchemy (async), `psycopg` 3 |
| **Database & Search** | PostgreSQL, `pgvector`, `pg_trgm`, PostgreSQL Full-Text Search, RRF |
| **PDF & NLP** | PyMuPDF (`pymupdf`), Sentence Transformers (`all-MiniLM-L6-v2`, 384-dim) |
| **LLM Providers** | Google Gemini (`google-genai`), Ollama, or any OpenAI-compatible API |

---

## 💻 Local Setup (Windows)

### Prerequisites
- PowerShell, Python 3.10+ (3.11.9 pinned for Render), Node.js `^20.19.0` or `>=22.12.0`
- PostgreSQL with `pgcrypto`, `vector` (`pgvector`), and `pg_trgm` extensions

### 1. Backend environment

```powershell
py -3.10 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
if (-not (Test-Path -LiteralPath backend\.env)) {
    Copy-Item backend\.env.example backend\.env
} else {
    Write-Host 'backend\.env already exists; leaving it unchanged.'
}
```

Cache the embedding model once while internet access is available (the backend loads it with `local_files_only=True`):

```powershell
backend\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

### 2. Database migrations

Edit `backend/.env` and set `DATABASE_URL` (for example `postgresql+psycopg://user:password@host:5432/dbname`; do not commit `.env`). Apply the SQL migrations manually, in exact order, to your target database:

1. `backend/migrations/001_initial_schema.sql`
2. `backend/migrations/002_policy_analysis.sql`
3. `backend/migrations/003_page_word_coordinates.sql`
4. `backend/migrations/004_chunk_source_offsets.sql`
5. `backend/migrations/005_evidence_source_provenance.sql`

> There is no automated migration runner. Review the target database before applying SQL.

### 3. Configure an LLM provider in `backend/.env`

- **Ollama (local):** `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:3b` (pull with `ollama pull qwen2.5:3b`)
- **Gemini:** `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...`, and optionally `GEMINI_MODEL`
- **OpenAI-compatible:** `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`

*(Note: Gemini and OpenAI-compatible providers send selected policy and contract text to their configured external service.)*

### 4. Run backend & frontend

Start the backend with the Windows Selector event-loop policy:

```powershell
Set-Location backend
$launcher = @'
import asyncio
asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import uvicorn
uvicorn.run("app.main:app", host="127.0.0.1", port=8002)
'@
$launcher | .\.venv\Scripts\python.exe -
```

Or use the tracked local Ollama launcher from the project root:

```powershell
powershell -ExecutionPolicy Bypass -File .\backend\start_test_backend_8002.ps1
```

Verify backend health:

```powershell
curl.exe http://127.0.0.1:8002/api/health
curl.exe http://127.0.0.1:8002/api/health/db
```

In a second terminal, start the frontend:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173` (Vite proxies `/api` to `http://127.0.0.1:8002`).

---

## ⚙️ Configuration Reference

| Setting | Default | Description |
|---|---:|---|
| `PUBLIC_DEMO_READ_ONLY` | `false` | Rejects API writes (`403`) and scopes reads to allowlists. |
| `PUBLIC_DEMO_PDF_DOCUMENT_IDS` | empty | Comma-separated UUIDs for approved public sample documents/PDFs. |
| `PUBLIC_DEMO_ANALYSIS_IDS` | empty | Comma-separated UUIDs for approved saved analyses in public mode. |
| `CORS_ALLOWED_ORIGINS` | `localhost:5173`, `127.0.0.1:5173` | Comma-separated exact frontend origins (wildcards rejected). |
| `MAX_UPLOAD_BYTES` | `20971520` | 20 MiB PDF upload limit. |
| `CHUNK_MAX_TOKENS` | `200` | Tokenizer-aware chunk target (`1`–`200`). |
| `DOCUMENT_STORAGE_DIR` | `backend/storage/pdfs` | Original PDF storage directory. |
| `LOCAL_PDF_DOWNLOAD_ENABLED` | `false` | Enables loopback-only original PDF retrieval in local mode. |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Per-attempt Gemini timeout. |
| `LLM_PROVIDER_STAGE_DEADLINE_SECONDS` | `120` | Shared provider-call budget per analysis (max `240`). |

---

## 🔌 API Endpoints

All API routes are currently unauthenticated. Interactive OpenAPI docs are available locally at `http://127.0.0.1:8002/api/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend liveness and `public_demo_read_only` flag |
| `GET` | `/api/health/db` | Read-only database connectivity check |
| `POST` | `/api/documents/policy` | Upload a policy PDF |
| `POST` | `/api/documents/contract` | Upload a vendor contract PDF |
| `GET` | `/api/documents` | List document metadata |
| `GET` | `/api/documents/{document_id}` | Read document metadata and extracted pages |
| `POST` | `/api/documents/{document_id}/process` | Chunk and embed a document |
| `GET` | `/api/documents/{document_id}/pdf` | Retrieve loopback local PDF or allowlisted public demo PDF |
| `POST` | `/api/retrieval/search` | Hybrid semantic + full-text evidence search |
| `POST` | `/api/analyses` | Assess a single manually supplied requirement |
| `POST` | `/api/policy-analyses/jobs` | Queue a policy-wide multi-contract analysis |
| `GET` | `/api/policy-analyses` | List saved policy analyses |
| `GET` | `/api/policy-analyses/{analysis_id}` | Read saved status, findings, and citations |

---

## 🚀 Public Demo & Hosting Notes

- **Backend (Render):** Uses `backend/.python-version` (`3.11.9`), `backend/run_server.py` (or `uvicorn app.main:app --host 0.0.0.0 --port $PORT`), and `backend/demo_storage/pdfs` with `PUBLIC_DEMO_READ_ONLY=true` and `PUBLIC_DEMO_*` allowlists. In read-only mode, `lifespan` skips preloading the Sentence Transformers model.
- **Frontend (Vercel):** Set `VITE_PUBLIC_DEMO_READ_ONLY=true` and `VITE_API_BASE_URL=https://<your-backend-origin>/api` at build time, and set `CORS_ALLOWED_ORIGINS` on the backend to the exact frontend origin.
- **Database isolation:** Use a dedicated database containing only approved sample materials; allowlists are not authentication or tenant isolation.

---

## 🧪 Tests

Run backend unit and route tests from the project root (excluding the live integration test targeting port `8001` and a disposable DB):

```powershell
backend\.venv\Scripts\python.exe -m pytest backend\tests -v --ignore=backend\tests\test_e2e_live.py
```

Run frontend checks from `frontend/`:

```powershell
npm test
npm run lint
npm run build
```

---

## ⚠️ Limitations & Safety

- **Authentication:** Authentication, authorization, and tenant isolation are not implemented. Keep writable local instances bound to `127.0.0.1` and never expose them to a LAN or the public internet.
- **PDF & OCR limits:** Scanned/image-only PDFs are rejected (OCR is not implemented). Complex tables or multi-column layouts may not extract cleanly.
- **Processing limits:** Default upload limit is 20 MiB (in-memory). Queued analyses run in FastAPI's in-process background task (not a durable queue) with a 240-second total timeout and a 120-second shared LLM provider stage budget; a 50-page synthetic pair timed out during policy analysis.
- **Reprocessing:** `POST /api/documents/{document_id}/process` replaces existing chunks; review saved evidence links before reprocessing documents that already have analyses.
- **Accuracy:** Automated findings can be incomplete or wrong—always inspect the original PDFs before relying on any assessment.

---

*No license file is currently included.*
