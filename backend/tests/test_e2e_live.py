"""
Live end-to-end integration test for ClauseGuard with Ollama.

Requires (all must already be running/configured before executing):
  - Backend:  uvicorn app.main:app --app-dir backend --port 8001 --host 127.0.0.1
  - Ollama:   ollama serve  (with qwen2.5:3b pulled)
  - Sample documents already uploaded and processed in the DB.

Run with:
  backend\\.venv\\Scripts\\pytest backend/tests/test_e2e_live.py -p no:warnings -v -s

These tests are SKIPPED automatically when the backend is unreachable so they
never break the normal offline test suite.
"""

from __future__ import annotations

import json
import urllib.request
import urllib.error

import pytest

BASE = "http://127.0.0.1:8001"
POLICY_ID   = "60408238-54c6-4117-b3c8-c4b2b062a8ee"
CONTRACT_ID = "653542f5-7e38-4fa7-919e-3cf07b4b7c83"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get(path: str, timeout: int = 12):
    req = urllib.request.Request(f"{BASE}{path}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def _post(path: str, body: dict, timeout: int = 30):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{BASE}{path}", data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def _backend_up() -> bool:
    try:
        _get("/api/health", timeout=5)
        return True
    except Exception:
        return False


# Skip every test if the backend isn't reachable (offline / CI).
pytestmark = pytest.mark.skipif(
    not _backend_up(),
    reason="Backend not running on port 8001 — skipping live tests.",
)


# ---------------------------------------------------------------------------
# Layer 1: Infrastructure
# ---------------------------------------------------------------------------

def test_backend_health():
    st, d = _get("/api/health")
    assert st == 200
    assert d["status"] == "ok"
    assert d["app"] == "ClauseGuard"


def test_database_connected():
    st, d = _get("/api/health/db", timeout=15)
    assert st == 200
    assert d["status"] == "ok", f"DB health failed: {d}"


def test_ollama_reachable():
    """Ollama /api/tags must list qwen2.5:3b."""
    req = urllib.request.Request("http://localhost:11434/api/tags")
    with urllib.request.urlopen(req, timeout=8) as r:
        data = json.loads(r.read())
    names = [m["name"] for m in data.get("models", [])]
    assert "qwen2.5:3b" in names, f"qwen2.5:3b not in Ollama models: {names}"


def test_provider_configured_as_ollama():
    """Config must select OllamaProvider, not OpenAICompatibleProvider."""
    from app.core.config import get_settings
    from app.services.llm_provider import OllamaProvider, get_llm_provider
    get_settings.cache_clear()
    get_llm_provider.cache_clear()
    s = get_settings()
    assert s.llm_provider_type.lower() == "ollama", (
        f"LLM_PROVIDER_TYPE is '{s.llm_provider_type}', expected 'ollama'"
    )
    provider = get_llm_provider()
    assert isinstance(provider, OllamaProvider), (
        f"get_llm_provider() returned {type(provider).__name__}, expected OllamaProvider"
    )


# ---------------------------------------------------------------------------
# Layer 2: Documents and chunking
# ---------------------------------------------------------------------------

def test_sample_documents_exist():
    st, docs = _get("/api/documents")
    assert st == 200
    ids = {d["id"] for d in docs}
    assert POLICY_ID in ids, f"Policy {POLICY_ID} not in documents"
    assert CONTRACT_ID in ids, f"Contract {CONTRACT_ID} not in documents"
    policy = next(d for d in docs if d["id"] == POLICY_ID)
    contract = next(d for d in docs if d["id"] == CONTRACT_ID)
    assert policy["doc_type"] == "policy"
    assert contract["doc_type"] == "vendor_contract"
    assert policy["page_count"] == 5
    assert contract["page_count"] == 5


def test_policy_document_has_pages():
    st, doc = _get(f"/api/documents/{POLICY_ID}")
    assert st == 200
    assert len(doc["pages"]) == 5
    # Page 4 must contain the 24-hour notification requirement
    page4 = next(p for p in doc["pages"] if p["page_number"] == 4)
    assert "twenty-four (24) hours" in page4["raw_text"], (
        "Policy page 4 must contain the 24-hour notification clause"
    )


def test_contract_document_has_pages():
    st, doc = _get(f"/api/documents/{CONTRACT_ID}")
    assert st == 200
    assert len(doc["pages"]) == 5
    # Page 2 must contain the 72-hour notification clause
    page2 = next(p for p in doc["pages"] if p["page_number"] == 2)
    assert "seventy-two (72) hours" in page2["raw_text"], (
        "Contract page 2 must contain the 72-hour notification clause"
    )


# ---------------------------------------------------------------------------
# Layer 3: Hybrid retrieval (Sentence Transformers + pgvector + RRF)
# ---------------------------------------------------------------------------

def test_policy_retrieval_returns_results():
    st, ret = _post("/api/retrieval/search", {
        "query": "security incident notification 24 hours vendor must notify",
        "top_k": 3, "doc_type": "policy",
    }, timeout=60)
    assert st == 200
    assert ret["total"] >= 1, "Policy retrieval returned 0 results"
    r0 = ret["results"][0]
    assert r0["document_id"] == POLICY_ID
    assert r0["semantic_rank"] is not None, "semantic_rank is None"
    assert r0["rrf_score"] > 0


def test_contract_retrieval_returns_results():
    st, ret = _post("/api/retrieval/search", {
        "query": "security incident notification 72 hours",
        "top_k": 3, "doc_type": "vendor_contract",
    }, timeout=60)
    assert st == 200
    assert ret["total"] >= 1, "Contract retrieval returned 0 results"
    r0 = ret["results"][0]
    assert r0["document_id"] == CONTRACT_ID


def test_rrf_scores_present_and_ranked():
    """RRF scores must be non-zero and in descending order."""
    st, ret = _post("/api/retrieval/search", {
        "query": "encryption data security TLS", "top_k": 5,
    }, timeout=60)
    assert st == 200
    assert ret["total"] >= 1
    scores = [r["rrf_score"] for r in ret["results"]]
    assert all(s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Layer 4: Full policy analysis (Ollama extraction + assessment)
# ---------------------------------------------------------------------------

def test_full_policy_analysis_succeeds():
    """
    This is the core end-to-end test. It calls Ollama twice per policy
    requirement (extraction + assessment) and may take 3-8 minutes total.
    """
    st, analysis = _post("/api/policy-analyses", {
        "policy_document_id": POLICY_ID,
        "contract_document_ids": [CONTRACT_ID],
        "top_k": 5,
    }, timeout=480)  # 8-minute ceiling

    assert st == 201, f"Expected HTTP 201, got {st}"
    assert analysis["status"] in ("completed", "partial"), (
        f"Analysis status={analysis['status']}, expected completed or partial"
    )
    assert analysis["vendor_count"] == 1
    assert analysis["finding_count"] >= 1, "Expected at least one finding"

    vendor = analysis["vendors"][0]
    assert vendor["contract_document_id"] == CONTRACT_ID
    assert vendor["status"] in ("completed", "partial", "failed")
    assert len(vendor["findings"]) >= 1

    return analysis  # used by downstream tests via the module cache


def test_findings_have_valid_compliance_statuses():
    st, analysis = _post("/api/policy-analyses", {
        "policy_document_id": POLICY_ID,
        "contract_document_ids": [CONTRACT_ID],
        "top_k": 5,
    }, timeout=480)
    valid = {"COMPLIANT", "PARTIAL", "NON_COMPLIANT", "NEEDS_REVIEW"}
    for v in analysis["vendors"]:
        for f in v["findings"]:
            assert f["compliance_status"] in valid, (
                f"Invalid compliance_status: {f['compliance_status']!r}"
            )


def test_citations_reference_correct_documents():
    st, analysis = _post("/api/policy-analyses", {
        "policy_document_id": POLICY_ID,
        "contract_document_ids": [CONTRACT_ID],
        "top_k": 5,
    }, timeout=480)
    for v in analysis["vendors"]:
        for f in v["findings"]:
            for c in f.get("policy_citations", []):
                assert c["document_id"] == POLICY_ID, (
                    f"Policy citation references wrong doc {c['document_id']}"
                )
                assert c["chunk_id"], "Policy citation missing chunk_id"
                assert c["page_number"] >= 1
                assert c["quoted_text"], "Policy citation has empty quoted_text"
            for c in f.get("contract_citations", []):
                assert c["document_id"] == CONTRACT_ID, (
                    f"Contract citation references wrong doc {c['document_id']}"
                )
                assert c["chunk_id"], "Contract citation missing chunk_id"
                assert c["page_number"] >= 1


def test_analysis_persisted_in_history():
    """After a successful analysis, GET /api/policy-analyses must return ≥1 record."""
    st, history = _get("/api/policy-analyses")
    assert st == 200
    assert len(history) >= 1, "History is empty — analysis was not persisted"
    latest = history[0]
    assert latest.get("analysis_id")
    assert latest.get("status") in ("completed", "partial", "failed")
