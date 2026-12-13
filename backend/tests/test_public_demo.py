from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

os.environ.pop("DATABASE_URL", None)

from app.core.config import (  # noqa: E402
    Settings,
    get_cors_allowed_origins,
    get_settings,
    parse_uuid_allowlist,
)
from app.db.session import get_session  # noqa: E402
from app.main import app, settings as app_settings  # noqa: E402


@pytest_asyncio.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as value:
        yield value


@pytest.fixture
def configure_demo(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(app_settings, "public_demo_read_only", True)
    monkeypatch.setattr(settings, "public_demo_read_only", True)
    monkeypatch.setattr(settings, "public_demo_pdf_document_ids", "")
    monkeypatch.setattr(settings, "public_demo_analysis_ids", "")
    monkeypatch.setattr(settings, "local_pdf_download_enabled", False)
    return settings


@pytest.mark.asyncio
async def test_public_demo_blocks_every_api_mutation_method(client, configure_demo):
    mutation_requests = [
        ("POST", "/api/documents/policy"),
        ("POST", "/api/documents/contract"),
        ("POST", f"/api/documents/{uuid.uuid4()}/process"),
        ("POST", "/api/analyses"),
        ("POST", "/api/policy-analyses"),
        ("POST", "/api/policy-analyses/jobs"),
        # Retrieval search is read-only but is not needed to browse saved reports.
        ("POST", "/api/retrieval/search"),
        ("PUT", "/api/documents/example"),
        ("PATCH", "/api/documents/example"),
        ("DELETE", "/api/documents/example"),
    ]
    for method, path in mutation_requests:
        response = await client.request(method, path)
        assert response.status_code == 403, (method, path, response.text)
        assert response.json()["detail"] == "This public ClauseGuard demo is read-only."


@pytest.mark.asyncio
async def test_health_get_remains_available_and_reports_demo_mode(client, configure_demo):
    response = await client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["public_demo_read_only"] is True


@pytest.mark.asyncio
async def test_read_only_document_list_is_scoped_to_allowlisted_ids(client, configure_demo):
    allowed_id = uuid.uuid4()
    private_id = uuid.uuid4()
    configure_demo.public_demo_pdf_document_ids = str(allowed_id)
    mock_session = AsyncMock()
    result = MagicMock()
    result.scalars.return_value.all.return_value = []
    mock_session.execute.return_value = result
    app.dependency_overrides[get_session] = lambda: mock_session
    try:
        response = await client.get("/api/documents")
    finally:
        app.dependency_overrides.pop(get_session, None)
    assert response.status_code == 200
    assert response.json() == []
    statement = mock_session.execute.await_args.args[0]
    compiled = str(statement.compile(compile_kwargs={"literal_binds": True}))
    assert allowed_id.hex in compiled or str(allowed_id) in compiled
    assert private_id.hex not in compiled and str(private_id) not in compiled


@pytest.mark.asyncio
async def test_read_only_document_detail_hides_non_allowlisted_documents(client, configure_demo):
    configure_demo.public_demo_pdf_document_ids = str(uuid.uuid4())
    mock_session = AsyncMock()
    app.dependency_overrides[get_session] = lambda: mock_session
    try:
        response = await client.get(f"/api/documents/{uuid.uuid4()}")
    finally:
        app.dependency_overrides.pop(get_session, None)
    assert response.status_code == 404
    mock_session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_public_pdf_allowlist_serves_only_approved_document_ids(client, configure_demo, tmp_path):
    approved_id = uuid.uuid4()
    configure_demo.public_demo_pdf_document_ids = str(approved_id)
    configure_demo.document_storage_dir = tmp_path
    pdf_key = f"{uuid.uuid4().hex}.pdf"
    (tmp_path / pdf_key).write_bytes(b"%PDF approved sample")
    document = MagicMock()
    document.storage_path = pdf_key
    document.name = "approved sample.pdf"
    mock_session = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = document
    mock_session.execute.return_value = result
    app.dependency_overrides[get_session] = lambda: mock_session
    try:
        allowed = await client.get(f"/api/documents/{approved_id}/pdf")
        rejected = await client.get(f"/api/documents/{uuid.uuid4()}/pdf")
    finally:
        app.dependency_overrides.pop(get_session, None)
    assert allowed.status_code == 200
    assert allowed.headers["content-type"] == "application/pdf"
    assert allowed.content == b"%PDF approved sample"
    assert rejected.status_code == 404
    assert mock_session.execute.await_count == 1


@pytest.mark.asyncio
async def test_local_pdf_mode_still_rejects_non_loopback_clients(configure_demo, tmp_path):
    configure_demo.public_demo_read_only = False
    configure_demo.local_pdf_download_enabled = True
    configure_demo.document_storage_dir = tmp_path
    mock_session = AsyncMock()
    app.dependency_overrides[get_session] = lambda: mock_session
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app, client=("203.0.113.10", 54321)),
            base_url="http://testserver",
        ) as remote_client:
            response = await remote_client.get(f"/api/documents/{uuid.uuid4()}/pdf")
    finally:
        app.dependency_overrides.pop(get_session, None)
    assert response.status_code == 404
    mock_session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_saved_analysis_list_is_scoped_to_allowlisted_analysis_and_policy(client, configure_demo):
    allowed_analysis = uuid.uuid4()
    private_analysis = uuid.uuid4()
    allowed_policy = uuid.uuid4()
    private_policy = uuid.uuid4()
    configure_demo.public_demo_analysis_ids = str(allowed_analysis)
    configure_demo.public_demo_pdf_document_ids = str(allowed_policy)
    items = [
        {
            "analysis_id": allowed_analysis,
            "policy_document_id": allowed_policy,
            "policy_name": "Approved sample policy",
            "created_at": datetime.now(timezone.utc),
            "status": "completed",
            "vendor_count": 1,
            "finding_count": 1,
            "counts": {},
        },
        {
            "analysis_id": private_analysis,
            "policy_document_id": private_policy,
            "policy_name": "Private policy",
            "created_at": datetime.now(timezone.utc),
            "status": "completed",
            "vendor_count": 1,
            "finding_count": 1,
            "counts": {},
        },
    ]
    with patch("app.api.routes.policy_analyses.list_policy_analyses", new=AsyncMock(return_value=items)):
        response = await client.get("/api/policy-analyses")
    assert response.status_code == 200
    assert [item["analysis_id"] for item in response.json()] == [str(allowed_analysis)]


@pytest.mark.asyncio
async def test_local_mode_keeps_write_routes_enabled_and_health_reports_false(client, monkeypatch):
    monkeypatch.setattr(app_settings, "public_demo_read_only", False)
    monkeypatch.setattr(get_settings(), "public_demo_read_only", False)
    response = await client.post("/api/documents/policy")
    assert response.status_code == 422  # normal FastAPI missing-file validation, not demo 403
    health = await client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["public_demo_read_only"] is False


def test_cors_configuration_keeps_local_origins_and_accepts_exact_deployment_origin():
    origins = get_cors_allowed_origins(Settings(cors_allowed_origins="https://demo.example.test/"))
    assert origins == [
        "https://demo.example.test",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


def test_cors_configuration_rejects_wildcard_origins():
    with pytest.raises(ValueError, match="exact origins"):
        get_cors_allowed_origins(Settings(cors_allowed_origins="*"))


def test_cors_middleware_does_not_enable_credentials():
    from fastapi.middleware.cors import CORSMiddleware

    cors = next(middleware for middleware in app.user_middleware if middleware.cls is CORSMiddleware)
    assert cors.kwargs["allow_credentials"] is False
    assert "*" not in cors.kwargs["allow_origins"]


def test_public_allowlists_parse_uuid_values_and_fail_closed_on_invalid_values():
    value = uuid.uuid4()
    assert parse_uuid_allowlist(f" {value},", "PUBLIC_DEMO_PDF_DOCUMENT_IDS") == frozenset({value})
    with pytest.raises(ValueError, match="comma-separated UUIDs"):
        parse_uuid_allowlist("not-a-uuid", "PUBLIC_DEMO_PDF_DOCUMENT_IDS")


def test_saved_analysis_sources_must_all_be_allowlisted():
    from app.api.routes.policy_analyses import _analysis_sources_are_public

    policy_id, contract_id, private_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    detail = {
        "policy_document_id": policy_id,
        "vendors": [{
            "contract_document_id": contract_id,
            "findings": [{
                "policy_citations": [{"document_id": policy_id}],
                "contract_citations": [{"document_id": contract_id}],
            }],
        }],
    }
    assert _analysis_sources_are_public(detail, frozenset({policy_id, contract_id}))
    detail["vendors"][0]["findings"][0]["contract_citations"][0]["document_id"] = private_id
    assert not _analysis_sources_are_public(detail, frozenset({policy_id, contract_id}))


@pytest.mark.asyncio
async def test_public_analysis_detail_requires_analysis_id_and_public_source_documents(
    client, configure_demo
):
    from app.schemas.compliance import PolicyAnalysisCounts

    analysis_id = uuid.uuid4()
    policy_id, contract_id, private_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    configure_demo.public_demo_analysis_ids = str(analysis_id)
    configure_demo.public_demo_pdf_document_ids = f"{policy_id},{contract_id}"
    detail = {
        "analysis_id": analysis_id,
        "policy_document_id": policy_id,
        "policy_name": "Approved policy",
        "created_at": datetime.now(timezone.utc),
        "status": "completed",
        "error_message": None,
        "vendor_count": 1,
        "finding_count": 0,
        "counts": PolicyAnalysisCounts(),
        "vendors": [{
            "analysis_run_id": uuid.uuid4(),
            "contract_document_id": contract_id,
            "contract_name": "Approved contract",
            "status": "completed",
            "error_message": None,
            "findings": [],
        }],
    }
    with patch("app.api.routes.policy_analyses.get_policy_analysis_detail", new=AsyncMock(return_value=detail)):
        allowed = await client.get(f"/api/policy-analyses/{analysis_id}")
        hidden = await client.get(f"/api/policy-analyses/{uuid.uuid4()}")
    assert allowed.status_code == 200
    assert hidden.status_code == 404

    detail["vendors"][0]["contract_document_id"] = private_id
    with patch("app.api.routes.policy_analyses.get_policy_analysis_detail", new=AsyncMock(return_value=detail)):
        private_source = await client.get(f"/api/policy-analyses/{analysis_id}")
    assert private_source.status_code == 404
