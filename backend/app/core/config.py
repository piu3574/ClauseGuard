"""
Application configuration loaded from environment variables.
Uses pydantic-settings so every value is typed and validated at startup.
Never hardcode secrets here — put them in backend/.env (gitignored).
"""
from pathlib import Path
import os
from uuid import UUID
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    # -----------------------------------------------------------------
    # Database
    # -----------------------------------------------------------------
    # Full SQLAlchemy-compatible PostgreSQL URL, e.g.:
    #   postgresql+psycopg://user:password@host:5432/dbname
    database_url: str = ""

    # -----------------------------------------------------------------
    # Application
    # -----------------------------------------------------------------
    app_name: str = "ClauseGuard"
    app_version: str = "0.1.0"
    debug: bool = False
    # Public portfolio deployments can expose only preloaded, allowlisted data
    # and reject every API write method. Local development remains writable.
    public_demo_read_only: bool = False
    public_demo_pdf_document_ids: str = ""
    public_demo_analysis_ids: str = ""
    # Comma-separated exact origins. Local development origins are always added.
    cors_allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # -----------------------------------------------------------------
    # Uploads
    # -----------------------------------------------------------------
    # Maximum accepted PDF size in bytes (default 20 MB).
    max_upload_bytes: int = 20 * 1024 * 1024
    # Directory for original PDFs; database rows store only a generated key.
    document_storage_dir: Path = Path(__file__).resolve().parents[2] / "storage" / "pdfs"
    # Unauthenticated original-PDF retrieval is opt-in for loopback-only local use.
    local_pdf_download_enabled: bool = False

    # -----------------------------------------------------------------
    # Chunking
    # -----------------------------------------------------------------
    # Wordpiece limit for all-MiniLM-L6-v2 (model limit is 256 incl. specials).
    chunk_max_tokens: int = Field(default=200, ge=1, le=200)

    # -----------------------------------------------------------------
    # LLM (compliance evaluation)
    # -----------------------------------------------------------------
    # LLM_PROVIDER is the preferred name; LLM_PROVIDER_TYPE remains supported.
    llm_provider_type: str = Field(
        default="openai_compatible",
        validation_alias=AliasChoices("LLM_PROVIDER", "LLM_PROVIDER_TYPE"),
    )

    # --- Ollama (local) ---
    # Base URL for a locally running Ollama instance.
    ollama_base_url: str = "http://localhost:11434"
    # Ollama model name.  qwen2.5:3b is the default for local use.
    ollama_model: str = "qwen2.5:3b"
    # Request timeout in seconds for Ollama (local inference can be slow).
    ollama_timeout: float = 120.0

    # --- OpenAI-compatible (cloud / proxy) ---
    # Base URL for an OpenAI-compatible chat completions API.
    # Defaults to OpenAI's public endpoint.
    llm_base_url: str = "https://api.openai.com/v1"
    # API key — set in .env, never hardcode.
    llm_api_key: str = ""
    # Model identifier sent in every chat completion request.
    llm_model: str = "gpt-4o-mini"
    # Temperature for compliance evaluation (0 = deterministic).
    llm_temperature: float = 0.0
    # Maximum tokens in the LLM response.
    llm_max_tokens: int = 2048

    # --- Gemini Developer API (Google Gen AI SDK) ---
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_timeout_seconds: float = 60.0
    # Shared wall-clock budget for provider calls during one analysis. Individual
    # attempt timeouts remain configured per provider; retries/batches share this cap.
    llm_provider_stage_deadline_seconds: float = Field(
        default=120.0, ge=1.0, le=240.0
    )

    model_config = SettingsConfigDict(
    env_file=Path(__file__).resolve().parents[2] / ".env",
    env_file_encoding="utf-8",
    extra="ignore",
)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    # Treat either process-level variable as higher priority than dotenv values,
    # while allowing the new canonical name to take precedence if both are set.
    provider_from_environment = os.environ.get("LLM_PROVIDER")
    if provider_from_environment is None:
        provider_from_environment = os.environ.get("LLM_PROVIDER_TYPE")
    if provider_from_environment:
        settings.llm_provider_type = provider_from_environment
    return settings


LOCAL_FRONTEND_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def get_cors_allowed_origins(settings: Settings) -> list[str]:
    """Return exact configured origins plus local development origins."""
    configured = [
        origin.strip().rstrip("/")
        for origin in settings.cors_allowed_origins.split(",")
        if origin.strip()
    ]
    if "*" in configured:
        raise ValueError("CORS_ALLOWED_ORIGINS must contain exact origins; wildcard is not allowed.")
    if any(not origin.startswith(("http://", "https://")) for origin in configured):
        raise ValueError("CORS_ALLOWED_ORIGINS entries must be HTTP or HTTPS origins.")
    return list(dict.fromkeys([*configured, *LOCAL_FRONTEND_ORIGINS]))


def parse_uuid_allowlist(value: str, setting_name: str) -> frozenset[UUID]:
    """Parse a comma-separated UUID allowlist, failing closed on bad entries."""
    result: set[UUID] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            result.add(UUID(item))
        except (ValueError, AttributeError) as exc:
            raise ValueError(f"{setting_name} must contain only comma-separated UUIDs.") from exc
    return frozenset(result)
