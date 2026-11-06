"""
Application configuration loaded from environment variables.
Uses pydantic-settings so every value is typed and validated at startup.
Never hardcode secrets here — put them in backend/.env (gitignored).
"""
from pathlib import Path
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

    # -----------------------------------------------------------------
    # Uploads
    # -----------------------------------------------------------------
    # Maximum accepted PDF size in bytes (default 20 MB).
    max_upload_bytes: int = 20 * 1024 * 1024

    # -----------------------------------------------------------------
    # Chunking
    # -----------------------------------------------------------------
    # Maximum characters per chunk.  all-MiniLM-L6-v2 handles ~256 word-pieces;
    # 500 chars is well within that window for typical contract language.
    chunk_size: int = 500
    # Characters of overlap between consecutive chunks.
    chunk_overlap: int = 50

    # -----------------------------------------------------------------
    # LLM (compliance evaluation)
    # -----------------------------------------------------------------
    # Provider type: "ollama" for local Ollama, "openai_compatible" for any
    # OpenAI-compatible cloud or proxy endpoint.
    llm_provider_type: str = "openai_compatible"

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

    model_config = SettingsConfigDict(
    env_file=Path(__file__).resolve().parents[2] / ".env",
    env_file_encoding="utf-8",
    extra="ignore",
)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
