"""Application configuration loaded from environment variables and .env files."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.llm.config import GroqConfig

_PLACEHOLDER_STRINGS: frozenset[str] = frozenset(
    {
        "",
        "your_groq_api_key_here",
        "your_groq_model_id_here",
        "changeme",
        "placeholder",
        "none",
        "null",
    }
)


def _is_configured_value(value: str | None) -> bool:
    if value is None:
        return False
    cleaned = value.strip()
    return bool(cleaned) and cleaned.lower() not in _PLACEHOLDER_STRINGS


class AppSettings(BaseSettings):
    """Validated runtime settings for ThreatLens AI backend services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "ThreatLens AI"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_base_url: str = "http://127.0.0.1:8000"

    database_path: str = "data/threatlens.db"

    groq_api_key: SecretStr | None = None
    groq_model: str | None = None
    groq_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    groq_max_tokens: int = Field(default=700, ge=64)
    groq_timeout_seconds: float = Field(default=30.0, gt=0.0)
    groq_max_retries: int = Field(default=2, ge=0)

    model_dir: str = "models"
    isolation_forest_contamination: float = Field(default=0.05, gt=0.0, le=0.5)
    random_state: int = 42

    log_dir: str = "logs"

    # API safety & resource bounds
    max_upload_size_bytes: int = Field(default=5 * 1024 * 1024, ge=1024)
    max_json_records: int = Field(default=5000, ge=1)
    max_explanation_batch_size: int = Field(default=20, ge=1, le=100)
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )

    @property
    def is_groq_configured(self) -> bool:
        """Return True if a non-placeholder Groq API key is configured."""
        if self.groq_api_key is None:
            return False
        return _is_configured_value(self.groq_api_key.get_secret_value())

    @property
    def is_groq_model_configured(self) -> bool:
        """Return True if a non-placeholder Groq model identifier is configured."""
        return _is_configured_value(self.groq_model)

    def get_groq_secret_value(self) -> str | None:
        """Return raw secret string for internal client construction only."""
        return self.groq_api_key.get_secret_value() if self.groq_api_key else None

    def to_groq_config(self) -> GroqConfig:
        """Construct a validated Phase 4 GroqConfig from application settings."""
        return GroqConfig(
            api_key=self.get_groq_secret_value() or "",
            model=self.groq_model or "",
            temperature=self.groq_temperature,
            max_tokens=self.groq_max_tokens,
            timeout_seconds=self.groq_timeout_seconds,
            max_retries=self.groq_max_retries,
            max_events_per_batch=self.max_explanation_batch_size,
        )
