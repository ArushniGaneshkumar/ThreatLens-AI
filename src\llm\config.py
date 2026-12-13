"""Configuration management for the Groq LLM client and explanation pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.llm.exceptions import LLMConfigurationError

_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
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


def _validate_non_placeholder(value: str | None, field_name: str) -> str:
    """Ensure a configuration string is present and not an unedited template placeholder."""
    if not isinstance(value, str):
        raise LLMConfigurationError(f"{field_name} must be provided as a non-empty string.")
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in _PLACEHOLDER_VALUES:
        raise LLMConfigurationError(
            f"{field_name} is missing or still set to a placeholder value."
        )
    return cleaned


@dataclass(frozen=True)
class GroqConfig:
    """Validated runtime configuration for Groq LLM threat explanations."""

    api_key: str
    model: str
    temperature: float = 0.2
    max_tokens: int = 700
    timeout_seconds: float = 30.0
    max_retries: int = 2
    max_events_per_batch: int = 20

    def __post_init__(self) -> None:
        cleaned_key = _validate_non_placeholder(self.api_key, "GROQ_API_KEY")
        cleaned_model = _validate_non_placeholder(self.model, "GROQ_MODEL")
        object.__setattr__(self, "api_key", cleaned_key)
        object.__setattr__(self, "model", cleaned_model)

        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not (0.0 <= float(self.temperature) <= 2.0)
        ):
            raise LLMConfigurationError(
                f"temperature must be in [0.0, 2.0], got {self.temperature!r}."
            )

        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int):
            raise LLMConfigurationError("max_tokens must be an integer.")
        if self.max_tokens < 64:
            raise LLMConfigurationError(
                f"max_tokens must be >= 64, got {self.max_tokens}."
            )

        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or float(self.timeout_seconds) <= 0.0
        ):
            raise LLMConfigurationError(
                f"timeout_seconds must be > 0, got {self.timeout_seconds!r}."
            )

        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int):
            raise LLMConfigurationError("max_retries must be an integer.")
        if self.max_retries < 0:
            raise LLMConfigurationError(
                f"max_retries must be >= 0, got {self.max_retries}."
            )

        if isinstance(self.max_events_per_batch, bool) or not isinstance(
            self.max_events_per_batch, int
        ):
            raise LLMConfigurationError("max_events_per_batch must be an integer.")
        if self.max_events_per_batch < 1:
            raise LLMConfigurationError(
                f"max_events_per_batch must be >= 1, got {self.max_events_per_batch}."
            )

    def __repr__(self) -> str:
        """Redact API credentials in string representations and debug logs."""
        return (
            "GroqConfig("
            "api_key='***REDACTED***', "
            f"model={self.model!r}, "
            f"temperature={self.temperature!r}, "
            f"max_tokens={self.max_tokens!r}, "
            f"timeout_seconds={self.timeout_seconds!r}, "
            f"max_retries={self.max_retries!r}, "
            f"max_events_per_batch={self.max_events_per_batch!r}"
            ")"
        )

    @classmethod
    def from_env(
        cls,
        env_file: str | Path | None = None,
        *,
        override: bool = False,
        **overrides: Any,
    ) -> "GroqConfig":
        """Load GroqConfig from environment variables (and optional .env file)."""
        if env_file is not None:
            load_dotenv(dotenv_path=Path(env_file), override=override)
        else:
            default_env = Path(".env")
            if default_env.exists():
                load_dotenv(dotenv_path=default_env, override=override)

        api_key = overrides.pop("api_key", os.environ.get("GROQ_API_KEY", ""))
        model = overrides.pop("model", os.environ.get("GROQ_MODEL", ""))
        return cls(api_key=api_key, model=model, **overrides)
