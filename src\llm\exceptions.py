"""Custom exceptions for the ThreatLens AI Groq LLM explanation package."""

from __future__ import annotations


class ThreatExplanationError(Exception):
    """Base exception for errors in LLM-powered threat explanation."""


class LLMConfigurationError(ThreatExplanationError):
    """Raised when Groq configuration, API key, or model settings are invalid."""


class LLMClientError(ThreatExplanationError):
    """Raised when communication with the Groq API fails safely without exposing secrets."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "client_error",
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.status_code = status_code
        self.retryable = retryable


class LLMResponseParseError(ThreatExplanationError):
    """Raised when an LLM response is empty, non-JSON, or fails Pydantic validation."""
