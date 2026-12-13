"""Groq SDK client wrapper with secret redaction and typed error handling."""

from __future__ import annotations

from typing import Any

import groq

from src.llm.config import GroqConfig
from src.llm.exceptions import LLMClientError, LLMResponseParseError


def _redact_secret(text: str, secret: str) -> str:
    """Scrub API credentials if an underlying library message echoes them."""
    if secret and secret in text:
        return text.replace(secret, "***REDACTED***")
    return text


class GroqLLMClient:
    """Thin, testable wrapper over groq.Groq chat completions."""

    def __init__(
        self,
        config: GroqConfig,
        *,
        sdk_client: Any | None = None,
    ) -> None:
        self.config = config
        self._client = (
            sdk_client
            if sdk_client is not None
            else groq.Groq(
                api_key=config.api_key,
                timeout=config.timeout_seconds,
                max_retries=config.max_retries,
            )
        )

    def complete_json(self, *, system_prompt: str, user_prompt: str) -> str:
        """Request a JSON chat completion from Groq and return raw response text."""
        try:
            response = self._client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object"},
            )
        except groq.AuthenticationError as exc:
            raise LLMClientError(
                "Groq API authentication failed. Verify GROQ_API_KEY configuration.",
                error_type="authentication",
                status_code=getattr(exc, "status_code", 401),
                retryable=False,
            ) from exc
        except groq.PermissionDeniedError as exc:
            raise LLMClientError(
                "Groq API access denied for the configured credentials or model.",
                error_type="permission_denied",
                status_code=getattr(exc, "status_code", 403),
                retryable=False,
            ) from exc
        except groq.RateLimitError as exc:
            raise LLMClientError(
                "Groq API rate limit exceeded. Retry after backoff.",
                error_type="rate_limit",
                status_code=getattr(exc, "status_code", 429),
                retryable=True,
            ) from exc
        except groq.APITimeoutError as exc:
            raise LLMClientError(
                f"Groq API request timed out after {self.config.timeout_seconds}s.",
                error_type="timeout",
                retryable=True,
            ) from exc
        except groq.APIConnectionError as exc:
            raise LLMClientError(
                "Failed to connect to the Groq API endpoint.",
                error_type="connection",
                retryable=True,
            ) from exc
        except groq.APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            safe_msg = _redact_secret(str(exc), self.config.api_key)
            raise LLMClientError(
                f"Groq API returned HTTP status {status_code}: {safe_msg}",
                error_type="api_status",
                status_code=status_code,
                retryable=status_code is not None and status_code >= 500,
            ) from exc
        except groq.GroqError as exc:
            safe_msg = _redact_secret(str(exc), self.config.api_key)
            raise LLMClientError(
                f"Groq SDK error: {safe_msg}",
                error_type="groq_error",
                retryable=False,
            ) from exc
        except Exception as exc:
            safe_msg = _redact_secret(str(exc), self.config.api_key)
            raise LLMClientError(
                f"Unexpected error during Groq request: {safe_msg}",
                error_type="unexpected",
                retryable=False,
            ) from exc

        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMResponseParseError("Groq response contained no completion choices.")

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseParseError("Groq response message content was empty.")

        return content.strip()
