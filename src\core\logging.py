"""Structured, secret-safe logging utilities for ThreatLens AI."""

from __future__ import annotations

import logging
import re
from typing import Iterable


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs configured secret strings from log records."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        message = record.getMessage()
        redacted = message
        for secret in self._secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "***REDACTED***")
        # Also scrub common bearer/api-key patterns defensively.
        redacted = re.sub(
            r"(?i)(groq_api_key|api_key|authorization)\s*[:=]\s*['\"]?[^\s,'\"]+",
            r"\1=***REDACTED***",
            redacted,
        )
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def configure_logging(
    level: str = "INFO",
    *,
    secrets: Iterable[str] = (),
) -> logging.Logger:
    """Configure application logger with secret redaction."""
    logger = logging.getLogger("threatlens")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    for handler in logger.handlers:
        handler.filters = [
            existing
            for existing in handler.filters
            if not isinstance(existing, SecretRedactingFilter)
        ]
        handler.addFilter(SecretRedactingFilter(secrets))

    logger.propagate = False
    return logger
