"""FastAPI dependency providers and bounded file-upload guards."""

from __future__ import annotations

from pathlib import Path

from fastapi import Depends, Request, UploadFile

from src.core.config import AppSettings
from src.ingestion import LogParseError, UnsupportedFormatError
from src.llm import GroqLLMClient
from src.services import ThreatAnalysisService

_UPLOAD_CHUNK_SIZE = 64 * 1024  # 64 KiB chunks


class UploadTooLargeError(Exception):
    """Raised when a multipart upload exceeds max_upload_size_bytes."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(
            f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes."
        )
        self.max_bytes = max_bytes


class PayloadLimitExceededError(Exception):
    """Raised when a JSON batch exceeds max_json_records."""

    def __init__(self, count: int, max_records: int) -> None:
        super().__init__(
            f"Submitted {count} records, exceeding maximum allowed {max_records} per request."
        )


def get_settings(request: Request) -> AppSettings:
    """Resolve AppSettings from FastAPI application state."""
    settings = getattr(request.app.state, "settings", None)
    if isinstance(settings, AppSettings):
        return settings
    return AppSettings()


def get_llm_client(
    settings: AppSettings = Depends(get_settings),
) -> GroqLLMClient | None:
    """Resolve a GroqLLMClient if valid credentials are configured, else None."""
    if not (settings.is_groq_configured and settings.is_groq_model_configured):
        return None
    return GroqLLMClient(settings.to_groq_config())


def get_analysis_service(
    settings: AppSettings = Depends(get_settings),
    llm_client: GroqLLMClient | None = Depends(get_llm_client),
) -> ThreatAnalysisService:
    """Provide a ThreatAnalysisService bound to the resolved settings and LLM client."""
    return ThreatAnalysisService(
        settings,
        llm_client_provider=lambda: llm_client,
    )


def enforce_record_limit(records_count: int, settings: AppSettings) -> None:
    """Validate that a JSON record batch does not exceed configured request limits."""
    if records_count > settings.max_json_records:
        raise PayloadLimitExceededError(records_count, settings.max_json_records)


async def read_bounded_upload(
    upload: UploadFile,
    settings: AppSettings,
    *,
    allowed_extensions: frozenset[str],
) -> tuple[bytes, str]:
    """Validate upload extension, enforce size limit incrementally, and return bytes + format."""
    filename = upload.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in allowed_extensions:
        allowed_str = ", ".join(sorted(allowed_extensions))
        raise UnsupportedFormatError(
            f"Unsupported uploaded file extension {suffix!r}; allowed: {allowed_str}."
        )

    chunks: list[bytes] = []
    total_size = 0
    max_bytes = settings.max_upload_size_bytes

    try:
        while True:
            chunk = await upload.read(_UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > max_bytes:
                raise UploadTooLargeError(max_bytes)
            chunks.append(chunk)
    finally:
        await upload.close()

    payload = b"".join(chunks)
    if not payload.strip():
        raise LogParseError("Uploaded log file is empty.")

    detected_format = "csv" if suffix == ".csv" else "json"
    return payload, detected_format
