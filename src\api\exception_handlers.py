"""Centralized FastAPI exception handlers mapping domain errors to HTTP codes."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.dependencies import PayloadLimitExceededError, UploadTooLargeError
from src.api.schemas import ErrorResponse
from src.core.config import AppSettings
from src.ingestion import (
    IngestionError,
    LogParseError,
    LogValidationError,
    UnsupportedFormatError,
)
from src.llm import (
    LLMClientError,
    LLMConfigurationError,
    LLMResponseParseError,
    ThreatExplanationError,
)
from src.ml import (
    AnomalyDetectionError,
    InvalidDetectionInputError,
    ModelConfigurationError,
    ModelNotFittedError,
)

logger = logging.getLogger("threatlens.api")


def _scrub_secret(message: str, request: Request) -> str:
    """Ensure configured secret values never appear in HTTP error responses."""
    settings = getattr(request.app.state, "settings", None)
    if isinstance(settings, AppSettings):
        secret = settings.get_groq_secret_value()
        if secret and secret in message:
            return message.replace(secret, "***REDACTED***")
    return message


def _error_response(
    status_code: int,
    error_code: str,
    message: str,
    request: Request,
    details: list[dict[str, object]] | None = None,
) -> JSONResponse:
    safe_message = _scrub_secret(message, request)
    body = ErrorResponse(
        error_code=error_code,
        message=safe_message,
        details=details,
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    """Register all domain and validation exception handlers on the FastAPI app."""

    @app.exception_handler(UploadTooLargeError)
    async def handle_upload_too_large(
        request: Request, exc: UploadTooLargeError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_413_CONTENT_TOO_LARGE,
            "upload_too_large",
            str(exc),
            request,
        )

    @app.exception_handler(PayloadLimitExceededError)
    async def handle_payload_limit(
        request: Request, exc: PayloadLimitExceededError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_413_CONTENT_TOO_LARGE,
            "payload_too_large",
            str(exc),
            request,
        )

    @app.exception_handler(UnsupportedFormatError)
    async def handle_unsupported_format(
        request: Request, exc: UnsupportedFormatError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            str(exc),
            request,
        )

    @app.exception_handler(LogParseError)
    async def handle_log_parse_error(
        request: Request, exc: LogParseError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_400_BAD_REQUEST,
            "log_parse_error",
            str(exc),
            request,
        )

    @app.exception_handler(LogValidationError)
    async def handle_log_validation_error(
        request: Request, exc: LogValidationError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "log_validation_error",
            str(exc),
            request,
        )

    @app.exception_handler(IngestionError)
    async def handle_ingestion_error(
        request: Request, exc: IngestionError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_400_BAD_REQUEST,
            "ingestion_error",
            str(exc),
            request,
        )

    @app.exception_handler(ModelConfigurationError)
    async def handle_model_config_error(
        request: Request, exc: ModelConfigurationError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "model_configuration_error",
            str(exc),
            request,
        )

    @app.exception_handler(InvalidDetectionInputError)
    async def handle_invalid_detection_input(
        request: Request, exc: InvalidDetectionInputError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_400_BAD_REQUEST,
            "invalid_detection_input",
            str(exc),
            request,
        )

    @app.exception_handler(ModelNotFittedError)
    async def handle_model_not_fitted(
        request: Request, exc: ModelNotFittedError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "model_not_fitted",
            str(exc),
            request,
        )

    @app.exception_handler(AnomalyDetectionError)
    async def handle_anomaly_detection_error(
        request: Request, exc: AnomalyDetectionError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_400_BAD_REQUEST,
            "anomaly_detection_error",
            str(exc),
            request,
        )

    @app.exception_handler(LLMConfigurationError)
    async def handle_llm_config_error(
        request: Request, exc: LLMConfigurationError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "llm_not_configured",
            str(exc),
            request,
        )

    @app.exception_handler(LLMClientError)
    async def handle_llm_client_error(
        request: Request, exc: LLMClientError
    ) -> JSONResponse:
        if exc.error_type == "timeout":
            http_status = status.HTTP_504_GATEWAY_TIMEOUT
        elif exc.error_type in {"authentication", "permission_denied", "rate_limit", "connection"}:
            http_status = status.HTTP_503_SERVICE_UNAVAILABLE
        else:
            http_status = status.HTTP_502_BAD_GATEWAY

        return _error_response(
            http_status,
            f"llm_{exc.error_type}",
            str(exc),
            request,
        )

    @app.exception_handler(LLMResponseParseError)
    async def handle_llm_parse_error(
        request: Request, exc: LLMResponseParseError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_502_BAD_GATEWAY,
            "llm_response_parse_error",
            str(exc),
            request,
        )

    @app.exception_handler(ThreatExplanationError)
    async def handle_threat_explanation_error(
        request: Request, exc: ThreatExplanationError
    ) -> JSONResponse:
        return _error_response(
            status.HTTP_400_BAD_REQUEST,
            "threat_explanation_error",
            str(exc),
            request,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_details = [
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg", "Validation error"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "request_validation_error",
            "Request validation failed.",
            request,
            details=safe_details,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled error while processing %s %s", request.method, request.url.path)
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "internal_server_error",
            "An internal server error occurred.",
            request,
        )
