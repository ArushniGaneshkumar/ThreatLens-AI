"""Groq LLM threat explanation endpoint and shared failure mapper."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import (
    enforce_record_limit,
    get_analysis_service,
    get_settings,
)
from src.api.schemas import ExplainEventsRequest, ExplanationBatchResponse
from src.core.config import AppSettings
from src.llm import BatchExplanationResult, LLMClientError, LLMResponseParseError
from src.services import ThreatAnalysisService

router = APIRouter(prefix="/api/v1/explanations", tags=["Threat Explanations"])


def raise_if_all_explanations_failed(batch: BatchExplanationResult) -> None:
    """Translate total batch explanation failure into an explicit domain exception."""
    if batch.explained_count > 0 or batch.failed_count == 0 or not batch.errors:
        return

    first_err = batch.errors[0]
    if first_err.error_type == "validation_or_parse":
        raise LLMResponseParseError(first_err.reason)
    raise LLMClientError(
        first_err.reason,
        error_type=first_err.error_type,
        retryable=first_err.retryable,
    )


@router.post("/explain", response_model=ExplanationBatchResponse)
async def explain_events(
    request_body: ExplainEventsRequest,
    settings: AppSettings = Depends(get_settings),
    service: ThreatAnalysisService = Depends(get_analysis_service),
) -> ExplanationBatchResponse:
    """Generate Groq LLM (or explicit fallback) explanations for detected anomalies."""
    enforce_record_limit(len(request_body.events), settings)
    batch = service.explain_events(
        request_body.events,
        only_anomalies=request_body.options.only_anomalies,
        max_events=request_body.options.max_events,
        fallback_on_error=request_body.options.fallback_on_error,
    )
    raise_if_all_explanations_failed(batch)
    return ExplanationBatchResponse.from_batch_result(batch)
