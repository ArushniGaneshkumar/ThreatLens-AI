"""Health and readiness check endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_llm_client, get_settings
from src.api.schemas import HealthResponse, ReadinessResponse
from src.core.config import AppSettings
from src.llm import GroqLLMClient

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    settings: AppSettings = Depends(get_settings),
) -> HealthResponse:
    """Basic liveness probe."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
    )


@router.get("/api/v1/health/ready", response_model=ReadinessResponse)
async def readiness_check(
    settings: AppSettings = Depends(get_settings),
    llm_client: GroqLLMClient | None = Depends(get_llm_client),
) -> ReadinessResponse:
    """Report component readiness without exposing secrets or making external API calls."""
    llm_ready = llm_client is not None
    return ReadinessResponse(
        status="ready" if llm_ready else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        groq_configured=settings.is_groq_configured or llm_ready,
        groq_model_configured=settings.is_groq_model_configured or llm_ready,
        components={
            "ingestion": "ready",
            "anomaly_detection": "ready",
            "llm_explainer": "configured" if llm_ready else "unconfigured",
        },
    )
