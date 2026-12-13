"""Isolation Forest anomaly detection endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import (
    enforce_record_limit,
    get_analysis_service,
    get_settings,
)
from src.api.schemas import DetectionRequest, DetectionResponse
from src.core.config import AppSettings
from src.services import ThreatAnalysisService

router = APIRouter(prefix="/api/v1/detection", tags=["Anomaly Detection"])


@router.post("/analyze", response_model=DetectionResponse)
async def analyze_anomalies(
    request_body: DetectionRequest,
    settings: AppSettings = Depends(get_settings),
    service: ThreatAnalysisService = Depends(get_analysis_service),
) -> DetectionResponse:
    """Ingest security logs and score them using Isolation Forest."""
    enforce_record_limit(len(request_body.records), settings)
    ingestion, detection = service.detect_anomalies(
        request_body.records,
        strict_ingestion=request_body.strict_ingestion,
        detector_config=request_body.options.to_domain(),
    )
    return DetectionResponse.from_results(
        ingestion,
        detection,
        include_normal_records=request_body.options.include_normal_records,
    )
