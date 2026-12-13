"""Combined end-to-end Phase 2 -> Phase 3 -> Phase 4 analysis endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, UploadFile

from src.api.dependencies import (
    enforce_record_limit,
    get_analysis_service,
    get_settings,
    read_bounded_upload,
)
from src.api.routes.explanations import raise_if_all_explanations_failed
from src.api.schemas import (
    DetectedLogSchema,
    DetectionSummarySchema,
    EndToEndAnalysisRequest,
    EndToEndAnalysisResponse,
    ExplanationBatchResponse,
    IngestionRecordErrorSchema,
    IngestionSummarySchema,
)
from src.core.config import AppSettings
from src.ml import IsolationForestConfig
from src.services import EndToEndPipelineResult, ThreatAnalysisService

router = APIRouter(prefix="/api/v1/analysis", tags=["End-to-End Analysis"])

_SUPPORTED_UPLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {".csv", ".json", ".jsonl", ".ndjson"}
)


def _build_end_to_end_response(
    result: EndToEndPipelineResult,
    *,
    include_normal_records: bool = True,
) -> EndToEndAnalysisResponse:
    raise_if_all_explanations_failed(result.explanations)

    selected_detections = (
        result.detection.records
        if include_normal_records
        else [row for row in result.detection.records if bool(row.get("is_anomaly"))]
    )

    return EndToEndAnalysisResponse(
        ingestion_summary=IngestionSummarySchema(
            source_format=result.ingestion.summary.source_format,
            total_records=result.ingestion.summary.total_records,
            valid_records=result.ingestion.summary.valid_records,
            invalid_records=result.ingestion.summary.invalid_records,
            imputed_counts=dict(result.ingestion.summary.imputed_counts),
        ),
        ingestion_errors=[
            IngestionRecordErrorSchema(
                row_index=err.row_index,
                reason=err.reason,
                raw_record=err.raw_record,
            )
            for err in result.ingestion.errors
        ],
        detection_summary=DetectionSummarySchema(
            total_records=result.detection.summary.total_records,
            anomaly_count=result.detection.summary.anomaly_count,
            normal_count=result.detection.summary.normal_count,
            anomaly_rate=result.detection.summary.anomaly_rate,
            severity_counts=dict(result.detection.summary.severity_counts),
            min_anomaly_score=result.detection.summary.min_anomaly_score,
            max_anomaly_score=result.detection.summary.max_anomaly_score,
            mean_anomaly_score=result.detection.summary.mean_anomaly_score,
        ),
        detections=[
            DetectedLogSchema.model_validate(row) for row in selected_detections
        ],
        explanations=ExplanationBatchResponse.from_batch_result(result.explanations),
    )


@router.post("/run", response_model=EndToEndAnalysisResponse)
async def run_end_to_end_analysis(
    request_body: EndToEndAnalysisRequest,
    settings: AppSettings = Depends(get_settings),
    service: ThreatAnalysisService = Depends(get_analysis_service),
) -> EndToEndAnalysisResponse:
    """Execute ingestion, Isolation Forest detection, and threat explanation on JSON logs."""
    enforce_record_limit(len(request_body.records), settings)
    result = service.analyze_records_end_to_end(
        request_body.records,
        strict_ingestion=request_body.strict_ingestion,
        detector_config=request_body.detection_options.to_domain(),
        only_anomalies=request_body.explanation_options.only_anomalies,
        max_events=request_body.explanation_options.max_events,
        fallback_on_error=request_body.explanation_options.fallback_on_error,
    )
    return _build_end_to_end_response(
        result,
        include_normal_records=request_body.detection_options.include_normal_records,
    )


@router.post("/upload", response_model=EndToEndAnalysisResponse)
async def upload_and_analyze(
    file: UploadFile = File(...),
    strict_ingestion: bool = Query(default=False),
    contamination: float | None = Query(default=None, gt=0.0, le=0.5),
    n_estimators: int = Query(default=100, ge=1, le=1000),
    random_state: int | None = Query(default=42),
    include_normal_records: bool = Query(default=True),
    only_anomalies: bool = Query(default=True),
    max_events: int = Query(default=20, ge=1, le=50),
    fallback_on_error: bool = Query(default=False),
    settings: AppSettings = Depends(get_settings),
    service: ThreatAnalysisService = Depends(get_analysis_service),
) -> EndToEndAnalysisResponse:
    """Upload CSV or JSON logs and execute the full Phase 2 -> 3 -> 4 analysis pipeline."""
    payload, detected_format = await read_bounded_upload(
        file,
        settings,
        allowed_extensions=_SUPPORTED_UPLOAD_EXTENSIONS,
    )
    effective_contamination = (
        contamination
        if contamination is not None
        else settings.isolation_forest_contamination
    )
    detector_config = IsolationForestConfig(
        n_estimators=n_estimators,
        contamination=effective_contamination,
        random_state=random_state,
    )
    result = service.analyze_upload_end_to_end(
        payload,
        file_format=detected_format,
        strict_ingestion=strict_ingestion,
        detector_config=detector_config,
        only_anomalies=only_anomalies,
        max_events=max_events,
        fallback_on_error=fallback_on_error,
    )
    return _build_end_to_end_response(
        result,
        include_normal_records=include_normal_records,
    )
