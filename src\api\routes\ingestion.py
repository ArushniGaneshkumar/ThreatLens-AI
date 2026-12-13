"""CSV and JSON log ingestion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, UploadFile

from src.api.dependencies import (
    enforce_record_limit,
    get_analysis_service,
    get_settings,
    read_bounded_upload,
)
from src.api.schemas import IngestionResponse, JsonLogIngestionRequest
from src.core.config import AppSettings
from src.services import ThreatAnalysisService

router = APIRouter(prefix="/api/v1/logs/ingest", tags=["Ingestion"])

_CSV_EXTENSIONS: frozenset[str] = frozenset({".csv"})
_JSON_EXTENSIONS: frozenset[str] = frozenset({".json", ".jsonl", ".ndjson"})


@router.post("/csv", response_model=IngestionResponse)
async def ingest_csv_upload(
    file: UploadFile = File(...),
    strict: bool = Query(default=False),
    settings: AppSettings = Depends(get_settings),
    service: ThreatAnalysisService = Depends(get_analysis_service),
) -> IngestionResponse:
    """Upload, normalize, and validate a CSV security log file."""
    payload, _ = await read_bounded_upload(
        file,
        settings,
        allowed_extensions=_CSV_EXTENSIONS,
    )
    result = service.ingest_csv_bytes(payload, strict=strict)
    return IngestionResponse.from_ingestion_result(result)


@router.post("/json", response_model=IngestionResponse)
async def ingest_json_submission(
    request_body: JsonLogIngestionRequest,
    settings: AppSettings = Depends(get_settings),
    service: ThreatAnalysisService = Depends(get_analysis_service),
) -> IngestionResponse:
    """Normalize and validate submitted JSON security log records."""
    enforce_record_limit(len(request_body.records), settings)
    result = service.ingest_json_records(
        request_body.records,
        strict=request_body.strict,
    )
    return IngestionResponse.from_ingestion_result(result)


@router.post("/json-file", response_model=IngestionResponse)
async def ingest_json_upload(
    file: UploadFile = File(...),
    strict: bool = Query(default=False),
    settings: AppSettings = Depends(get_settings),
    service: ThreatAnalysisService = Depends(get_analysis_service),
) -> IngestionResponse:
    """Upload, normalize, and validate a JSON or NDJSON security log file."""
    payload, _ = await read_bounded_upload(
        file,
        settings,
        allowed_extensions=_JSON_EXTENSIONS,
    )
    result = service.ingest_json_bytes(payload, strict=strict)
    return IngestionResponse.from_ingestion_result(result)
