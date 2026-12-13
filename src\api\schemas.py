"""Pydantic v2 request and response schemas for ThreatLens AI REST API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.ingestion import IngestionResult
from src.llm import (
    AnomalousEventContext,
    BatchExplanationResult,
    ExplanationErrorRecord,
    ThreatExplanation,
)
from src.ml import AnomalyDetectionResult, IsolationForestConfig, SeverityThresholds


def _clean_nullable_int(value: Any) -> Optional[int]:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _clean_nullable_str(value: Any) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


class ErrorResponse(BaseModel):
    """Standardized API error envelope."""

    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    details: Optional[list[dict[str, Any]]] = None


class HealthResponse(BaseModel):
    """Liveness check response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    app_name: str
    environment: str
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ReadinessResponse(BaseModel):
    """Readiness check response reporting component status without exposing secrets."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "degraded"]
    app_name: str
    environment: str
    groq_configured: bool
    groq_model_configured: bool
    components: dict[str, str]
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class JsonLogIngestionRequest(BaseModel):
    """Request payload for submitting JSON log records."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(..., min_length=1)
    strict: bool = False


class IngestionSummarySchema(BaseModel):
    """Summary counts from Phase 2 ingestion."""

    model_config = ConfigDict(extra="forbid")

    source_format: str
    total_records: int
    valid_records: int
    invalid_records: int
    imputed_counts: dict[str, int] = Field(default_factory=dict)


class IngestionRecordErrorSchema(BaseModel):
    """Details of a single record quarantined during ingestion."""

    model_config = ConfigDict(extra="forbid")

    row_index: int
    reason: str
    raw_record: dict[str, Any]


class NormalizedLogSchema(BaseModel):
    """Normalized canonical log record returned by the API."""

    model_config = ConfigDict(extra="ignore")

    event_id: str
    timestamp: datetime
    source_ip: str
    destination_ip: Optional[str] = None
    source_port: Optional[int] = None
    destination_port: Optional[int] = None
    protocol: str
    event_type: str
    action: str
    severity: str
    bytes_sent: int
    bytes_received: int
    duration_ms: float
    status_code: Optional[int] = None
    user: Optional[str] = None
    host: Optional[str] = None
    raw_message: Optional[str] = None

    @field_validator("source_port", "destination_port", "status_code", mode="before")
    @classmethod
    def coerce_nullable_ints(cls, value: Any) -> Optional[int]:
        return _clean_nullable_int(value)

    @field_validator("destination_ip", "user", "host", "raw_message", mode="before")
    @classmethod
    def coerce_nullable_strings(cls, value: Any) -> Optional[str]:
        return _clean_nullable_str(value)


class IngestionResponse(BaseModel):
    """Response for CSV and JSON log ingestion endpoints."""

    model_config = ConfigDict(extra="forbid")

    summary: IngestionSummarySchema
    records: list[NormalizedLogSchema]
    errors: list[IngestionRecordErrorSchema] = Field(default_factory=list)

    @classmethod
    def from_ingestion_result(cls, result: IngestionResult) -> "IngestionResponse":
        return cls(
            summary=IngestionSummarySchema(
                source_format=result.summary.source_format,
                total_records=result.summary.total_records,
                valid_records=result.summary.valid_records,
                invalid_records=result.summary.invalid_records,
                imputed_counts=dict(result.summary.imputed_counts),
            ),
            records=[
                NormalizedLogSchema.model_validate(rec.model_dump())
                for rec in result.records
            ],
            errors=[
                IngestionRecordErrorSchema(
                    row_index=err.row_index,
                    reason=err.reason,
                    raw_record=err.raw_record,
                )
                for err in result.errors
            ],
        )


class SeverityThresholdsSchema(BaseModel):
    """Configurable anomaly_score thresholds for severity classification."""

    model_config = ConfigDict(extra="forbid")

    medium: float = Field(default=0.55, ge=0.0, le=1.0)
    high: float = Field(default=0.62, ge=0.0, le=1.0)
    critical: float = Field(default=0.70, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_ordering(self) -> "SeverityThresholdsSchema":
        if not (self.medium < self.high < self.critical):
            raise ValueError("Severity thresholds must satisfy medium < high < critical.")
        return self

    def to_domain(self) -> SeverityThresholds:
        return SeverityThresholds(
            medium=self.medium,
            high=self.high,
            critical=self.critical,
        )


class DetectionOptionsSchema(BaseModel):
    """Configurable Isolation Forest hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    n_estimators: int = Field(default=100, ge=1, le=1000)
    contamination: float | Literal["auto"] = 0.05
    random_state: Optional[int] = 42
    severity_thresholds: SeverityThresholdsSchema = Field(
        default_factory=SeverityThresholdsSchema
    )
    include_normal_records: bool = True

    @field_validator("contamination")
    @classmethod
    def validate_contamination(
        cls, value: float | Literal["auto"]
    ) -> float | Literal["auto"]:
        if value != "auto" and not (0.0 < float(value) <= 0.5):
            raise ValueError("contamination must be 'auto' or in (0.0, 0.5].")
        return value

    def to_domain(self) -> IsolationForestConfig:
        return IsolationForestConfig(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            severity_thresholds=self.severity_thresholds.to_domain(),
        )


class DetectionRequest(BaseModel):
    """Request payload for running anomaly detection on submitted log records."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(..., min_length=1)
    strict_ingestion: bool = False
    options: DetectionOptionsSchema = Field(default_factory=DetectionOptionsSchema)


class DetectedLogSchema(NormalizedLogSchema):
    """Canonical log record enriched with Phase 3 Isolation Forest outputs."""

    anomaly_prediction: int
    is_anomaly: bool
    anomaly_score: float
    decision_score: float
    anomaly_severity: str


class DetectionSummarySchema(BaseModel):
    """Summary metrics from Phase 3 anomaly detection."""

    model_config = ConfigDict(extra="forbid")

    total_records: int
    anomaly_count: int
    normal_count: int
    anomaly_rate: float
    severity_counts: dict[str, int]
    min_anomaly_score: Optional[float] = None
    max_anomaly_score: Optional[float] = None
    mean_anomaly_score: Optional[float] = None


class DetectionResponse(BaseModel):
    """Response payload for anomaly detection endpoint."""

    model_config = ConfigDict(extra="forbid")

    ingestion_summary: IngestionSummarySchema
    ingestion_errors: list[IngestionRecordErrorSchema] = Field(default_factory=list)
    detection_summary: DetectionSummarySchema
    feature_names: list[str]
    records: list[DetectedLogSchema]

    @classmethod
    def from_results(
        cls,
        ingestion: IngestionResult,
        detection: AnomalyDetectionResult,
        *,
        include_normal_records: bool = True,
    ) -> "DetectionResponse":
        selected_records = (
            detection.records
            if include_normal_records
            else [row for row in detection.records if bool(row.get("is_anomaly"))]
        )
        return cls(
            ingestion_summary=IngestionSummarySchema(
                source_format=ingestion.summary.source_format,
                total_records=ingestion.summary.total_records,
                valid_records=ingestion.summary.valid_records,
                invalid_records=ingestion.summary.invalid_records,
                imputed_counts=dict(ingestion.summary.imputed_counts),
            ),
            ingestion_errors=[
                IngestionRecordErrorSchema(
                    row_index=err.row_index,
                    reason=err.reason,
                    raw_record=err.raw_record,
                )
                for err in ingestion.errors
            ],
            detection_summary=DetectionSummarySchema(
                total_records=detection.summary.total_records,
                anomaly_count=detection.summary.anomaly_count,
                normal_count=detection.summary.normal_count,
                anomaly_rate=detection.summary.anomaly_rate,
                severity_counts=dict(detection.summary.severity_counts),
                min_anomaly_score=detection.summary.min_anomaly_score,
                max_anomaly_score=detection.summary.max_anomaly_score,
                mean_anomaly_score=detection.summary.mean_anomaly_score,
            ),
            feature_names=list(detection.feature_names),
            records=[
                DetectedLogSchema.model_validate(row) for row in selected_records
            ],
        )


class ExplanationOptionsSchema(BaseModel):
    """Options controlling Groq threat explanation generation."""

    model_config = ConfigDict(extra="forbid")

    only_anomalies: bool = True
    max_events: int = Field(default=20, ge=1, le=50)
    fallback_on_error: bool = False


class ExplainEventsRequest(BaseModel):
    """Request payload for explaining already-detected anomalous events."""

    model_config = ConfigDict(extra="forbid")

    events: list[AnomalousEventContext] = Field(..., min_length=1)
    options: ExplanationOptionsSchema = Field(default_factory=ExplanationOptionsSchema)


class ExplanationBatchResponse(BaseModel):
    """Response payload wrapping Phase 4 threat explanations."""

    model_config = ConfigDict(extra="forbid")

    explanations: list[ThreatExplanation] = Field(default_factory=list)
    errors: list[ExplanationErrorRecord] = Field(default_factory=list)
    total_anomalies: int = 0
    explained_count: int = 0
    llm_count: int = 0
    fallback_count: int = 0
    failed_count: int = 0

    @classmethod
    def from_batch_result(
        cls, result: BatchExplanationResult
    ) -> "ExplanationBatchResponse":
        return cls(
            explanations=result.explanations,
            errors=result.errors,
            total_anomalies=result.total_anomalies,
            explained_count=result.explained_count,
            llm_count=result.llm_count,
            fallback_count=result.fallback_count,
            failed_count=result.failed_count,
        )


class EndToEndAnalysisRequest(BaseModel):
    """Request payload for combined Phase 2 -> Phase 3 -> Phase 4 analysis."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(..., min_length=1)
    strict_ingestion: bool = False
    detection_options: DetectionOptionsSchema = Field(
        default_factory=DetectionOptionsSchema
    )
    explanation_options: ExplanationOptionsSchema = Field(
        default_factory=ExplanationOptionsSchema
    )


class EndToEndAnalysisResponse(BaseModel):
    """Combined response containing ingestion, detection, and threat explanations."""

    model_config = ConfigDict(extra="forbid")

    ingestion_summary: IngestionSummarySchema
    ingestion_errors: list[IngestionRecordErrorSchema] = Field(default_factory=list)
    detection_summary: DetectionSummarySchema
    detections: list[DetectedLogSchema]
    explanations: ExplanationBatchResponse
