"""Pydantic schemas for ThreatLens AI LLM inputs, validated outputs, and batch results."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _coerce_optional_int(value: Any) -> Optional[int]:
    """Convert pandas NA/NaN values cleanly to None for optional integer fields."""
    if value is None or pd.isna(value):
        return None
    return int(value)


def _coerce_optional_str(value: Any) -> Optional[str]:
    """Convert pandas NA/NaN or blank strings cleanly to None."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


class AnomalousEventContext(BaseModel):
    """Canonical log telemetry paired with Phase 3 Isolation Forest outputs."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    event_id: str = Field(..., min_length=1)
    timestamp: datetime
    source_ip: str = Field(..., min_length=1)
    destination_ip: Optional[str] = None
    source_port: Optional[int] = Field(default=None, ge=0, le=65535)
    destination_port: Optional[int] = Field(default=None, ge=0, le=65535)
    protocol: str = Field(default="UNKNOWN", min_length=1)
    event_type: str = Field(..., min_length=1)
    action: str = Field(default="unknown", min_length=1)
    severity: str = Field(default="unknown", min_length=1)
    bytes_sent: int = Field(default=0, ge=0)
    bytes_received: int = Field(default=0, ge=0)
    duration_ms: float = Field(default=0.0, ge=0.0)
    status_code: Optional[int] = Field(default=None, ge=0)
    user: Optional[str] = None
    host: Optional[str] = None
    raw_message: Optional[str] = None
    anomaly_prediction: int
    is_anomaly: bool
    anomaly_score: float
    decision_score: float
    anomaly_severity: str = Field(..., min_length=1)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        """Ensure event timestamps are normalized to UTC."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @field_validator("source_port", "destination_port", "status_code", mode="before")
    @classmethod
    def normalize_nullable_ints(cls, value: Any) -> Optional[int]:
        """Handle pandas nullable Int64 / NaN values gracefully."""
        return _coerce_optional_int(value)

    @field_validator("destination_ip", "user", "host", "raw_message", mode="before")
    @classmethod
    def normalize_nullable_strings(cls, value: Any) -> Optional[str]:
        """Handle NaN / empty strings cleanly for optional metadata fields."""
        return _coerce_optional_str(value)


class LLMThreatAnalysisPayload(BaseModel):
    """Strict Pydantic contract enforced on JSON responses returned by Groq LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    summary: str = Field(..., min_length=10, max_length=1200)
    potential_threat_type: str = Field(..., min_length=3, max_length=150)
    risk_assessment: Literal["informational", "low", "medium", "high", "critical"]
    key_indicators: list[str] = Field(..., min_length=1, max_length=8)
    recommended_actions: list[str] = Field(..., min_length=1, max_length=8)
    confidence_note: str = Field(..., min_length=10, max_length=600)

    @field_validator("key_indicators", "recommended_actions")
    @classmethod
    def ensure_non_empty_items(cls, items: list[str]) -> list[str]:
        """Reject lists containing blank items."""
        cleaned = [item.strip() for item in items if isinstance(item, str) and item.strip()]
        if not cleaned:
            raise ValueError("List must contain at least one non-empty item.")
        return cleaned


class ThreatExplanation(BaseModel):
    """Validated threat explanation record with provenance metadata."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    event_id: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=10)
    potential_threat_type: str = Field(..., min_length=3)
    risk_assessment: Literal["informational", "low", "medium", "high", "critical"]
    key_indicators: list[str] = Field(..., min_length=1)
    recommended_actions: list[str] = Field(..., min_length=1)
    confidence_note: str = Field(..., min_length=10)
    source: Literal["groq", "fallback"]
    is_llm_generated: bool
    model_name: Optional[str] = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExplanationErrorRecord(BaseModel):
    """Structured error record when an individual event fails explanation."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    error_type: str
    reason: str
    retryable: bool = False


class BatchExplanationResult(BaseModel):
    """Aggregate result returned by ThreatExplainer batch processing."""

    model_config = ConfigDict(extra="forbid")

    explanations: list[ThreatExplanation] = Field(default_factory=list)
    errors: list[ExplanationErrorRecord] = Field(default_factory=list)
    total_anomalies: int = Field(default=0, ge=0)
    explained_count: int = Field(default=0, ge=0)
    llm_count: int = Field(default=0, ge=0)
    fallback_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
