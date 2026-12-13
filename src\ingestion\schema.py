"""Canonical security log schema, field aliases, and ingestion result models."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

REQUIRED_FIELDS: tuple[str, ...] = ("timestamp", "source_ip", "event_type")

CANONICAL_COLUMNS: tuple[str, ...] = (
    "event_id",
    "timestamp",
    "source_ip",
    "destination_ip",
    "source_port",
    "destination_port",
    "protocol",
    "event_type",
    "action",
    "severity",
    "bytes_sent",
    "bytes_received",
    "duration_ms",
    "status_code",
    "user",
    "host",
    "raw_message",
)

# Maps common log field variants to canonical ThreatLens schema column names.
FIELD_ALIASES: dict[str, str] = {
    "id": "event_id",
    "log_id": "event_id",
    "ts": "timestamp",
    "time": "timestamp",
    "datetime": "timestamp",
    "event_time": "timestamp",
    "@timestamp": "timestamp",
    "created_at": "timestamp",
    "src_ip": "source_ip",
    "src": "source_ip",
    "client_ip": "source_ip",
    "srcip": "source_ip",
    "source_addr": "source_ip",
    "dst_ip": "destination_ip",
    "dst": "destination_ip",
    "dest_ip": "destination_ip",
    "target_ip": "destination_ip",
    "dstip": "destination_ip",
    "sport": "source_port",
    "src_port": "source_port",
    "dport": "destination_port",
    "dst_port": "destination_port",
    "dest_port": "destination_port",
    "proto": "protocol",
    "type": "event_type",
    "event": "event_type",
    "category": "event_type",
    "outcome": "action",
    "disposition": "action",
    "level": "severity",
    "sev": "severity",
    "priority": "severity",
    "bytes_out": "bytes_sent",
    "sent_bytes": "bytes_sent",
    "out_bytes": "bytes_sent",
    "bytes_in": "bytes_received",
    "received_bytes": "bytes_received",
    "in_bytes": "bytes_received",
    "duration": "duration_ms",
    "latency_ms": "duration_ms",
    "status": "status_code",
    "http_status": "status_code",
    "username": "user",
    "account": "user",
    "hostname": "host",
    "device": "host",
    "message": "raw_message",
    "msg": "raw_message",
    "description": "raw_message",
}

SEVERITY_ALIASES: dict[str, str] = {
    "info": "info",
    "informational": "info",
    "debug": "info",
    "notice": "low",
    "low": "low",
    "warn": "medium",
    "warning": "medium",
    "med": "medium",
    "medium": "medium",
    "err": "high",
    "error": "high",
    "high": "high",
    "crit": "critical",
    "critical": "critical",
    "alert": "critical",
    "emerg": "critical",
    "emergency": "critical",
    "unknown": "unknown",
}

VALID_SEVERITIES: frozenset[str] = frozenset(
    {"info", "low", "medium", "high", "critical", "unknown"}
)

MISSING_STRING_TOKENS: frozenset[str] = frozenset(
    {"", "none", "null", "nan", "na", "n/a", "nil", "-", "--"}
)


def _normalize_ip(value: Any, field_name: str) -> str:
    """Validate and return canonical string representation of an IPv4 or IPv6 address."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty IP address string.")
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError as exc:
        raise ValueError(f"Invalid IP address for {field_name}: {value!r}") from exc


def _normalize_snake_case(value: str) -> str:
    """Normalize free-form labels into lowercase snake_case identifiers."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    return cleaned.strip("_")


class SecurityLogRecord(BaseModel):
    """Canonical validated schema for a single ThreatLens AI security event."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    event_id: str = Field(..., min_length=1)
    timestamp: datetime
    source_ip: str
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

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime) -> datetime:
        """Ensure timestamps are timezone-aware and normalized to UTC."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @field_validator("source_ip")
    @classmethod
    def validate_source_ip(cls, value: Any) -> str:
        """Validate required source IP address."""
        return _normalize_ip(value, "source_ip")

    @field_validator("destination_ip")
    @classmethod
    def validate_destination_ip(cls, value: Any) -> Optional[str]:
        """Validate optional destination IP address when provided."""
        if value is None:
            return None
        return _normalize_ip(value, "destination_ip")

    @field_validator("event_type")
    @classmethod
    def normalize_event_type(cls, value: str) -> str:
        """Normalize event_type to lowercase snake_case and ensure non-empty."""
        normalized = _normalize_snake_case(value)
        if not normalized:
            raise ValueError("event_type must not be empty.")
        return normalized

    @field_validator("protocol")
    @classmethod
    def normalize_protocol(cls, value: str) -> str:
        """Normalize protocol names to uppercase."""
        cleaned = value.strip().upper()
        return cleaned if cleaned else "UNKNOWN"

    @field_validator("action")
    @classmethod
    def normalize_action(cls, value: str) -> str:
        """Normalize action labels to lowercase snake_case."""
        normalized = _normalize_snake_case(value)
        return normalized if normalized else "unknown"

    @field_validator("severity")
    @classmethod
    def normalize_severity(cls, value: str) -> str:
        """Map severity aliases to the canonical severity vocabulary."""
        normalized = _normalize_snake_case(value)
        mapped = SEVERITY_ALIASES.get(normalized)
        if mapped in VALID_SEVERITIES:
            return mapped
        raise ValueError(
            f"Unsupported severity {value!r}; expected one of {sorted(VALID_SEVERITIES)}."
        )


@dataclass(frozen=True)
class IngestionRecordError:
    """Details about an individual record that failed validation."""

    row_index: int
    reason: str
    raw_record: dict[str, Any]


@dataclass(frozen=True)
class IngestionSummary:
    """Aggregate statistics from an ingestion run."""

    source_format: str
    total_records: int
    valid_records: int
    invalid_records: int
    imputed_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class IngestionResult:
    """Container holding normalized logs, validated records, summary, and errors."""

    dataframe: pd.DataFrame
    records: list[SecurityLogRecord]
    summary: IngestionSummary
    errors: list[IngestionRecordError] = field(default_factory=list)
