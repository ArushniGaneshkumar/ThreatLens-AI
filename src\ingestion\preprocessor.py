"""Normalization, timestamp standardization, missing-value handling, and validation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone, tzinfo
from typing import Any, Optional

import pandas as pd
from pydantic import ValidationError

from src.ingestion.exceptions import LogValidationError
from src.ingestion.schema import (
    CANONICAL_COLUMNS,
    FIELD_ALIASES,
    MISSING_STRING_TOKENS,
    IngestionRecordError,
    SecurityLogRecord,
)

_NUMERIC_EPOCH_PATTERN = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


def is_missing_value(value: Any) -> bool:
    """Return True if a raw cell value represents a missing or null token."""
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        return value.strip().lower() in MISSING_STRING_TOKENS
    try:
        result = pd.isna(value)
        if isinstance(result, bool):
            return result
    except (TypeError, ValueError):
        pass
    return False


def map_record_aliases(raw_record: dict[str, Any]) -> dict[str, Any]:
    """Map known field aliases in a raw record to canonical schema column names."""
    canonical_set = set(CANONICAL_COLUMNS)
    mapped: dict[str, Any] = {}

    # Apply exact canonical keys first so aliases do not overwrite explicit canonical fields.
    for key, value in raw_record.items():
        clean_key = str(key).strip()
        lower_key = clean_key.lower()
        if lower_key in canonical_set:
            mapped[lower_key] = value

    for key, value in raw_record.items():
        clean_key = str(key).strip().lower()
        target_key = FIELD_ALIASES.get(clean_key, clean_key)
        if target_key in canonical_set and target_key not in mapped:
            mapped[target_key] = value

    return mapped


def _epoch_to_utc(epoch_value: float) -> datetime:
    """Convert Unix epoch seconds or milliseconds to a UTC-aware datetime."""
    if not math.isfinite(epoch_value):
        raise ValueError(f"Non-finite epoch timestamp: {epoch_value!r}")
    # Treat values >= 1e11 (~1973 in ms, year 5138 in seconds) as milliseconds.
    seconds = epoch_value / 1000.0 if abs(epoch_value) >= 1e11 else epoch_value
    try:
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(f"Out-of-range epoch timestamp: {epoch_value!r}") from exc


def normalize_timestamp(
    value: Any,
    default_tz: tzinfo = timezone.utc,
) -> datetime:
    """Parse timestamps (ISO-8601, common datetime strings, or Unix epoch) into UTC."""
    if is_missing_value(value):
        raise ValueError("Missing required field 'timestamp'.")

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("Missing required field 'timestamp'.")
        dt = value.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=default_tz)
        return dt.astimezone(timezone.utc)

    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=default_tz)
        return dt.astimezone(timezone.utc)

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _epoch_to_utc(float(value))

    if isinstance(value, str):
        text = value.strip()
        if _NUMERIC_EPOCH_PATTERN.match(text):
            return _epoch_to_utc(float(text))

        try:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=default_tz)
            return dt.astimezone(timezone.utc)
        except ValueError:
            pass

        parsed = pd.to_datetime(text, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"Unparseable timestamp: {value!r}")
        dt = parsed.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=default_tz)
        return dt.astimezone(timezone.utc)

    raise ValueError(f"Unsupported timestamp type {type(value).__name__}: {value!r}")


def _parse_int_value(value: Any, field_name: str) -> int:
    """Parse an integer value while safely handling float representations like 443.0."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got boolean.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{field_name} must be a whole integer, got {value!r}.")
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            try:
                as_float = float(text)
            except ValueError as exc:
                raise ValueError(f"Invalid integer for {field_name}: {value!r}") from exc
            if not math.isfinite(as_float) or not as_float.is_integer():
                raise ValueError(f"Invalid integer for {field_name}: {value!r}")
            return int(as_float)
    raise ValueError(f"Invalid integer type for {field_name}: {value!r}")


def _parse_float_value(value: Any, field_name: str) -> float:
    """Parse a finite float value."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, got boolean.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float for {field_name}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite value for {field_name}: {value!r}")
    return parsed


def _generate_event_id(row_index: int, normalized_payload: dict[str, Any]) -> str:
    """Generate a deterministic event identifier when a log lacks an event_id."""
    digest_source = json.dumps(
        {
            "row_index": row_index,
            "timestamp": normalized_payload["timestamp"].isoformat(),
            "source_ip": normalized_payload.get("source_ip"),
            "event_type": normalized_payload.get("event_type"),
        },
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:16]
    return f"evt_{digest}"


def preprocess_record(
    raw_record: dict[str, Any],
    row_index: int,
    default_tz: tzinfo = timezone.utc,
) -> tuple[SecurityLogRecord, dict[str, int]]:
    """Normalize, impute missing defaults, and validate a single raw log dictionary."""
    mapped = map_record_aliases(raw_record)
    imputed_fields: dict[str, int] = {}

    def _track_impute(field_name: str) -> None:
        imputed_fields[field_name] = imputed_fields.get(field_name, 0) + 1

    timestamp_utc = normalize_timestamp(mapped.get("timestamp"), default_tz=default_tz)

    raw_source_ip = mapped.get("source_ip")
    source_ip = None if is_missing_value(raw_source_ip) else str(raw_source_ip).strip()
    if source_ip is None:
        raise ValueError("Missing required field 'source_ip'.")

    raw_event_type = mapped.get("event_type")
    event_type = None if is_missing_value(raw_event_type) else str(raw_event_type).strip()
    if event_type is None:
        raise ValueError("Missing required field 'event_type'.")

    raw_dest_ip = mapped.get("destination_ip")
    destination_ip = None if is_missing_value(raw_dest_ip) else str(raw_dest_ip).strip()

    source_port = (
        None
        if is_missing_value(mapped.get("source_port"))
        else _parse_int_value(mapped.get("source_port"), "source_port")
    )
    destination_port = (
        None
        if is_missing_value(mapped.get("destination_port"))
        else _parse_int_value(mapped.get("destination_port"), "destination_port")
    )
    status_code = (
        None
        if is_missing_value(mapped.get("status_code"))
        else _parse_int_value(mapped.get("status_code"), "status_code")
    )

    if is_missing_value(mapped.get("protocol")):
        protocol = "UNKNOWN"
        _track_impute("protocol")
    else:
        protocol = str(mapped.get("protocol")).strip()

    if is_missing_value(mapped.get("action")):
        action = "unknown"
        _track_impute("action")
    else:
        action = str(mapped.get("action")).strip()

    if is_missing_value(mapped.get("severity")):
        severity = "unknown"
        _track_impute("severity")
    else:
        severity = str(mapped.get("severity")).strip()

    if is_missing_value(mapped.get("bytes_sent")):
        bytes_sent = 0
        _track_impute("bytes_sent")
    else:
        bytes_sent = _parse_int_value(mapped.get("bytes_sent"), "bytes_sent")

    if is_missing_value(mapped.get("bytes_received")):
        bytes_received = 0
        _track_impute("bytes_received")
    else:
        bytes_received = _parse_int_value(mapped.get("bytes_received"), "bytes_received")

    if is_missing_value(mapped.get("duration_ms")):
        duration_ms = 0.0
        _track_impute("duration_ms")
    else:
        duration_ms = _parse_float_value(mapped.get("duration_ms"), "duration_ms")

    user = None if is_missing_value(mapped.get("user")) else str(mapped.get("user")).strip()
    host = None if is_missing_value(mapped.get("host")) else str(mapped.get("host")).strip()
    raw_message = (
        None
        if is_missing_value(mapped.get("raw_message"))
        else str(mapped.get("raw_message")).strip()
    )

    candidate: dict[str, Any] = {
        "timestamp": timestamp_utc,
        "source_ip": source_ip,
        "destination_ip": destination_ip,
        "source_port": source_port,
        "destination_port": destination_port,
        "protocol": protocol,
        "event_type": event_type,
        "action": action,
        "severity": severity,
        "bytes_sent": bytes_sent,
        "bytes_received": bytes_received,
        "duration_ms": duration_ms,
        "status_code": status_code,
        "user": user,
        "host": host,
        "raw_message": raw_message,
    }

    if is_missing_value(mapped.get("event_id")):
        candidate["event_id"] = _generate_event_id(row_index, candidate)
        _track_impute("event_id")
    else:
        candidate["event_id"] = str(mapped.get("event_id")).strip()

    record = SecurityLogRecord(**candidate)
    return record, imputed_fields


def records_to_dataframe(records: list[SecurityLogRecord]) -> pd.DataFrame:
    """Convert validated SecurityLogRecord objects into a canonical Pandas DataFrame."""
    if not records:
        empty_data = {col: pd.Series(dtype="object") for col in CANONICAL_COLUMNS}
        empty_data["timestamp"] = pd.Series(dtype="datetime64[us, UTC]")
        empty_data["bytes_sent"] = pd.Series(dtype="int64")
        empty_data["bytes_received"] = pd.Series(dtype="int64")
        empty_data["duration_ms"] = pd.Series(dtype="float64")
        empty_data["source_port"] = pd.Series(dtype="Int64")
        empty_data["destination_port"] = pd.Series(dtype="Int64")
        empty_data["status_code"] = pd.Series(dtype="Int64")
        return pd.DataFrame(empty_data, columns=list(CANONICAL_COLUMNS))

    rows = [record.model_dump() for record in records]
    df = pd.DataFrame(rows, columns=list(CANONICAL_COLUMNS))
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[us, UTC]")
    df["bytes_sent"] = df["bytes_sent"].astype("int64")
    df["bytes_received"] = df["bytes_received"].astype("int64")
    df["duration_ms"] = df["duration_ms"].astype("float64")
    for nullable_int_col in ("source_port", "destination_port", "status_code"):
        df[nullable_int_col] = df[nullable_int_col].astype("Int64")
    return df


def preprocess_records(
    raw_records: list[dict[str, Any]],
    *,
    strict: bool = False,
    default_tz: tzinfo = timezone.utc,
) -> tuple[pd.DataFrame, list[SecurityLogRecord], list[IngestionRecordError], dict[str, int]]:
    """Preprocess and validate a batch of raw log dictionaries."""
    valid_records: list[SecurityLogRecord] = []
    errors: list[IngestionRecordError] = []
    imputed_totals: dict[str, int] = {}

    for idx, raw_record in enumerate(raw_records):
        if not isinstance(raw_record, dict):
            reason = f"Expected object/dict record, got {type(raw_record).__name__}."
            if strict:
                raise LogValidationError(f"Row {idx}: {reason}")
            errors.append(
                IngestionRecordError(
                    row_index=idx,
                    reason=reason,
                    raw_record={"value": raw_record},
                )
            )
            continue

        try:
            record, record_imputed = preprocess_record(
                raw_record,
                row_index=idx,
                default_tz=default_tz,
            )
        except (ValueError, ValidationError) as exc:
            reason = str(exc)
            if strict:
                raise LogValidationError(f"Row {idx}: {reason}") from exc
            errors.append(
                IngestionRecordError(
                    row_index=idx,
                    reason=reason,
                    raw_record=dict(raw_record),
                )
            )
            continue

        valid_records.append(record)
        for field_name, count in record_imputed.items():
            imputed_totals[field_name] = imputed_totals.get(field_name, 0) + count

    df = records_to_dataframe(valid_records)
    return df, valid_records, errors, imputed_totals
