"""End-to-end log ingestion and preprocessing pipeline."""

from __future__ import annotations

from datetime import timezone, tzinfo
from typing import Any, Optional

from src.ingestion.loader import LogSource, detect_log_format, load_csv_logs, load_json_logs
from src.ingestion.preprocessor import preprocess_records
from src.ingestion.schema import IngestionResult, IngestionSummary


class LogIngestionPipeline:
    """Coordinates loading, alias mapping, normalization, and validation of logs."""

    def __init__(
        self,
        *,
        strict: bool = False,
        default_tz: tzinfo = timezone.utc,
    ) -> None:
        self.strict = strict
        self.default_tz = default_tz

    def ingest_records(
        self,
        raw_records: list[dict[str, Any]],
        *,
        source_format: str = "records",
    ) -> IngestionResult:
        """Normalize and validate an in-memory list of raw log dictionaries."""
        df, valid_records, errors, imputed_counts = preprocess_records(
            raw_records,
            strict=self.strict,
            default_tz=self.default_tz,
        )
        summary = IngestionSummary(
            source_format=source_format,
            total_records=len(raw_records),
            valid_records=len(valid_records),
            invalid_records=len(errors),
            imputed_counts=imputed_counts,
        )
        return IngestionResult(
            dataframe=df,
            records=valid_records,
            summary=summary,
            errors=errors,
        )

    def ingest_csv(self, source: LogSource) -> IngestionResult:
        """Load, normalize, and validate security logs from CSV input."""
        raw_records = load_csv_logs(source)
        return self.ingest_records(raw_records, source_format="csv")

    def ingest_json(self, source: LogSource) -> IngestionResult:
        """Load, normalize, and validate security logs from JSON or NDJSON input."""
        raw_records = load_json_logs(source)
        return self.ingest_records(raw_records, source_format="json")

    def ingest(
        self,
        source: LogSource,
        *,
        file_format: Optional[str] = None,
    ) -> IngestionResult:
        """Auto-detect format (or use explicit format) and ingest security logs."""
        detected = detect_log_format(source, explicit_format=file_format)
        if detected == "csv":
            return self.ingest_csv(source)
        return self.ingest_json(source)


def ingest_logs(
    source: LogSource,
    *,
    file_format: Optional[str] = None,
    strict: bool = False,
    default_tz: tzinfo = timezone.utc,
) -> IngestionResult:
    """Convenience function to ingest CSV or JSON security logs."""
    pipeline = LogIngestionPipeline(strict=strict, default_tz=default_tz)
    return pipeline.ingest(source, file_format=file_format)


def ingest_csv(
    source: LogSource,
    *,
    strict: bool = False,
    default_tz: tzinfo = timezone.utc,
) -> IngestionResult:
    """Convenience function to ingest CSV security logs."""
    pipeline = LogIngestionPipeline(strict=strict, default_tz=default_tz)
    return pipeline.ingest_csv(source)


def ingest_json(
    source: LogSource,
    *,
    strict: bool = False,
    default_tz: tzinfo = timezone.utc,
) -> IngestionResult:
    """Convenience function to ingest JSON or NDJSON security logs."""
    pipeline = LogIngestionPipeline(strict=strict, default_tz=default_tz)
    return pipeline.ingest_json(source)
