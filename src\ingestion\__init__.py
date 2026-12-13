"""Security log ingestion, parsing, normalization, and validation package."""

from src.ingestion.exceptions import (
    IngestionError,
    LogParseError,
    LogValidationError,
    UnsupportedFormatError,
)
from src.ingestion.loader import detect_log_format, load_csv_logs, load_json_logs
from src.ingestion.pipeline import (
    LogIngestionPipeline,
    ingest_csv,
    ingest_json,
    ingest_logs,
)
from src.ingestion.preprocessor import (
    is_missing_value,
    map_record_aliases,
    normalize_timestamp,
    preprocess_record,
    preprocess_records,
    records_to_dataframe,
)
from src.ingestion.schema import (
    CANONICAL_COLUMNS,
    FIELD_ALIASES,
    REQUIRED_FIELDS,
    VALID_SEVERITIES,
    IngestionRecordError,
    IngestionResult,
    IngestionSummary,
    SecurityLogRecord,
)

__all__ = [
    "CANONICAL_COLUMNS",
    "FIELD_ALIASES",
    "REQUIRED_FIELDS",
    "VALID_SEVERITIES",
    "IngestionError",
    "IngestionRecordError",
    "IngestionResult",
    "IngestionSummary",
    "LogIngestionPipeline",
    "LogParseError",
    "LogValidationError",
    "SecurityLogRecord",
    "UnsupportedFormatError",
    "detect_log_format",
    "ingest_csv",
    "ingest_json",
    "ingest_logs",
    "is_missing_value",
    "load_csv_logs",
    "load_json_logs",
    "map_record_aliases",
    "normalize_timestamp",
    "preprocess_record",
    "preprocess_records",
    "records_to_dataframe",
]
