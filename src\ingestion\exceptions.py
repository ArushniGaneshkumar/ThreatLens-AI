"""Custom exceptions for the ThreatLens AI ingestion package."""


class IngestionError(Exception):
    """Base exception for errors during log ingestion or preprocessing."""


class UnsupportedFormatError(IngestionError):
    """Raised when an unsupported or undetectable log file format is provided."""


class LogParseError(IngestionError):
    """Raised when raw CSV or JSON input cannot be parsed."""


class LogValidationError(IngestionError):
    """Raised in strict mode when log records fail schema validation."""
