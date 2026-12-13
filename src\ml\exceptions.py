"""Custom exceptions for the ThreatLens AI machine learning anomaly detection package."""


class AnomalyDetectionError(Exception):
    """Base exception for errors in anomaly detection and feature extraction."""


class ModelConfigurationError(AnomalyDetectionError):
    """Raised when Isolation Forest or severity threshold parameters are invalid."""


class ModelNotFittedError(AnomalyDetectionError):
    """Raised when inference or persistence is attempted before fitting the model."""


class InvalidDetectionInputError(AnomalyDetectionError):
    """Raised when input log data fails validation or is unsuitable for processing."""
