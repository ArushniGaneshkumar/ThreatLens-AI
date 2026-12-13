"""Configuration models for Isolation Forest anomaly detection and severity thresholds."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Union

from src.ml.exceptions import ModelConfigurationError

ContaminationType = Union[float, Literal["auto"]]
MaxSamplesType = Union[int, float, Literal["auto"]]


@dataclass(frozen=True)
class SeverityThresholds:
    """Score thresholds mapping Isolation Forest anomaly scores to severity levels.

    Anomaly scores are defined as ``-score_samples(X)`` (typically in ``[0.0, 1.0]``),
    where higher values indicate shorter average isolation path lengths (more anomalous).
    Events predicted as normal (``1``) are labeled ``"normal"``. Events predicted as
    anomalous (``-1``) are categorized into ``"low"``, ``"medium"``, ``"high"``, or
    ``"critical"`` based on these thresholds.
    """

    medium: float = 0.55
    high: float = 0.62
    critical: float = 0.70

    def __post_init__(self) -> None:
        for name, val in (
            ("medium", self.medium),
            ("high", self.high),
            ("critical", self.critical),
        ):
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise ModelConfigurationError(
                    f"Threshold '{name}' must be a numeric value, got {val!r}."
                )
            if not 0.0 <= float(val) <= 1.0:
                raise ModelConfigurationError(
                    f"Threshold '{name}' must be in [0.0, 1.0], got {val!r}."
                )

        if not (self.medium < self.high < self.critical):
            raise ModelConfigurationError(
                "Severity thresholds must satisfy medium < high < critical "
                f"(got medium={self.medium}, high={self.high}, critical={self.critical})."
            )

    def classify(self, anomaly_prediction: int, anomaly_score: float) -> str:
        """Map an Isolation Forest prediction and score to a severity label."""
        if anomaly_prediction == 1:
            return "normal"
        if anomaly_score >= self.critical:
            return "critical"
        if anomaly_score >= self.high:
            return "high"
        if anomaly_score >= self.medium:
            return "medium"
        return "low"


@dataclass(frozen=True)
class IsolationForestConfig:
    """Hyperparameters and severity rules for IsolationForestDetector."""

    n_estimators: int = 100
    contamination: ContaminationType = 0.05
    max_samples: MaxSamplesType = "auto"
    max_features: float = 1.0
    bootstrap: bool = False
    random_state: int | None = 42
    n_jobs: int | None = None
    severity_thresholds: SeverityThresholds = field(default_factory=SeverityThresholds)

    def __post_init__(self) -> None:
        if not isinstance(self.n_estimators, int) or isinstance(self.n_estimators, bool):
            raise ModelConfigurationError("n_estimators must be an integer.")
        if self.n_estimators < 1:
            raise ModelConfigurationError(
                f"n_estimators must be >= 1, got {self.n_estimators}."
            )

        if self.contamination != "auto":
            if (
                not isinstance(self.contamination, (int, float))
                or isinstance(self.contamination, bool)
                or not (0.0 < float(self.contamination) <= 0.5)
            ):
                raise ModelConfigurationError(
                    "contamination must be 'auto' or a float in (0.0, 0.5], "
                    f"got {self.contamination!r}."
                )

        if self.max_samples != "auto":
            if isinstance(self.max_samples, bool) or not isinstance(
                self.max_samples, (int, float)
            ):
                raise ModelConfigurationError(
                    f"max_samples must be 'auto', int, or float, got {self.max_samples!r}."
                )
            if isinstance(self.max_samples, int) and self.max_samples < 1:
                raise ModelConfigurationError(
                    f"Integer max_samples must be >= 1, got {self.max_samples}."
                )
            if isinstance(self.max_samples, float) and not (0.0 < self.max_samples <= 1.0):
                raise ModelConfigurationError(
                    f"Float max_samples must be in (0.0, 1.0], got {self.max_samples}."
                )

        if (
            not isinstance(self.max_features, (int, float))
            or isinstance(self.max_features, bool)
            or not (0.0 < float(self.max_features) <= 1.0)
        ):
            raise ModelConfigurationError(
                f"max_features must be in (0.0, 1.0], got {self.max_features!r}."
            )

        if self.random_state is not None and (
            not isinstance(self.random_state, int) or isinstance(self.random_state, bool)
        ):
            raise ModelConfigurationError(
                f"random_state must be an integer or None, got {self.random_state!r}."
            )
