"""Scikit-learn Isolation Forest anomaly detection engine for ThreatLens AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.ml.config import ContaminationType, IsolationForestConfig
from src.ml.exceptions import (
    InvalidDetectionInputError,
    ModelConfigurationError,
    ModelNotFittedError,
)
from src.ml.features import LogFeatureExtractor, LogInput, coerce_log_dataframe

DETECTION_COLUMNS: tuple[str, ...] = (
    "anomaly_prediction",
    "is_anomaly",
    "anomaly_score",
    "decision_score",
    "anomaly_severity",
)

SEVERITY_LABELS: tuple[str, ...] = ("normal", "low", "medium", "high", "critical")


@dataclass(frozen=True)
class AnomalyDetectionSummary:
    """Aggregate statistics produced by an anomaly detection run."""

    total_records: int
    anomaly_count: int
    normal_count: int
    anomaly_rate: float
    severity_counts: dict[str, int]
    min_anomaly_score: float | None
    max_anomaly_score: float | None
    mean_anomaly_score: float | None


@dataclass
class AnomalyDetectionResult:
    """Detection output preserving original log records alongside model predictions."""

    dataframe: pd.DataFrame
    records: list[dict[str, Any]]
    summary: AnomalyDetectionSummary
    feature_names: list[str]
    contamination: ContaminationType
    random_state: int | None


class IsolationForestDetector:
    """Unsupervised anomaly detector for canonical ThreatLens AI security logs.

    Model Behavior & Limitations
    ----------------------------
    - **Unsupervised statistical outlier detection**: Isolation Forest flags events
      that isolate quickly in random feature subspaces relative to the fitted baseline.
      An anomaly prediction (``-1``) indicates statistical rarity, not confirmed
      malicious intent.
    - **Contamination calibration**: Setting ``contamination`` to a float calibrates
      the decision boundary offset on the training sample; real-world false-positive
      rates depend on baseline representativeness and distribution drift.
    - **Row-level scope**: Features represent single-event telemetry; multi-event
      campaigns (e.g., distributed scans or slow brute force) require time-windowed
      aggregation outside single-record scoring.
    """

    def __init__(self, config: IsolationForestConfig | None = None) -> None:
        if config is not None and not isinstance(config, IsolationForestConfig):
            raise ModelConfigurationError(
                f"Expected IsolationForestConfig, got {type(config).__name__}."
            )
        self.config = config or IsolationForestConfig()
        self._feature_extractor = LogFeatureExtractor()
        self._model = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            max_samples=self.config.max_samples,
            max_features=self.config.max_features,
            bootstrap=self.config.bootstrap,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
        )
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        """Return True after the detector has been fitted."""
        return self._is_fitted

    @property
    def feature_names(self) -> list[str]:
        """Return the transformed feature names used by the fitted model."""
        if not self._is_fitted:
            raise ModelNotFittedError("Detector must be fitted before inspecting feature_names.")
        return self._feature_extractor.feature_names

    def fit(self, data: LogInput) -> "IsolationForestDetector":
        """Fit the feature extractor and Isolation Forest model on log records."""
        df = coerce_log_dataframe(data)
        if df.empty:
            raise InvalidDetectionInputError(
                "Cannot fit IsolationForestDetector on an empty dataset."
            )

        feature_matrix = self._feature_extractor.fit_transform(df)
        self._model.fit(feature_matrix)
        self._is_fitted = True
        return self

    def predict(self, data: LogInput) -> AnomalyDetectionResult:
        """Score log records with the fitted model while preserving original columns."""
        if not self._is_fitted:
            raise ModelNotFittedError(
                "IsolationForestDetector must be fitted before calling predict()."
            )

        df = coerce_log_dataframe(data)
        result_df = df.copy()

        if result_df.empty:
            result_df["anomaly_prediction"] = pd.Series(dtype="int64")
            result_df["is_anomaly"] = pd.Series(dtype="bool")
            result_df["anomaly_score"] = pd.Series(dtype="float64")
            result_df["decision_score"] = pd.Series(dtype="float64")
            result_df["anomaly_severity"] = pd.Series(dtype="object")
            empty_summary = AnomalyDetectionSummary(
                total_records=0,
                anomaly_count=0,
                normal_count=0,
                anomaly_rate=0.0,
                severity_counts={label: 0 for label in SEVERITY_LABELS},
                min_anomaly_score=None,
                max_anomaly_score=None,
                mean_anomaly_score=None,
            )
            return AnomalyDetectionResult(
                dataframe=result_df,
                records=[],
                summary=empty_summary,
                feature_names=self.feature_names,
                contamination=self.config.contamination,
                random_state=self.config.random_state,
            )

        feature_matrix = self._feature_extractor.transform(result_df)

        predictions = np.asarray(self._model.predict(feature_matrix), dtype=np.int64)
        decision_scores = np.asarray(
            self._model.decision_function(feature_matrix), dtype=np.float64
        )
        # Negate score_samples so higher values consistently indicate stronger anomalies.
        anomaly_scores = np.asarray(
            -self._model.score_samples(feature_matrix), dtype=np.float64
        )
        is_anomaly = predictions == -1
        severities = [
            self.config.severity_thresholds.classify(int(pred), float(score))
            for pred, score in zip(predictions, anomaly_scores)
        ]

        result_df["anomaly_prediction"] = pd.Series(
            predictions, index=result_df.index, dtype="int64"
        )
        result_df["is_anomaly"] = pd.Series(
            is_anomaly, index=result_df.index, dtype="bool"
        )
        result_df["anomaly_score"] = pd.Series(
            anomaly_scores, index=result_df.index, dtype="float64"
        )
        result_df["decision_score"] = pd.Series(
            decision_scores, index=result_df.index, dtype="float64"
        )
        result_df["anomaly_severity"] = pd.Series(
            severities, index=result_df.index, dtype="object"
        )

        total_records = len(result_df)
        anomaly_count = int(is_anomaly.sum())
        normal_count = total_records - anomaly_count
        severity_counts = {label: 0 for label in SEVERITY_LABELS}
        for label in severities:
            severity_counts[label] = severity_counts.get(label, 0) + 1

        summary = AnomalyDetectionSummary(
            total_records=total_records,
            anomaly_count=anomaly_count,
            normal_count=normal_count,
            anomaly_rate=anomaly_count / total_records,
            severity_counts=severity_counts,
            min_anomaly_score=float(anomaly_scores.min()),
            max_anomaly_score=float(anomaly_scores.max()),
            mean_anomaly_score=float(anomaly_scores.mean()),
        )

        return AnomalyDetectionResult(
            dataframe=result_df,
            records=result_df.to_dict(orient="records"),
            summary=summary,
            feature_names=self.feature_names,
            contamination=self.config.contamination,
            random_state=self.config.random_state,
        )

    def fit_predict(self, data: LogInput) -> AnomalyDetectionResult:
        """Fit the detector and score the provided security logs in one call."""
        self.fit(data)
        return self.predict(data)

    def save(self, path: str | Path) -> Path:
        """Persist the fitted detector artifact using joblib."""
        if not self._is_fitted:
            raise ModelNotFittedError("Cannot save an unfitted IsolationForestDetector.")
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config,
            "feature_extractor": self._feature_extractor,
            "model": self._model,
        }
        joblib.dump(payload, target_path)
        return target_path

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestDetector":
        """Load a persisted IsolationForestDetector artifact from disk."""
        source_path = Path(path)
        if not source_path.exists() or not source_path.is_file():
            raise InvalidDetectionInputError(f"Model artifact not found: {source_path}")
        try:
            payload = joblib.load(source_path)
        except Exception as exc:
            raise InvalidDetectionInputError(
                f"Failed to load model artifact from {source_path}: {exc}"
            ) from exc

        if not isinstance(payload, dict) or not {
            "config",
            "feature_extractor",
            "model",
        }.issubset(payload):
            raise InvalidDetectionInputError(
                f"Invalid model artifact structure in {source_path}."
            )

        detector = cls(config=payload["config"])
        detector._feature_extractor = payload["feature_extractor"]
        detector._model = payload["model"]
        detector._is_fitted = True
        return detector
