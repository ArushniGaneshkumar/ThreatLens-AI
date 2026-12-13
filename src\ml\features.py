"""Feature engineering and Scikit-learn preprocessing for security log anomaly detection.

Feature Selection Rationale
---------------------------
Isolation Forest isolates observations by randomly selecting a feature and splitting
between its min and max values. High-cardinality identifier fields (``event_id``,
``raw_message``, raw ``source_ip``/``destination_ip`` strings, ``user``, ``host``)
are intentionally excluded from direct one-hot encoding to avoid extreme dimensionality
and overfitting to arbitrary identifiers.

Instead, this extractor derives row-level, batch-size-invariant numerical and
categorical features from the canonical Phase 2 log schema:
- Numerical telemetry & derived ratios: ``bytes_sent``, ``bytes_received``,
  ``total_bytes``, ``bytes_ratio``, ``duration_ms``
- Port & protocol indicators: ``source_port``, ``destination_port``, ``status_code``,
  ``has_destination_port``, ``has_status_code``, ``is_well_known_dest_port``
- Network & temporal context: ``is_private_source_ip``, ``is_ipv6_source``,
  ``hour_of_day``, ``day_of_week``
- Categorical event attributes (one-hot encoded with unknown handling):
  ``protocol``, ``event_type``, ``action``, ``severity``
"""

from __future__ import annotations

import ipaddress
from collections.abc import Sequence
from typing import Any, Union

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.ingestion.preprocessor import records_to_dataframe
from src.ingestion.schema import REQUIRED_FIELDS, IngestionResult, SecurityLogRecord
from src.ml.exceptions import InvalidDetectionInputError, ModelNotFittedError

LogInput = Union[pd.DataFrame, IngestionResult, Sequence[SecurityLogRecord]]

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "bytes_sent",
    "bytes_received",
    "total_bytes",
    "bytes_ratio",
    "duration_ms",
    "source_port",
    "destination_port",
    "status_code",
    "has_destination_port",
    "has_status_code",
    "is_well_known_dest_port",
    "is_private_source_ip",
    "is_ipv6_source",
    "hour_of_day",
    "day_of_week",
)

CATEGORICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "protocol",
    "event_type",
    "action",
    "severity",
)


def coerce_log_dataframe(data: LogInput) -> pd.DataFrame:
    """Convert supported log inputs into a defensive copy of a canonical DataFrame."""
    if isinstance(data, IngestionResult):
        df = data.dataframe.copy()
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        records = list(data)
        if not all(isinstance(item, SecurityLogRecord) for item in records):
            raise InvalidDetectionInputError(
                "Sequence input must contain only SecurityLogRecord instances."
            )
        df = records_to_dataframe(records)
    else:
        raise InvalidDetectionInputError(
            "Unsupported input type for anomaly detection; expected DataFrame, "
            f"IngestionResult, or sequence of SecurityLogRecord, got {type(data).__name__}."
        )

    missing_required = [col for col in REQUIRED_FIELDS if col not in df.columns]
    if missing_required:
        raise InvalidDetectionInputError(
            f"Input DataFrame is missing required log columns: {missing_required}"
        )
    return df


def _parse_ip_flags(ip_value: Any) -> tuple[float, float]:
    """Return (is_private, is_ipv6) indicators for a source IP address."""
    if ip_value is None or (isinstance(ip_value, float) and np.isnan(ip_value)) or pd.isna(ip_value):
        raise InvalidDetectionInputError("source_ip contains missing values.")
    if not isinstance(ip_value, str) or not ip_value.strip():
        raise InvalidDetectionInputError(f"Invalid source_ip value: {ip_value!r}")
    try:
        parsed = ipaddress.ip_address(ip_value.strip())
    except ValueError as exc:
        raise InvalidDetectionInputError(f"Invalid source_ip value: {ip_value!r}") from exc
    return float(parsed.is_private), float(parsed.version == 6)


def _coerce_numeric_series(
    df: pd.DataFrame,
    column: str,
    *,
    default_fill: float,
    min_value: float | None = None,
    max_value: float | None = None,
) -> pd.Series:
    """Safely coerce an optional numeric column, validating bounds on non-null entries."""
    if column not in df.columns:
        return pd.Series(np.full(len(df), default_fill, dtype=np.float64), index=df.index)

    raw_series = df[column]
    numeric = pd.to_numeric(raw_series, errors="coerce")

    # Detect values that were non-null originally but failed numeric coercion.
    originally_present = raw_series.notna() & (raw_series.astype(str).str.strip() != "")
    bad_mask = originally_present & numeric.isna()
    if bad_mask.any():
        bad_val = raw_series[bad_mask].iloc[0]
        raise InvalidDetectionInputError(
            f"Column '{column}' contains non-numeric value: {bad_val!r}."
        )

    if not np.isfinite(numeric.dropna()).all():
        raise InvalidDetectionInputError(f"Column '{column}' contains non-finite values.")

    if min_value is not None and (numeric.dropna() < min_value).any():
        raise InvalidDetectionInputError(
            f"Column '{column}' contains values below minimum {min_value}."
        )
    if max_value is not None and (numeric.dropna() > max_value).any():
        raise InvalidDetectionInputError(
            f"Column '{column}' contains values above maximum {max_value}."
        )

    return numeric.fillna(default_fill).astype(np.float64)


def _coerce_categorical_series(
    df: pd.DataFrame,
    column: str,
    *,
    default_value: str,
    uppercase: bool = False,
) -> pd.Series:
    """Normalize a categorical column while safely filling missing values."""
    if column not in df.columns:
        return pd.Series([default_value] * len(df), index=df.index, dtype="object")

    values: list[str] = []
    for item in df[column].tolist():
        if item is None or pd.isna(item):
            values.append(default_value)
            continue
        text = str(item).strip()
        if not text:
            values.append(default_value)
            continue
        values.append(text.upper() if uppercase else text.lower())
    return pd.Series(values, index=df.index, dtype="object")


def extract_raw_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate canonical log columns and derive raw numerical and categorical features."""
    if df.empty:
        empty_cols: dict[str, pd.Series] = {
            col: pd.Series(dtype=np.float64) for col in NUMERIC_FEATURE_COLUMNS
        }
        for col in CATEGORICAL_FEATURE_COLUMNS:
            empty_cols[col] = pd.Series(dtype="object")
        return pd.DataFrame(empty_cols)

    timestamps = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise InvalidDetectionInputError(
            "Column 'timestamp' contains missing or unparseable timestamps."
        )

    if df["event_type"].isna().any() or (df["event_type"].astype(str).str.strip() == "").any():
        raise InvalidDetectionInputError("Column 'event_type' contains missing or empty values.")

    ip_flags = [_parse_ip_flags(val) for val in df["source_ip"].tolist()]
    is_private_ip = np.array([flag[0] for flag in ip_flags], dtype=np.float64)
    is_ipv6 = np.array([flag[1] for flag in ip_flags], dtype=np.float64)

    bytes_sent = _coerce_numeric_series(df, "bytes_sent", default_fill=0.0, min_value=0.0)
    bytes_received = _coerce_numeric_series(df, "bytes_received", default_fill=0.0, min_value=0.0)
    duration_ms = _coerce_numeric_series(df, "duration_ms", default_fill=0.0, min_value=0.0)

    source_port = _coerce_numeric_series(
        df, "source_port", default_fill=-1.0, min_value=0.0, max_value=65535.0
    )
    destination_port = _coerce_numeric_series(
        df, "destination_port", default_fill=-1.0, min_value=0.0, max_value=65535.0
    )
    status_code = _coerce_numeric_series(df, "status_code", default_fill=-1.0, min_value=0.0)

    has_destination_port = (destination_port >= 0.0).astype(np.float64)
    has_status_code = (status_code >= 0.0).astype(np.float64)
    is_well_known_dest_port = (
        (destination_port >= 0.0) & (destination_port <= 1023.0)
    ).astype(np.float64)

    total_bytes = bytes_sent + bytes_received
    bytes_ratio = (bytes_sent + 1.0) / (bytes_received + 1.0)

    features = pd.DataFrame(
        {
            "bytes_sent": bytes_sent,
            "bytes_received": bytes_received,
            "total_bytes": total_bytes,
            "bytes_ratio": bytes_ratio,
            "duration_ms": duration_ms,
            "source_port": source_port,
            "destination_port": destination_port,
            "status_code": status_code,
            "has_destination_port": has_destination_port,
            "has_status_code": has_status_code,
            "is_well_known_dest_port": is_well_known_dest_port,
            "is_private_source_ip": is_private_ip,
            "is_ipv6_source": is_ipv6,
            "hour_of_day": timestamps.dt.hour.astype(np.float64),
            "day_of_week": timestamps.dt.day_of_week.astype(np.float64),
            "protocol": _coerce_categorical_series(
                df, "protocol", default_value="UNKNOWN", uppercase=True
            ),
            "event_type": _coerce_categorical_series(
                df, "event_type", default_value="unknown", uppercase=False
            ),
            "action": _coerce_categorical_series(
                df, "action", default_value="unknown", uppercase=False
            ),
            "severity": _coerce_categorical_series(
                df, "severity", default_value="unknown", uppercase=False
            ),
        },
        index=df.index,
    )
    return features


class LogFeatureExtractor:
    """Scikit-learn compatible transformer converting canonical security logs into numeric matrices."""

    def __init__(self) -> None:
        self._transformer = ColumnTransformer(
            transformers=[
                (
                    "num",
                    SimpleImputer(strategy="constant", fill_value=-1.0),
                    list(NUMERIC_FEATURE_COLUMNS),
                ),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            (
                                "imputer",
                                SimpleImputer(strategy="constant", fill_value="unknown"),
                            ),
                            (
                                "encoder",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    sparse_output=False,
                                    dtype=np.float64,
                                ),
                            ),
                        ]
                    ),
                    list(CATEGORICAL_FEATURE_COLUMNS),
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        """Return True after the transformer has been fitted."""
        return self._is_fitted

    @property
    def feature_names(self) -> list[str]:
        """Return output feature names after encoding."""
        if not self._is_fitted:
            raise ModelNotFittedError("LogFeatureExtractor must be fitted before inspecting features.")
        return list(self._transformer.get_feature_names_out())

    def fit(self, df: pd.DataFrame) -> "LogFeatureExtractor":
        """Fit imputers and categorical encoders on validated security logs."""
        if df.empty:
            raise InvalidDetectionInputError(
                "Cannot fit feature extractor on an empty dataset."
            )
        feature_frame = extract_raw_feature_frame(df)
        self._transformer.fit(feature_frame)
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform validated security logs into a dense float64 feature matrix."""
        if not self._is_fitted:
            raise ModelNotFittedError("LogFeatureExtractor must be fitted before transform().")
        if df.empty:
            return np.empty((0, len(self.feature_names)), dtype=np.float64)
        feature_frame = extract_raw_feature_frame(df)
        matrix = self._transformer.transform(feature_frame)
        return np.asarray(matrix, dtype=np.float64)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit the feature extractor and transform the input DataFrame."""
        self.fit(df)
        return self.transform(df)
