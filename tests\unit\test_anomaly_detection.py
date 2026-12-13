"""Unit tests for ThreatLens AI Phase 3 Isolation Forest anomaly detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion import CANONICAL_COLUMNS, LogIngestionPipeline
from src.ml import (
    DETECTION_COLUMNS,
    InvalidDetectionInputError,
    IsolationForestConfig,
    IsolationForestDetector,
    ModelConfigurationError,
    ModelNotFittedError,
    SeverityThresholds,
)


def _build_synthetic_baseline_records(count: int = 30) -> list[dict[str, object]]:
    """Create a synthetic baseline of routine network events using RFC 5737 IPs."""
    records: list[dict[str, object]] = []
    for idx in range(count):
        records.append(
            {
                "event_id": f"norm-{idx:03d}",
                "timestamp": f"2026-05-10T10:{idx % 60:02d}:00Z",
                "source_ip": f"192.0.2.{(idx % 10) + 10}",
                "destination_ip": "198.51.100.20",
                "source_port": 50000 + idx,
                "destination_port": 443,
                "protocol": "HTTPS",
                "event_type": "network_connection",
                "action": "allow",
                "severity": "info",
                "bytes_sent": 800 + (idx % 5) * 40,
                "bytes_received": 2400 + (idx % 5) * 60,
                "duration_ms": 25.0 + (idx % 4) * 2.5,
                "status_code": 200,
                "user": f"svc_web_{idx % 3}",
                "host": "web-01",
                "raw_message": "Routine HTTPS request",
            }
        )
    return records


def _build_synthetic_outlier_record(event_id: str = "anom-001") -> dict[str, object]:
    """Create a synthetic statistical outlier with extreme volume and unusual attributes."""
    return {
        "event_id": event_id,
        "timestamp": "2026-05-10T03:15:00Z",
        "source_ip": "2001:db8::99",
        "destination_ip": "203.0.113.250",
        "source_port": 61234,
        "destination_port": 4444,
        "protocol": "TCP",
        "event_type": "bulk_transfer",
        "action": "deny",
        "severity": "high",
        "bytes_sent": 50_000_000,
        "bytes_received": 100,
        "duration_ms": 95_000.0,
        "status_code": 500,
        "user": "unknown_actor",
        "host": "db-02",
        "raw_message": "Large outbound transfer",
    }


def test_end_to_end_ingestion_to_isolation_forest_detection() -> None:
    raw_logs = _build_synthetic_baseline_records(30) + [_build_synthetic_outlier_record()]
    ingested = LogIngestionPipeline().ingest_records(raw_logs)

    config = IsolationForestConfig(
        n_estimators=100,
        contamination=0.05,
        random_state=42,
    )
    detector = IsolationForestDetector(config=config)
    result = detector.fit_predict(ingested)

    # Original columns are preserved verbatim alongside the 5 detection columns.
    assert tuple(result.dataframe.columns) == CANONICAL_COLUMNS + DETECTION_COLUMNS
    assert len(result.records) == 31
    assert result.summary.total_records == 31
    assert result.summary.anomaly_count + result.summary.normal_count == 31
    assert set(result.dataframe["anomaly_prediction"].unique()).issubset({-1, 1})

    # Original severity column from ingestion must not be overwritten.
    outlier_row = result.dataframe.loc[result.dataframe["event_id"] == "anom-001"].iloc[0]
    assert outlier_row["severity"] == "high"
    assert outlier_row["bytes_sent"] == 50_000_000
    assert outlier_row["anomaly_prediction"] == -1
    assert bool(outlier_row["is_anomaly"]) is True
    assert outlier_row["decision_score"] < 0.0
    assert outlier_row["anomaly_severity"] in {"low", "medium", "high", "critical"}

    # Statistical outlier score should exceed the baseline mean anomaly score.
    baseline_scores = result.dataframe.loc[
        result.dataframe["event_id"] != "anom-001", "anomaly_score"
    ]
    assert outlier_row["anomaly_score"] > float(baseline_scores.mean())

    # Normal rows have anomaly_severity == "normal" and decision_score >= 0.
    normal_rows = result.dataframe.loc[result.dataframe["anomaly_prediction"] == 1]
    assert (normal_rows["is_anomaly"] == False).all()  # noqa: E712
    assert (normal_rows["decision_score"] >= 0.0).all()
    assert (normal_rows["anomaly_severity"] == "normal").all()


def test_accepts_list_of_security_log_records_and_unseen_categories() -> None:
    ingested = LogIngestionPipeline().ingest_records(_build_synthetic_baseline_records(24))
    detector = IsolationForestDetector(
        IsolationForestConfig(contamination=0.05, random_state=7)
    )
    detector.fit(ingested.records)

    unseen_batch = LogIngestionPipeline().ingest_records(
        [
            {
                "timestamp": "2026-05-10T11:00:00Z",
                "source_ip": "192.0.2.88",
                "protocol": "CUSTOM_PROTO",
                "event_type": "unseen_telemetry_event",
                "action": "quarantine",
                "severity": "medium",
            }
        ]
    )
    scored = detector.predict(unseen_batch.dataframe)
    assert scored.summary.total_records == 1
    assert scored.dataframe.iloc[0]["protocol"] == "CUSTOM_PROTO"
    assert int(scored.dataframe.iloc[0]["anomaly_prediction"]) in (-1, 1)


def test_missing_values_handled_safely_without_failure() -> None:
    baseline = LogIngestionPipeline().ingest_records(_build_synthetic_baseline_records(20)).dataframe
    detector = IsolationForestDetector().fit(baseline)

    df_with_missing = pd.DataFrame(
        [
            {
                "event_id": "miss-001",
                "timestamp": "2026-05-10T12:00:00Z",
                "source_ip": "192.0.2.10",
                "destination_ip": None,
                "source_port": pd.NA,
                "destination_port": pd.NA,
                "protocol": None,
                "event_type": "network_connection",
                "action": None,
                "severity": None,
                "bytes_sent": np.nan,
                "bytes_received": None,
                "duration_ms": np.nan,
                "status_code": pd.NA,
                "user": None,
                "host": None,
                "raw_message": None,
            }
        ]
    )

    result = detector.predict(df_with_missing)
    assert result.summary.total_records == 1
    assert np.isfinite(result.dataframe.iloc[0]["anomaly_score"])
    assert np.isfinite(result.dataframe.iloc[0]["decision_score"])
    assert result.dataframe.iloc[0]["event_id"] == "miss-001"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda df: df.drop(columns=["source_ip"]),
        lambda df: df.assign(source_ip="not-an-ip"),
        lambda df: df.assign(timestamp="invalid-ts"),
        lambda df: df.assign(event_type=""),
        lambda df: df.assign(bytes_sent=-5),
        lambda df: df.assign(duration_ms=-1.0),
        lambda df: df.assign(destination_port=70000),
        lambda df: df.assign(source_port="not-a-port"),
    ],
)
def test_invalid_records_raise_clear_validation_error(mutator) -> None:
    baseline = LogIngestionPipeline().ingest_records(_build_synthetic_baseline_records(12)).dataframe
    detector = IsolationForestDetector().fit(baseline)

    invalid_df = mutator(baseline.iloc[[0]].copy())
    with pytest.raises(InvalidDetectionInputError):
        detector.predict(invalid_df)


def test_empty_dataset_behavior() -> None:
    baseline = LogIngestionPipeline().ingest_records(_build_synthetic_baseline_records(12)).dataframe
    empty_df = baseline.iloc[0:0].copy()

    detector = IsolationForestDetector()
    with pytest.raises(InvalidDetectionInputError):
        detector.fit(empty_df)

    detector.fit(baseline)
    empty_result = detector.predict(empty_df)

    assert empty_result.dataframe.empty
    assert tuple(empty_result.dataframe.columns) == CANONICAL_COLUMNS + DETECTION_COLUMNS
    assert empty_result.records == []
    assert empty_result.summary.total_records == 0
    assert empty_result.summary.anomaly_count == 0
    assert empty_result.summary.normal_count == 0
    assert empty_result.summary.anomaly_rate == 0.0
    assert empty_result.summary.min_anomaly_score is None
    assert empty_result.summary.max_anomaly_score is None
    assert empty_result.summary.mean_anomaly_score is None


def test_reproducibility_with_random_state() -> None:
    logs = LogIngestionPipeline().ingest_records(
        _build_synthetic_baseline_records(25) + [_build_synthetic_outlier_record()]
    ).dataframe

    cfg1 = IsolationForestConfig(n_estimators=75, contamination=0.05, random_state=123)
    cfg2 = IsolationForestConfig(n_estimators=75, contamination=0.05, random_state=123)

    res1 = IsolationForestDetector(cfg1).fit_predict(logs)
    res2 = IsolationForestDetector(cfg2).fit_predict(logs)

    np.testing.assert_array_equal(
        res1.dataframe["anomaly_prediction"].to_numpy(),
        res2.dataframe["anomaly_prediction"].to_numpy(),
    )
    np.testing.assert_allclose(
        res1.dataframe["anomaly_score"].to_numpy(),
        res2.dataframe["anomaly_score"].to_numpy(),
    )
    np.testing.assert_allclose(
        res1.dataframe["decision_score"].to_numpy(),
        res2.dataframe["decision_score"].to_numpy(),
    )
    assert (
        res1.dataframe["anomaly_severity"].tolist()
        == res2.dataframe["anomaly_severity"].tolist()
    )


def test_configurable_thresholds_and_model_persistence(tmp_path: Path) -> None:
    logs = LogIngestionPipeline().ingest_records(
        _build_synthetic_baseline_records(25) + [_build_synthetic_outlier_record()]
    ).dataframe

    strict_thresholds = SeverityThresholds(medium=0.45, high=0.50, critical=0.55)
    config = IsolationForestConfig(
        n_estimators=50,
        contamination=0.1,
        random_state=42,
        severity_thresholds=strict_thresholds,
    )
    detector = IsolationForestDetector(config).fit(logs)
    original_res = detector.predict(logs)

    outlier_sev = original_res.dataframe.loc[
        original_res.dataframe["event_id"] == "anom-001", "anomaly_severity"
    ].iloc[0]
    assert outlier_sev in {"high", "critical"}

    model_path = detector.save(tmp_path / "isolation_forest.joblib")
    loaded = IsolationForestDetector.load(model_path)
    loaded_res = loaded.predict(logs)

    np.testing.assert_array_equal(
        original_res.dataframe["anomaly_prediction"].to_numpy(),
        loaded_res.dataframe["anomaly_prediction"].to_numpy(),
    )
    np.testing.assert_allclose(
        original_res.dataframe["anomaly_score"].to_numpy(),
        loaded_res.dataframe["anomaly_score"].to_numpy(),
    )


def test_configuration_and_lifecycle_errors() -> None:
    with pytest.raises(ModelConfigurationError):
        IsolationForestConfig(contamination=0.8)

    with pytest.raises(ModelConfigurationError):
        IsolationForestConfig(n_estimators=0)

    with pytest.raises(ModelConfigurationError):
        SeverityThresholds(medium=0.7, high=0.6, critical=0.8)

    unfitted = IsolationForestDetector()
    baseline = LogIngestionPipeline().ingest_records(_build_synthetic_baseline_records(5)).dataframe

    with pytest.raises(ModelNotFittedError):
        unfitted.predict(baseline)

    with pytest.raises(ModelNotFittedError):
        unfitted.save("models/unfitted.joblib")
