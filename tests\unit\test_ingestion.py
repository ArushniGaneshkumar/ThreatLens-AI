"""Unit tests for ThreatLens AI Phase 2 data ingestion and preprocessing."""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion import (
    CANONICAL_COLUMNS,
    LogIngestionPipeline,
    LogParseError,
    LogValidationError,
    UnsupportedFormatError,
    ingest_csv,
    ingest_json,
    ingest_logs,
    normalize_timestamp,
)


def _synthetic_csv_payload() -> str:
    return (
        "event_id,ts,src_ip,dst_ip,sport,dport,proto,event,outcome,level,bytes_out,bytes_in,duration,status_code,username,hostname,msg\n"
        "evt-001,2026-01-15T10:30:00Z,192.0.2.10,198.51.100.20,54321,443,https,network_connection,allow,info,1200,4800,42.5,200,alice,web-01,TLS session established\n"
        "evt-002,2026-01-15T16:00:00+05:30,203.0.113.5,198.51.100.20,49152,22,ssh,Auth Failure,deny,warn,256,0,120.0,401,admin,bastion-01,Failed SSH login\n"
    )


def test_ingest_csv_from_file_and_stream(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic_logs.csv"
    csv_path.write_text(_synthetic_csv_payload(), encoding="utf-8")

    file_result = ingest_logs(csv_path)
    stream_result = ingest_csv(io.StringIO(_synthetic_csv_payload()))

    for result in (file_result, stream_result):
        assert result.summary.source_format == "csv"
        assert result.summary.total_records == 2
        assert result.summary.valid_records == 2
        assert result.summary.invalid_records == 0
        assert tuple(result.dataframe.columns) == CANONICAL_COLUMNS
        assert len(result.records) == 2

        row0 = result.dataframe.iloc[0]
        assert row0["event_id"] == "evt-001"
        assert row0["source_ip"] == "192.0.2.10"
        assert row0["destination_ip"] == "198.51.100.20"
        assert row0["protocol"] == "HTTPS"
        assert row0["event_type"] == "network_connection"
        assert row0["severity"] == "info"
        assert row0["timestamp"] == pd.Timestamp("2026-01-15T10:30:00Z")

        # +05:30 converted to UTC equals 10:30:00Z; "warn" maps to "medium".
        row1 = result.dataframe.iloc[1]
        assert row1["timestamp"] == pd.Timestamp("2026-01-15T10:30:00Z")
        assert row1["event_type"] == "auth_failure"
        assert row1["severity"] == "medium"
        assert row1["protocol"] == "SSH"


def test_ingest_json_variants(tmp_path: Path) -> None:
    records = [
        {
            "timestamp": "2026-02-01T08:00:00Z",
            "source_ip": "192.0.2.44",
            "destination_ip": "2001:db8::10",
            "destination_port": 53,
            "protocol": "dns",
            "event_type": "DNS Query",
            "action": "allow",
            "severity": "low",
            "bytes_sent": 128,
            "bytes_received": 512,
        },
        {
            "ts": 1769932800000,  # 2026-02-01T08:00:00Z in epoch milliseconds
            "src_ip": "203.0.113.99",
            "event": "port_scan",
            "outcome": "block",
            "level": "crit",
        },
    ]

    # JSON array file
    array_path = tmp_path / "synthetic.json"
    array_path.write_text(json.dumps(records), encoding="utf-8")
    array_res = ingest_logs(array_path)
    assert array_res.summary.valid_records == 2
    assert array_res.dataframe.iloc[0]["destination_ip"] == "2001:db8::10"
    assert array_res.dataframe.iloc[1]["severity"] == "critical"

    # Wrapper dict payload
    wrapper_res = ingest_json(json.dumps({"events": records}))
    assert wrapper_res.summary.valid_records == 2

    # Single JSON object payload
    single_res = ingest_json(json.dumps(records[0]))
    assert single_res.summary.valid_records == 1

    # NDJSON file
    ndjson_path = tmp_path / "synthetic.ndjson"
    ndjson_path.write_text("\n".join(json.dumps(item) for item in records), encoding="utf-8")
    ndjson_res = ingest_logs(ndjson_path)
    assert ndjson_res.summary.valid_records == 2
    assert ndjson_res.dataframe.iloc[1]["timestamp"] == pd.Timestamp("2026-02-01T08:00:00Z")


def test_missing_value_handling_and_imputation() -> None:
    csv_with_missing = (
        "timestamp,source_ip,destination_ip,source_port,destination_port,protocol,event_type,action,severity,bytes_sent,bytes_received,duration_ms,status_code,user,host,raw_message\n"
        "2026-03-10 12:00:00,192.0.2.77,N/A,,null, ,firewall_block,nil,-,nan,NULL,,none, ,-, \n"
    )
    result = ingest_csv(csv_with_missing)

    assert result.summary.valid_records == 1
    assert result.summary.invalid_records == 0

    row = result.dataframe.iloc[0]
    assert row["event_id"].startswith("evt_")
    assert row["destination_ip"] is None
    assert pd.isna(row["source_port"])
    assert pd.isna(row["destination_port"])
    assert pd.isna(row["status_code"])
    assert row["protocol"] == "UNKNOWN"
    assert row["action"] == "unknown"
    assert row["severity"] == "unknown"
    assert row["bytes_sent"] == 0
    assert row["bytes_received"] == 0
    assert row["duration_ms"] == 0.0
    assert row["user"] is None
    assert row["host"] is None
    assert row["raw_message"] is None

    assert result.summary.imputed_counts == {
        "protocol": 1,
        "action": 1,
        "severity": 1,
        "bytes_sent": 1,
        "bytes_received": 1,
        "duration_ms": 1,
        "event_id": 1,
    }


def test_timestamp_normalization_variants() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))

    assert normalize_timestamp("2026-04-01T12:00:00Z") == datetime(
        2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc
    )
    assert normalize_timestamp("2026-04-01T17:30:00+05:30") == datetime(
        2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc
    )
    assert normalize_timestamp("2026-04-01 17:30:00", default_tz=ist) == datetime(
        2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc
    )
    assert normalize_timestamp(1775044800) == datetime(
        2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc
    )
    assert normalize_timestamp("1775044800000") == datetime(
        2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc
    )


def test_validation_quarantine_and_strict_mode() -> None:
    mixed_records = [
        {
            "timestamp": "2026-05-01T00:00:00Z",
            "source_ip": "192.0.2.15",
            "event_type": "http_request",
            "destination_port": 8080,
        },
        {
            "timestamp": "not-a-timestamp",
            "source_ip": "192.0.2.16",
            "event_type": "http_request",
        },
        {
            "timestamp": "2026-05-01T00:01:00Z",
            "source_ip": "999.999.1.1",
            "event_type": "http_request",
        },
        {
            "timestamp": "2026-05-01T00:02:00Z",
            "source_ip": "192.0.2.18",
            "event_type": "http_request",
            "destination_port": 70000,
        },
        {
            "timestamp": "2026-05-01T00:03:00Z",
            "source_ip": "192.0.2.19",
            "event_type": "http_request",
            "bytes_sent": -10,
        },
        {
            "timestamp": "2026-05-01T00:04:00Z",
            "source_ip": "192.0.2.20",
            "event_type": "",
        },
    ]

    resilient = LogIngestionPipeline(strict=False).ingest_records(mixed_records)
    assert resilient.summary.total_records == 6
    assert resilient.summary.valid_records == 1
    assert resilient.summary.invalid_records == 5
    assert [err.row_index for err in resilient.errors] == [1, 2, 3, 4, 5]

    with pytest.raises(LogValidationError):
        LogIngestionPipeline(strict=True).ingest_records(mixed_records)


def test_empty_batch_and_error_cases(tmp_path: Path) -> None:
    empty_json_res = ingest_json("[]")
    assert empty_json_res.summary.total_records == 0
    assert empty_json_res.dataframe.empty
    assert tuple(empty_json_res.dataframe.columns) == CANONICAL_COLUMNS
    assert empty_json_res.dataframe["bytes_sent"].dtype == "int64"
    assert empty_json_res.dataframe["duration_ms"].dtype == "float64"

    with pytest.raises(LogParseError):
        ingest_csv("   ")

    with pytest.raises(LogParseError):
        ingest_json("{invalid json")

    with pytest.raises(LogParseError):
        ingest_logs(tmp_path / "does_not_exist.csv")

    bad_ext = tmp_path / "logs.yaml"
    bad_ext.write_text("key: value", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        ingest_logs(bad_ext)


def test_bytes_bom_streams_and_alias_precedence() -> None:
    bom_csv = (
        "\ufefftimestamp,ts,source_ip,src_ip,event_type,event\n"
        "2026-06-01T00:00:00Z,2020-01-01T00:00:00Z,192.0.2.50,198.51.100.50,dns_query,other_event\n"
    ).encode("utf-8")

    bytes_res = ingest_csv(bom_csv)
    stream_res = ingest_csv(io.BytesIO(bom_csv))
    for res in (bytes_res, stream_res):
        assert res.summary.valid_records == 1
        row = res.dataframe.iloc[0]
        assert row["timestamp"] == pd.Timestamp("2026-06-01T00:00:00Z")
        assert row["source_ip"] == "192.0.2.50"
        assert row["event_type"] == "dns_query"

    empty_res = ingest_json("[]")
    assert empty_res.dataframe["timestamp"].dtype == bytes_res.dataframe["timestamp"].dtype

    ragged_csv = "timestamp,source_ip,event_type\n2026-06-01T00:00:00Z,192.0.2.1,login,extra_col\n"
    with pytest.raises(LogParseError):
        ingest_csv(ragged_csv)
