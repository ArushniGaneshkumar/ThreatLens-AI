"""Integration tests for ThreatLens AI Phase 5 FastAPI backend."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
from fastapi.testclient import TestClient

from src.api.dependencies import get_llm_client
from src.api.main import create_app
from src.core.config import AppSettings
from src.llm import GroqConfig, GroqLLMClient


def _synthetic_log_batch(normal_count: int = 20) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for idx in range(normal_count):
        records.append(
            {
                "event_id": f"api-norm-{idx:03d}",
                "timestamp": f"2026-05-12T10:{idx % 60:02d}:00Z",
                "source_ip": f"192.0.2.{(idx % 8) + 10}",
                "destination_ip": "198.51.100.20",
                "source_port": 50000 + idx,
                "destination_port": 443,
                "protocol": "HTTPS",
                "event_type": "network_connection",
                "action": "allow",
                "severity": "info",
                "bytes_sent": 900 + (idx % 4) * 30,
                "bytes_received": 2500 + (idx % 4) * 40,
                "duration_ms": 20.0 + (idx % 3) * 2.5,
                "status_code": 200,
                "user": "svc_web",
                "host": "web-01",
                "raw_message": "Routine HTTPS request",
            }
        )
    records.append(
        {
            "event_id": "api-anom-001",
            "timestamp": "2026-05-12T03:15:00Z",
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
            "raw_message": "Blocked outbound transfer attempt",
        }
    )
    return records


def _synthetic_csv_bytes() -> bytes:
    header = (
        "event_id,timestamp,source_ip,destination_ip,source_port,destination_port,"
        "protocol,event_type,action,severity,bytes_sent,bytes_received,duration_ms,"
        "status_code,user,host,raw_message\n"
    )
    rows = []
    for rec in _synthetic_log_batch(16):
        rows.append(
            ",".join(
                str(rec[col])
                for col in (
                    "event_id",
                    "timestamp",
                    "source_ip",
                    "destination_ip",
                    "source_port",
                    "destination_port",
                    "protocol",
                    "event_type",
                    "action",
                    "severity",
                    "bytes_sent",
                    "bytes_received",
                    "duration_ms",
                    "status_code",
                    "user",
                    "host",
                    "raw_message",
                )
            )
        )
    return (header + "\n".join(rows) + "\n").encode("utf-8")


def _mock_groq_client(secret: str = "test-secret-do-not-leak") -> tuple[GroqLLMClient, MagicMock]:
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "summary": (
                                "Attempted and blocked outbound TCP transfer (action=deny) "
                                "requesting 50,000,000 bytes to port 4444 deviates from baseline."
                            ),
                            "potential_threat_type": "Attempted Unusual Outbound Data Transfer Indicator",
                            "risk_assessment": "high",
                            "key_indicators": [
                                "action=deny (blocked/attempted, not completed)",
                                "bytes_sent=50000000, destination_port=4444",
                            ],
                            "recommended_actions": [
                                "Inspect process and socket activity on db-02 around the event timestamp."
                            ],
                            "confidence_note": (
                                "Isolation Forest statistical anomaly indicator only; "
                                "analyst verification required."
                            ),
                        }
                    )
                )
            )
        ]
    )
    cfg = GroqConfig(api_key=secret, model="mock-groq-model")
    return GroqLLMClient(cfg, sdk_client=mock_sdk), mock_sdk


def test_health_and_readiness_without_leaking_secrets() -> None:
    unconfigured_settings = AppSettings(
        app_env="test",
        groq_api_key="your_groq_api_key_here",
        groq_model="your_groq_model_id_here",
    )
    unconfigured_client = TestClient(create_app(unconfigured_settings))

    health_res = unconfigured_client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    ready_res = unconfigured_client.get("/api/v1/health/ready")
    assert ready_res.status_code == 200
    ready_body = ready_res.json()
    assert ready_body["status"] == "degraded"
    assert ready_body["groq_configured"] is False
    assert ready_body["components"]["llm_explainer"] == "unconfigured"

    secret_val = "super-secret-groq-key-999"
    configured_settings = AppSettings(
        app_env="test",
        groq_api_key=secret_val,
        groq_model="llama-test-model",
    )
    configured_client = TestClient(create_app(configured_settings))
    ready_cfg_res = configured_client.get("/api/v1/health/ready")
    assert ready_cfg_res.status_code == 200
    assert ready_cfg_res.json()["status"] == "ready"
    assert ready_cfg_res.json()["groq_configured"] is True
    assert secret_val not in ready_cfg_res.text


def test_csv_and_json_ingestion_endpoints_and_limits() -> None:
    settings = AppSettings(
        app_env="test",
        max_upload_size_bytes=1024,
        max_json_records=2,
    )
    client = TestClient(create_app(settings))

    # Valid CSV upload (under 1024 bytes)
    small_csv = (
        "timestamp,source_ip,event_type,action\n"
        "2026-05-12T10:00:00Z,192.0.2.10,http_request,allow\n"
        "bad-ts,192.0.2.11,http_request,allow\n"
    ).encode("utf-8")

    resilient_res = client.post(
        "/api/v1/logs/ingest/csv",
        files={"file": ("logs.csv", small_csv, "text/csv")},
    )
    assert resilient_res.status_code == 200
    body = resilient_res.json()
    assert body["summary"]["total_records"] == 2
    assert body["summary"]["valid_records"] == 1
    assert body["summary"]["invalid_records"] == 1

    # Strict mode rejects invalid row with 422
    strict_res = client.post(
        "/api/v1/logs/ingest/csv?strict=true",
        files={"file": ("logs.csv", small_csv, "text/csv")},
    )
    assert strict_res.status_code == 422
    assert strict_res.json()["error_code"] == "log_validation_error"

    # Oversized upload returns 413
    oversized_csv = b"timestamp,source_ip,event_type\n" + (b"2026-05-12T10:00:00Z,192.0.2.1,login\n" * 60)
    too_large_res = client.post(
        "/api/v1/logs/ingest/csv",
        files={"file": ("big.csv", oversized_csv, "text/csv")},
    )
    assert too_large_res.status_code == 413
    assert too_large_res.json()["error_code"] == "upload_too_large"

    # Unsupported extension returns 415
    bad_ext_res = client.post(
        "/api/v1/logs/ingest/csv",
        files={"file": ("logs.yaml", b"a: 1", "text/yaml")},
    )
    assert bad_ext_res.status_code == 415

    # Empty CSV returns 400
    empty_res = client.post(
        "/api/v1/logs/ingest/csv",
        files={"file": ("empty.csv", b"   ", "text/csv")},
    )
    assert empty_res.status_code == 400

    # JSON submission valid + record limit exceeded (413)
    json_ok = client.post(
        "/api/v1/logs/ingest/json",
        json={
            "records": [
                {"timestamp": "2026-05-12T10:00:00Z", "source_ip": "192.0.2.1", "event_type": "dns_query"}
            ]
        },
    )
    assert json_ok.status_code == 200
    assert json_ok.json()["summary"]["valid_records"] == 1

    json_too_many = client.post(
        "/api/v1/logs/ingest/json",
        json={
            "records": [
                {"timestamp": "2026-05-12T10:00:00Z", "source_ip": "192.0.2.1", "event_type": "dns_query"},
                {"timestamp": "2026-05-12T10:01:00Z", "source_ip": "192.0.2.2", "event_type": "dns_query"},
                {"timestamp": "2026-05-12T10:02:00Z", "source_ip": "192.0.2.3", "event_type": "dns_query"},
            ]
        },
    )
    assert json_too_many.status_code == 413


def test_detection_analyze_endpoint() -> None:
    client = TestClient(create_app(AppSettings(app_env="test")))
    records = _synthetic_log_batch(20)

    res = client.post(
        "/api/v1/detection/analyze",
        json={
            "records": records,
            "options": {
                "contamination": 0.05,
                "n_estimators": 100,
                "random_state": 42,
                "include_normal_records": False,
            },
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ingestion_summary"]["valid_records"] == 21
    assert data["detection_summary"]["total_records"] == 21
    assert data["detection_summary"]["anomaly_count"] >= 1
    assert len(data["records"]) == data["detection_summary"]["anomaly_count"]
    assert any(row["event_id"] == "api-anom-001" for row in data["records"])

    # Invalid options fail validation with 422
    bad_opt = client.post(
        "/api/v1/detection/analyze",
        json={"records": records, "options": {"contamination": 0.9}},
    )
    assert bad_opt.status_code == 422

    # All invalid records -> 0 valid records remaining -> 400
    all_bad = client.post(
        "/api/v1/detection/analyze",
        json={"records": [{"timestamp": "bad", "source_ip": "bad", "event_type": ""}]},
    )
    assert all_bad.status_code == 400


def test_explanations_endpoint_mocked_fallback_and_error_redaction() -> None:
    sample_event = {
        "event_id": "api-anom-001",
        "timestamp": "2026-05-12T03:15:00Z",
        "source_ip": "2001:db8::99",
        "destination_ip": "203.0.113.250",
        "destination_port": 4444,
        "protocol": "TCP",
        "event_type": "bulk_transfer",
        "action": "deny",
        "severity": "high",
        "bytes_sent": 50_000_000,
        "bytes_received": 100,
        "duration_ms": 95_000.0,
        "anomaly_prediction": -1,
        "is_anomaly": True,
        "anomaly_score": 0.68,
        "decision_score": -0.14,
        "anomaly_severity": "high",
    }

    # 1. Unconfigured Groq -> 503 when fallback_on_error=False, 200 fallback when True
    app_unconfigured = create_app(
        AppSettings(app_env="test", groq_api_key=None, groq_model=None)
    )
    unconfigured_client = TestClient(app_unconfigured)

    strict_503 = unconfigured_client.post(
        "/api/v1/explanations/explain",
        json={"events": [sample_event], "options": {"fallback_on_error": False}},
    )
    assert strict_503.status_code == 503
    assert strict_503.json()["error_code"] == "llm_not_configured"

    fallback_200 = unconfigured_client.post(
        "/api/v1/explanations/explain",
        json={"events": [sample_event], "options": {"fallback_on_error": True}},
    )
    assert fallback_200.status_code == 200
    fb_body = fallback_200.json()
    assert fb_body["fallback_count"] == 1
    assert fb_body["llm_count"] == 0
    assert fb_body["explanations"][0]["source"] == "fallback"
    assert fb_body["explanations"][0]["is_llm_generated"] is False
    assert "attempted/blocked" in fb_body["explanations"][0]["summary"].lower()

    # 2. Mocked Groq dependency override -> 200 with source="groq"
    secret = "secret-token-xyz-789"
    app = create_app(AppSettings(app_env="test", groq_api_key=secret, groq_model="mock-groq-model"))
    llm_client, mock_sdk = _mock_groq_client(secret=secret)
    app.dependency_overrides[get_llm_client] = lambda: llm_client
    client = TestClient(app)

    ok_res = client.post(
        "/api/v1/explanations/explain",
        json={"events": [sample_event]},
    )
    assert ok_res.status_code == 200
    ok_body = ok_res.json()
    assert ok_body["llm_count"] == 1
    assert ok_body["fallback_count"] == 0
    assert ok_body["explanations"][0]["source"] == "groq"
    assert ok_body["explanations"][0]["is_llm_generated"] is True
    assert ok_body["explanations"][0]["model_name"] == "mock-groq-model"
    assert secret not in ok_res.text

    # 3. Groq timeout -> 504; Groq APIStatusError echoing secret -> 502 with secret scrubbed
    dummy_req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    mock_sdk.chat.completions.create.side_effect = groq.APITimeoutError(request=dummy_req)
    timeout_res = client.post("/api/v1/explanations/explain", json={"events": [sample_event]})
    assert timeout_res.status_code == 504

    mock_sdk.chat.completions.create.side_effect = groq.APIStatusError(
        f"Upstream error containing {secret}",
        response=httpx.Response(status_code=502, request=dummy_req),
        body=None,
    )
    status_err_res = client.post("/api/v1/explanations/explain", json={"events": [sample_event]})
    assert status_err_res.status_code == 502
    assert secret not in status_err_res.text
    assert "***REDACTED***" in status_err_res.text


def test_combined_end_to_end_analysis_json_and_csv_upload() -> None:
    app = create_app(AppSettings(app_env="test"))
    llm_client, mock_sdk = _mock_groq_client()
    app.dependency_overrides[get_llm_client] = lambda: llm_client
    client = TestClient(app)

    # JSON end-to-end /api/v1/analysis/run
    run_res = client.post(
        "/api/v1/analysis/run",
        json={
            "records": _synthetic_log_batch(20),
            "detection_options": {
                "contamination": 0.05,
                "random_state": 42,
                "include_normal_records": True,
            },
            "explanation_options": {
                "only_anomalies": True,
                "max_events": 5,
                "fallback_on_error": False,
            },
        },
    )
    assert run_res.status_code == 200
    run_body = run_res.json()
    assert run_body["ingestion_summary"]["valid_records"] == 21
    assert run_body["detection_summary"]["anomaly_count"] >= 1
    assert len(run_body["detections"]) == 21
    assert run_body["explanations"]["llm_count"] == run_body["detection_summary"]["anomaly_count"]
    assert run_body["explanations"]["explanations"][0]["source"] == "groq"
    assert "attempted" in run_body["explanations"]["explanations"][0]["summary"].lower()

    # CSV upload end-to-end /api/v1/analysis/upload
    mock_sdk.chat.completions.create.reset_mock()
    upload_res = client.post(
        "/api/v1/analysis/upload?contamination=0.06&include_normal_records=false",
        files={"file": ("synthetic.csv", _synthetic_csv_bytes(), "text/csv")},
    )
    assert upload_res.status_code == 200
    upload_body = upload_res.json()
    assert upload_body["ingestion_summary"]["source_format"] == "csv"
    assert upload_body["ingestion_summary"]["valid_records"] == 17
    assert len(upload_body["detections"]) == upload_body["detection_summary"]["anomaly_count"]
    assert upload_body["explanations"]["explained_count"] == upload_body["detection_summary"]["anomaly_count"]
    assert mock_sdk.chat.completions.create.call_count == upload_body["explanations"]["explained_count"]
