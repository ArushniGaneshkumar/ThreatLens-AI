"""Groq LLM-powered threat explanation engine and deterministic fallback builder.

Limitations of LLM-Generated Threat Explanations
------------------------------------------------
- **No ground-truth verification**: Explanations synthesize hypotheses from
  single-event telemetry and Isolation Forest statistical scores. An anomalous score
  does not confirm malicious activity or compromise.
- **Context boundary**: Without multi-event correlation, asset inventory, or threat
  intelligence feeds, the LLM relies strictly on fields present in each log record.
- **Non-determinism & fallback transparency**: LLM phrasing can vary across runs
  and model versions. When ``fallback_on_error=True`` and Groq is unreachable or
  returns malformed output, a deterministic template explanation is produced and
  explicitly tagged with ``source="fallback"`` and ``is_llm_generated=False``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

import pandas as pd
from pydantic import ValidationError

from src.llm.client import GroqLLMClient
from src.llm.exceptions import (
    LLMClientError,
    LLMConfigurationError,
    LLMResponseParseError,
    ThreatExplanationError,
)
from src.llm.models import (
    AnomalousEventContext,
    BatchExplanationResult,
    ExplanationErrorRecord,
    LLMThreatAnalysisPayload,
    ThreatExplanation,
)
from src.llm.prompts import SYSTEM_PROMPT, build_event_user_prompt
from src.ml.detector import DETECTION_COLUMNS, AnomalyDetectionResult

_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_REQUIRED_DETECTION_COLUMNS: tuple[str, ...] = (
    "event_id",
    "timestamp",
    "source_ip",
    "event_type",
) + DETECTION_COLUMNS


def parse_llm_json_response(raw_text: str) -> LLMThreatAnalysisPayload:
    """Parse and Pydantic-validate the JSON payload returned by Groq."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMResponseParseError("LLM response text was empty.")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_PATTERN.sub("", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMResponseParseError(
            f"LLM response was not valid JSON: {exc.msg}"
        ) from exc

    if not isinstance(parsed, dict):
        raise LLMResponseParseError(
            f"LLM response JSON must be an object, got {type(parsed).__name__}."
        )

    try:
        return LLMThreatAnalysisPayload.model_validate(parsed)
    except ValidationError as exc:
        raise LLMResponseParseError(
            f"LLM JSON response failed schema validation: {exc}"
        ) from exc


def build_deterministic_fallback(
    context: AnomalousEventContext,
    *,
    failure_reason: str,
) -> ThreatExplanation:
    """Create a strictly grounded non-LLM fallback explanation when Groq fails."""
    dest_desc = context.destination_ip or "unspecified destination"
    if context.destination_port is not None:
        dest_desc = f"{dest_desc}:{context.destination_port}"

    risk_map = {
        "normal": "informational",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "critical": "critical",
    }
    risk_assessment = risk_map.get(context.anomaly_severity.lower(), "medium")

    blocked_actions = {"deny", "block", "drop", "reject"}
    is_blocked = context.action.lower() in blocked_actions
    activity_qualifier = "attempted/blocked " if is_blocked else ""

    summary = (
        f"Deterministic fallback summary: {activity_qualifier}event '{context.event_id}' "
        f"({context.event_type}) from {context.source_ip} to {dest_desc} over {context.protocol} "
        f"(action={context.action}) received an Isolation Forest anomaly score of "
        f"{context.anomaly_score:.4f} ({context.anomaly_severity})."
    )

    key_indicators = [
        f"Isolation Forest anomaly_score={context.anomaly_score:.4f} (decision_score={context.decision_score:.4f})",
        f"event_type={context.event_type}, protocol={context.protocol}, action={context.action}",
        f"bytes_sent={context.bytes_sent}, bytes_received={context.bytes_received}, duration_ms={context.duration_ms}",
    ]
    if context.destination_port is not None:
        key_indicators.append(f"destination_port={context.destination_port}")

    recommended_actions = [
        f"Review surrounding activity for source IP {context.source_ip} around {context.timestamp.isoformat()}.",
        "Verify whether the observed protocol, port, and byte volume match expected baseline behavior.",
        "Escalate or close after corroborating with host, authentication, or firewall telemetry.",
    ]

    return ThreatExplanation(
        event_id=context.event_id,
        summary=summary,
        potential_threat_type=f"Statistical Anomaly in {context.event_type} (Fallback)",
        risk_assessment=risk_assessment,  # type: ignore[arg-type]
        key_indicators=key_indicators,
        recommended_actions=recommended_actions,
        confidence_note=(
            f"Deterministic fallback generated without Groq LLM ({failure_reason}). "
            "Statistical anomaly scores alone do not confirm compromise; analyst review required."
        ),
        source="fallback",
        is_llm_generated=False,
        model_name=None,
    )


class ThreatExplainer:
    """Orchestrates grounded Groq LLM explanations for Isolation Forest anomalies."""

    def __init__(
        self,
        client: GroqLLMClient,
        *,
        fallback_on_error: bool = False,
        max_events_per_batch: int | None = None,
    ) -> None:
        if max_events_per_batch is not None and (
            isinstance(max_events_per_batch, bool)
            or not isinstance(max_events_per_batch, int)
            or max_events_per_batch < 1
        ):
            raise LLMConfigurationError("max_events_per_batch must be a positive integer.")

        self.client = client
        self.fallback_on_error = fallback_on_error
        self._max_events_per_batch = (
            max_events_per_batch
            if max_events_per_batch is not None
            else client.config.max_events_per_batch
        )

    def _to_context(self, event: AnomalousEventContext | Mapping[str, Any]) -> AnomalousEventContext:
        if isinstance(event, AnomalousEventContext):
            return event
        if not isinstance(event, Mapping):
            raise ThreatExplanationError(
                f"Expected AnomalousEventContext or mapping, got {type(event).__name__}."
            )
        try:
            return AnomalousEventContext.model_validate(dict(event))
        except ValidationError as exc:
            raise ThreatExplanationError(
                f"Event telemetry failed schema validation before explanation: {exc}"
            ) from exc

    def explain_event(
        self,
        event: AnomalousEventContext | Mapping[str, Any],
    ) -> ThreatExplanation:
        """Generate a validated threat explanation for a single anomalous event."""
        context = self._to_context(event)
        user_prompt = build_event_user_prompt(context)

        try:
            raw_response = self.client.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            payload = parse_llm_json_response(raw_response)
            return ThreatExplanation(
                event_id=context.event_id,
                summary=payload.summary,
                potential_threat_type=payload.potential_threat_type,
                risk_assessment=payload.risk_assessment,
                key_indicators=payload.key_indicators,
                recommended_actions=payload.recommended_actions,
                confidence_note=payload.confidence_note,
                source="groq",
                is_llm_generated=True,
                model_name=self.client.config.model,
            )
        except (LLMClientError, LLMResponseParseError) as exc:
            if self.fallback_on_error:
                return build_deterministic_fallback(
                    context,
                    failure_reason=str(exc),
                )
            raise

    def explain_detections(
        self,
        detections: AnomalyDetectionResult | pd.DataFrame,
        *,
        only_anomalies: bool = True,
        max_events: int | None = None,
    ) -> BatchExplanationResult:
        """Explain detected anomalies from a Phase 3 AnomalyDetectionResult or DataFrame."""
        if isinstance(detections, AnomalyDetectionResult):
            df = detections.dataframe.copy()
        elif isinstance(detections, pd.DataFrame):
            df = detections.copy()
        else:
            raise ThreatExplanationError(
                "Expected AnomalyDetectionResult or DataFrame, "
                f"got {type(detections).__name__}."
            )

        missing_cols = [col for col in _REQUIRED_DETECTION_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ThreatExplanationError(
                f"Detection DataFrame is missing required columns: {missing_cols}"
            )

        if max_events is not None and (
            isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1
        ):
            raise LLMConfigurationError("max_events must be a positive integer.")

        if df.empty:
            return BatchExplanationResult()

        total_anomalies = int(df["is_anomaly"].astype(bool).sum())
        selected = df[df["is_anomaly"].astype(bool)].copy() if only_anomalies else df.copy()
        if selected.empty:
            return BatchExplanationResult(total_anomalies=total_anomalies)

        selected = selected.sort_values(
            by=["anomaly_score", "event_id"],
            ascending=[False, True],
            kind="mergesort",
        )
        limit = max_events if max_events is not None else self._max_events_per_batch
        selected = selected.head(limit)

        explanations: list[ThreatExplanation] = []
        errors: list[ExplanationErrorRecord] = []
        llm_count = 0
        fallback_count = 0

        for row in selected.to_dict(orient="records"):
            event_id = str(row.get("event_id", "unknown"))
            try:
                explanation = self.explain_event(row)
                explanations.append(explanation)
                if explanation.source == "groq":
                    llm_count += 1
                else:
                    fallback_count += 1
            except LLMClientError as exc:
                errors.append(
                    ExplanationErrorRecord(
                        event_id=event_id,
                        error_type=exc.error_type,
                        reason=str(exc),
                        retryable=exc.retryable,
                    )
                )
            except ThreatExplanationError as exc:
                errors.append(
                    ExplanationErrorRecord(
                        event_id=event_id,
                        error_type="validation_or_parse",
                        reason=str(exc),
                        retryable=False,
                    )
                )

        return BatchExplanationResult(
            explanations=explanations,
            errors=errors,
            total_anomalies=total_anomalies,
            explained_count=len(explanations),
            llm_count=llm_count,
            fallback_count=fallback_count,
            failed_count=len(errors),
        )
