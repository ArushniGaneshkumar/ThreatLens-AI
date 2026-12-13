"""Application service layer orchestrating Phase 2, Phase 3, and Phase 4 pipelines."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.core.config import AppSettings
from src.ingestion import IngestionResult, LogIngestionPipeline
from src.llm import (
    AnomalousEventContext,
    BatchExplanationResult,
    GroqLLMClient,
    LLMConfigurationError,
    ThreatExplainer,
    build_deterministic_fallback,
)
from src.ml import (
    AnomalyDetectionResult,
    InvalidDetectionInputError,
    IsolationForestConfig,
    IsolationForestDetector,
)


@dataclass
class EndToEndPipelineResult:
    """Combined outputs from Phase 2 ingestion, Phase 3 detection, and Phase 4 explanation."""

    ingestion: IngestionResult
    detection: AnomalyDetectionResult
    explanations: BatchExplanationResult


class ThreatAnalysisService:
    """Coordinates log ingestion, Isolation Forest detection, and Groq explanations."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        llm_client_provider: Callable[[], GroqLLMClient | None] | None = None,
    ) -> None:
        self.settings = settings
        self._llm_client_provider = llm_client_provider

    def _resolve_llm_client(self) -> GroqLLMClient | None:
        if self._llm_client_provider is not None:
            return self._llm_client_provider()
        if not (self.settings.is_groq_configured and self.settings.is_groq_model_configured):
            return None
        return GroqLLMClient(self.settings.to_groq_config())

    def ingest_csv_bytes(
        self,
        payload: bytes,
        *,
        strict: bool = False,
    ) -> IngestionResult:
        """Ingest and validate raw CSV bytes using Phase 2 pipeline."""
        pipeline = LogIngestionPipeline(strict=strict)
        return pipeline.ingest_csv(payload)

    def ingest_json_bytes(
        self,
        payload: bytes,
        *,
        strict: bool = False,
    ) -> IngestionResult:
        """Ingest and validate raw JSON/NDJSON bytes using Phase 2 pipeline."""
        pipeline = LogIngestionPipeline(strict=strict)
        return pipeline.ingest_json(payload)

    def ingest_json_records(
        self,
        records: list[dict[str, Any]],
        *,
        strict: bool = False,
    ) -> IngestionResult:
        """Ingest and validate a list of raw JSON log dictionaries using Phase 2 pipeline."""
        pipeline = LogIngestionPipeline(strict=strict)
        return pipeline.ingest_records(records, source_format="json")

    def detect_anomalies(
        self,
        records: list[dict[str, Any]],
        *,
        strict_ingestion: bool = False,
        detector_config: IsolationForestConfig | None = None,
    ) -> tuple[IngestionResult, AnomalyDetectionResult]:
        """Ingest raw/canonical records and run Phase 3 Isolation Forest detection."""
        ingestion = self.ingest_json_records(records, strict=strict_ingestion)
        if ingestion.dataframe.empty:
            raise InvalidDetectionInputError(
                "No valid log records remained after ingestion for anomaly detection."
            )
        config = detector_config or IsolationForestConfig(
            contamination=self.settings.isolation_forest_contamination,
            random_state=self.settings.random_state,
        )
        detector = IsolationForestDetector(config=config)
        detection = detector.fit_predict(ingestion)
        return ingestion, detection

    def _explain_with_fallback_when_unconfigured(
        self,
        contexts: list[AnomalousEventContext],
        *,
        only_anomalies: bool,
        max_events: int,
    ) -> BatchExplanationResult:
        total_anomalies = sum(1 for item in contexts if item.is_anomaly)
        selected = [item for item in contexts if item.is_anomaly] if only_anomalies else list(contexts)
        if not selected:
            return BatchExplanationResult(total_anomalies=total_anomalies)

        selected.sort(key=lambda item: (-item.anomaly_score, item.event_id))
        selected = selected[:max_events]
        explanations = [
            build_deterministic_fallback(
                item,
                failure_reason="Groq LLM client is not configured",
            )
            for item in selected
        ]
        return BatchExplanationResult(
            explanations=explanations,
            errors=[],
            total_anomalies=total_anomalies,
            explained_count=len(explanations),
            llm_count=0,
            fallback_count=len(explanations),
            failed_count=0,
        )

    def explain_events(
        self,
        events: list[AnomalousEventContext],
        *,
        only_anomalies: bool = True,
        max_events: int = 20,
        fallback_on_error: bool = False,
    ) -> BatchExplanationResult:
        """Generate Phase 4 explanations for already-detected event contexts."""
        client = self._resolve_llm_client()
        if client is None:
            if not fallback_on_error:
                raise LLMConfigurationError(
                    "Groq LLM is not configured. Provide GROQ_API_KEY and GROQ_MODEL "
                    "or enable fallback_on_error=true."
                )
            return self._explain_with_fallback_when_unconfigured(
                events,
                only_anomalies=only_anomalies,
                max_events=max_events,
            )

        explainer = ThreatExplainer(
            client,
            fallback_on_error=fallback_on_error,
            max_events_per_batch=max_events,
        )
        df = pd.DataFrame([event.model_dump() for event in events])
        return explainer.explain_detections(
            df,
            only_anomalies=only_anomalies,
            max_events=max_events,
        )

    def explain_detection_result(
        self,
        detection: AnomalyDetectionResult,
        *,
        only_anomalies: bool = True,
        max_events: int = 20,
        fallback_on_error: bool = False,
    ) -> BatchExplanationResult:
        """Explain anomalies directly from a Phase 3 AnomalyDetectionResult."""
        if detection.summary.anomaly_count == 0 and only_anomalies:
            return BatchExplanationResult(total_anomalies=0)

        client = self._resolve_llm_client()
        if client is None:
            if not fallback_on_error:
                raise LLMConfigurationError(
                    "Groq LLM is not configured. Provide GROQ_API_KEY and GROQ_MODEL "
                    "or enable fallback_on_error=true."
                )
            contexts = [
                AnomalousEventContext.model_validate(row) for row in detection.records
            ]
            return self._explain_with_fallback_when_unconfigured(
                contexts,
                only_anomalies=only_anomalies,
                max_events=max_events,
            )

        explainer = ThreatExplainer(
            client,
            fallback_on_error=fallback_on_error,
            max_events_per_batch=max_events,
        )
        return explainer.explain_detections(
            detection,
            only_anomalies=only_anomalies,
            max_events=max_events,
        )

    def _detect_and_explain_ingested(
        self,
        ingestion: IngestionResult,
        *,
        detector_config: IsolationForestConfig | None,
        only_anomalies: bool,
        max_events: int,
        fallback_on_error: bool,
    ) -> EndToEndPipelineResult:
        if ingestion.dataframe.empty:
            raise InvalidDetectionInputError(
                "No valid log records remained after ingestion for anomaly detection."
            )
        config = detector_config or IsolationForestConfig(
            contamination=self.settings.isolation_forest_contamination,
            random_state=self.settings.random_state,
        )
        detection = IsolationForestDetector(config=config).fit_predict(ingestion)
        explanations = self.explain_detection_result(
            detection,
            only_anomalies=only_anomalies,
            max_events=max_events,
            fallback_on_error=fallback_on_error,
        )
        return EndToEndPipelineResult(
            ingestion=ingestion,
            detection=detection,
            explanations=explanations,
        )

    def analyze_records_end_to_end(
        self,
        records: list[dict[str, Any]],
        *,
        strict_ingestion: bool = False,
        detector_config: IsolationForestConfig | None = None,
        only_anomalies: bool = True,
        max_events: int = 20,
        fallback_on_error: bool = False,
    ) -> EndToEndPipelineResult:
        """Run Phase 2 -> Phase 3 -> Phase 4 on JSON log records."""
        ingestion = self.ingest_json_records(records, strict=strict_ingestion)
        return self._detect_and_explain_ingested(
            ingestion,
            detector_config=detector_config,
            only_anomalies=only_anomalies,
            max_events=max_events,
            fallback_on_error=fallback_on_error,
        )

    def analyze_upload_end_to_end(
        self,
        payload: bytes,
        *,
        file_format: str,
        strict_ingestion: bool = False,
        detector_config: IsolationForestConfig | None = None,
        only_anomalies: bool = True,
        max_events: int = 20,
        fallback_on_error: bool = False,
    ) -> EndToEndPipelineResult:
        """Run Phase 2 -> Phase 3 -> Phase 4 on uploaded CSV or JSON bytes."""
        ingestion = (
            self.ingest_csv_bytes(payload, strict=strict_ingestion)
            if file_format == "csv"
            else self.ingest_json_bytes(payload, strict=strict_ingestion)
        )
        return self._detect_and_explain_ingested(
            ingestion,
            detector_config=detector_config,
            only_anomalies=only_anomalies,
            max_events=max_events,
            fallback_on_error=fallback_on_error,
        )
