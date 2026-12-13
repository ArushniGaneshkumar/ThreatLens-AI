"""Groq LLM integration for incident explanation and triage assistance."""

from src.llm.client import GroqLLMClient
from src.llm.config import GroqConfig
from src.llm.exceptions import (
    LLMClientError,
    LLMConfigurationError,
    LLMResponseParseError,
    ThreatExplanationError,
)
from src.llm.explainer import (
    ThreatExplainer,
    build_deterministic_fallback,
    parse_llm_json_response,
)
from src.llm.models import (
    AnomalousEventContext,
    BatchExplanationResult,
    ExplanationErrorRecord,
    LLMThreatAnalysisPayload,
    ThreatExplanation,
)
from src.llm.prompts import (
    SYSTEM_PROMPT,
    build_event_user_prompt,
    sanitize_text_field,
    serialize_event_context,
)

__all__ = [
    "SYSTEM_PROMPT",
    "AnomalousEventContext",
    "BatchExplanationResult",
    "ExplanationErrorRecord",
    "GroqConfig",
    "GroqLLMClient",
    "LLMClientError",
    "LLMConfigurationError",
    "LLMResponseParseError",
    "LLMThreatAnalysisPayload",
    "ThreatExplainer",
    "ThreatExplanation",
    "ThreatExplanationError",
    "build_deterministic_fallback",
    "build_event_user_prompt",
    "parse_llm_json_response",
    "sanitize_text_field",
    "serialize_event_context",
]
