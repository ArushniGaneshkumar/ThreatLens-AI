"""FastAPI application factory and ASGI entry point for ThreatLens AI."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.exception_handlers import register_exception_handlers
from src.api.routes import api_router
from src.core.config import AppSettings
from src.core.logging import configure_logging


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    resolved_settings = settings or AppSettings()
    secret = resolved_settings.get_groq_secret_value()
    configure_logging(
        resolved_settings.log_level,
        secrets=[secret] if secret else (),
    )

    app = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        description=(
            "AI-powered cybersecurity threat detection and incident analysis API "
            "combining log ingestion, Isolation Forest anomaly detection, and Groq LLM triage."
        ),
    )
    app.state.settings = resolved_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
