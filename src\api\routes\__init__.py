"""FastAPI endpoint routers."""

from fastapi import APIRouter

from src.api.routes.analysis import router as analysis_router
from src.api.routes.detection import router as detection_router
from src.api.routes.explanations import router as explanations_router
from src.api.routes.health import router as health_router
from src.api.routes.ingestion import router as ingestion_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(ingestion_router)
api_router.include_router(detection_router)
api_router.include_router(explanations_router)
api_router.include_router(analysis_router)

__all__ = ["api_router"]
