"""API endpoints for health checks and monitoring."""

from fastapi import APIRouter
from typing import Dict, Any
import time
import psutil
import os

from schemas.chat_schemas import HealthResponse
from vector_store.qdrant_client import QdrantVectorStore
from config import settings


router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Basic health check endpoint."""
    return HealthResponse(
        status="healthy",
        version=settings.app_version
    )


@router.get("/health/extended")
async def extended_health_check() -> Dict[str, Any]:
    """Extended health check with system and service status."""
    # Check if we can connect to Qdrant
    try:
        vector_store = QdrantVectorStore()
        collection_info = vector_store.get_collection_info()
        qdrant_status = "available"
        qdrant_info = collection_info
    except Exception as e:
        qdrant_status = "unavailable"
        qdrant_info = {"error": str(e)}

    # System information
    system_info = {
        "cpu_percent": psutil.cpu_percent(interval=1),
        "memory_percent": psutil.virtual_memory().percent,
        "disk_usage_percent": psutil.disk_usage("/").percent if os.name != "nt" else psutil.disk_usage(".").percent,
        "uptime_seconds": time.time() - getattr(extended_health_check, '_start_time', time.time())
    }

    # Set start time if not already set
    if not hasattr(extended_health_check, '_start_time'):
        extended_health_check._start_time = time.time()

    return {
        "status": "healthy",
        "version": settings.app_version,
        "timestamp": time.time(),
        "services": {
            "qdrant": qdrant_status
        },
        "details": {
            "qdrant": qdrant_info
        },
        "system": system_info
    }


@router.get("/health/readiness")
async def readiness_check() -> Dict[str, str]:
    """Readiness check to determine if the service is ready to accept traffic."""
    # Check if we can connect to Qdrant
    try:
        vector_store = QdrantVectorStore()
        # Try to get collection info as a basic connectivity test
        vector_store.get_collection_info()
        qdrant_ready = True
    except Exception:
        qdrant_ready = False

    if qdrant_ready:
        return {"status": "ready"}
    else:
        return {"status": "not_ready"}, 503