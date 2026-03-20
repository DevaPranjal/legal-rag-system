"""Health check endpoint for the Legal RAG API."""

import logging
from typing import Dict, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


class ServiceHealth(BaseModel):
    """Health status for a single service."""
    status: str
    healthy: bool
    doc_count: int | None = None


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    status: Literal["healthy", "degraded"]
    services: Dict[str, ServiceHealth]
    index_status: Dict[str, int | str | bool] | None = None


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """
    Check the health status of all core services.

    Returns connectivity status for PostgreSQL, OpenSearch, and Ollama.
    """
    results = {
        "status": "healthy",
        "services": {},
    }

    # Check PostgreSQL
    try:
        db = request.app.state.database
        pg_healthy = db.health_check()
        results["services"]["postgresql"] = {
            "status": "connected" if pg_healthy else "disconnected",
            "healthy": pg_healthy,
        }
    except Exception as e:
        results["services"]["postgresql"] = {
            "status": f"error: {str(e)}",
            "healthy": False,
        }

    # Check OpenSearch
    try:
        os_client = request.app.state.opensearch_client
        os_healthy = os_client.health_check()
        index_stats = os_client.get_index_stats()
        results["services"]["opensearch"] = {
            "status": "connected" if os_healthy else "disconnected",
            "healthy": os_healthy,
            "doc_count": index_stats.get("doc_count", 0),
        }
        results["index_status"] = index_stats
    except Exception as e:
        results["services"]["opensearch"] = {
            "status": f"error: {str(e)}",
            "healthy": False,
        }

    # Check Ollama
    try:
        ollama = request.app.state.ollama_client
        ollama_healthy = ollama.health_check()
        results["services"]["ollama"] = {
            "status": "connected" if ollama_healthy else "disconnected",
            "healthy": ollama_healthy,
        }
    except Exception as e:
        results["services"]["ollama"] = {
            "status": f"error: {str(e)}",
            "healthy": False,
        }

    # Check Redis
    try:
        cache = getattr(request.app.state, "cache_client", None)
        if cache:
            redis_healthy = cache.health_check()
            results["services"]["redis"] = {
                "status": "connected" if redis_healthy else "disconnected",
                "healthy": redis_healthy,
            }
        else:
            results["services"]["redis"] = {
                "status": "not configured",
                "healthy": False,
            }
    except Exception as e:
        results["services"]["redis"] = {
            "status": f"error: {str(e)}",
            "healthy": False,
        }

    # Set overall status
    all_healthy = all(
        svc.get("healthy", False) for svc in results["services"].values()
    )
    results["status"] = "healthy" if all_healthy else "degraded"

    return results
