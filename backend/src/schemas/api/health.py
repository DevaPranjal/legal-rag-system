"""Pydantic models for health check API responses."""

from typing import Dict, Optional

from pydantic import BaseModel, Field


class ServiceStatus(BaseModel):
    """Individual service status."""

    healthy: bool = Field(..., description="Whether the service is healthy")
    message: Optional[str] = Field(None, description="Status message", examples=["Connected successfully"])


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str = Field(..., description="Overall health status", examples=["healthy"])
    version: str = Field(..., description="Application version", examples=["0.1.0"])
    environment: str = Field(..., description="Deployment environment", examples=["development"])
    service_name: str = Field(..., description="Service identifier", examples=["legal-rag-api"])
    services: Optional[Dict[str, ServiceStatus]] = Field(None, description="Individual service statuses")

    class Config:
        """Pydantic configuration."""

        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "0.1.0",
                "environment": "development",
                "service_name": "legal-rag-api",
                "services": {
                    "postgresql": {"healthy": True, "message": "Connected successfully"},
                    "opensearch": {"healthy": True, "message": "Cluster green"},
                    "ollama": {"healthy": True, "message": "Model loaded"},
                    "redis": {"healthy": True, "message": "Connected"},
                },
            }
        }
