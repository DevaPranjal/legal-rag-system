"""Tests for the health check (ping) endpoint."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


class TestPingRouter:
    """Test suite for the /health endpoint."""

    @pytest.fixture
    def app(self, mock_opensearch_client, mock_ollama_client, mock_cache_client):
        """Create a test FastAPI app with mocked services."""
        from fastapi import FastAPI
        from src.routers.ping import router

        app = FastAPI()
        app.include_router(router, prefix="/api/v1")

        # Mock database
        mock_db = MagicMock()
        mock_db.health_check.return_value = True

        app.state.database = mock_db
        app.state.opensearch_client = mock_opensearch_client
        app.state.ollama_client = mock_ollama_client
        app.state.cache_client = mock_cache_client

        return app

    @pytest.fixture
    def client(self, app):
        """Create a test client."""
        return TestClient(app)

    def test_health_check_all_healthy(self, client):
        """Test health check when all services are healthy."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["services"]["postgresql"]["healthy"] is True
        assert data["services"]["opensearch"]["healthy"] is True
        assert data["services"]["ollama"]["healthy"] is True
        assert data["services"]["redis"]["healthy"] is True

    def test_health_check_degraded(self, client, mock_opensearch_client):
        """Test health check with a degraded service."""
        mock_opensearch_client.health_check.return_value = False
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["services"]["opensearch"]["healthy"] is False
