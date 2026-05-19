"""Tests for the search endpoint."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


class TestSearchRouter:
    """Test suite for the /search endpoint."""

    @pytest.fixture
    def app(self, mock_opensearch_client, mock_embeddings_client):
        """Create a test FastAPI app with mocked search services."""
        from fastapi import FastAPI
        from src.routers.hybrid_search import router
        from src.dependencies import get_opensearch_client, get_embeddings_service

        app = FastAPI()

        app.dependency_overrides[get_opensearch_client] = lambda: mock_opensearch_client
        app.dependency_overrides[get_embeddings_service] = lambda: mock_embeddings_client

        app.include_router(router, prefix="/api/v1")
        return app

    @pytest.fixture
    def client(self, app):
        return TestClient(app)

    def test_search_basic(self, client):
        """Test basic search request."""
        response = client.post(
            "/api/v1/search",
            json={"query": "summary judgment standard", "top_k": 5},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "summary judgment standard"
        assert "results" in data
        assert data["total_results"] >= 0

    def test_search_with_filters(self, client):
        """Test search with jurisdiction and court filters."""
        response = client.post(
            "/api/v1/search",
            json={
                "query": "breach of contract",
                "top_k": 3,
                "jurisdiction": "federal",
                "court": "9th Circuit",
                "use_hybrid": True,
            },
        )
        assert response.status_code == 200

    def test_search_empty_query(self, client):
        """Test search with empty query is rejected."""
        response = client.post(
            "/api/v1/search",
            json={"query": ""},
        )
        assert response.status_code == 422  # Validation error
