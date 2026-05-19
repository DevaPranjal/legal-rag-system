"""Tests for the Settings configuration."""

import os
from unittest.mock import patch

import pytest


class TestSettings:
    """Test suite for application settings."""

    def test_default_settings_load(self, mock_settings):
        """Test that settings load with defaults."""
        assert mock_settings.debug is True
        assert mock_settings.environment == "development"
        assert mock_settings.service_name == "legal-rag-api"

    def test_legal_client_settings_defaults(self, mock_settings):
        """Test LegalClientSettings defaults."""
        assert mock_settings.legal.base_url == "https://www.courtlistener.com/api/rest/v4"
        assert mock_settings.legal.rate_limit_delay == 1.0
        assert mock_settings.legal.timeout_seconds == 30
        assert mock_settings.legal.max_results == 25
        assert mock_settings.legal.download_max_retries == 3

    def test_opensearch_settings_defaults(self, mock_settings):
        """Test OpenSearch settings defaults."""
        assert mock_settings.opensearch.index_name == "legal-documents"
        assert mock_settings.opensearch.vector_dimension == 1024
        assert mock_settings.opensearch.rrf_pipeline_name == "hybrid-rrf-pipeline"

    def test_chunking_settings_defaults(self, mock_settings):
        """Test chunking settings defaults."""
        assert mock_settings.chunking.chunk_size == 600
        assert mock_settings.chunking.overlap_size == 100
        assert mock_settings.chunking.min_chunk_size == 100
        assert mock_settings.chunking.section_based is True

    def test_redis_settings_defaults(self, mock_settings):
        """Test Redis settings defaults."""
        assert mock_settings.redis.port == 6379
        assert mock_settings.redis.db == 0
        assert mock_settings.redis.ttl_hours == 6

    def test_database_url_validation(self):
        """Test that invalid database URLs are rejected."""
        from src.config import Settings
        with pytest.raises(Exception):
            with patch.dict(os.environ, {"POSTGRES_DATABASE_URL": "mysql://invalid"}):
                Settings()

    def test_ollama_settings(self, mock_settings):
        """Test Ollama settings."""
        assert mock_settings.ollama_model == "llama3.2:1b"
        assert mock_settings.ollama_timeout == 300
