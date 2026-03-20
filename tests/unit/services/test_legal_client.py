"""Tests for the LegalClient service."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config import LegalClientSettings
from src.services.legal.client import LegalClient


class TestLegalClient:
    """Test suite for the CourtListener LegalClient."""

    @pytest.fixture
    def legal_client(self, tmp_path):
        """Create a LegalClient for testing."""
        settings = LegalClientSettings(
            base_url="https://www.courtlistener.com/api/rest/v4",
            document_cache_dir=str(tmp_path / "legal_docs"),
            rate_limit_delay=0.0,  # No delay in tests
            timeout_seconds=5,
            max_results=10,
        )
        return LegalClient(settings=settings)

    def test_client_initialization(self, legal_client):
        """Test client initializes with correct settings."""
        assert legal_client.base_url == "https://www.courtlistener.com/api/rest/v4"
        assert legal_client.rate_limit_delay == 0.0
        assert legal_client.max_results == 10

    def test_parse_single_opinion(self, legal_client):
        """Test parsing a single opinion response."""
        item = {
            "id": 12345,
            "absolute_url": "/opinion/12345/smith-v-jones/",
            "cluster": "https://www.courtlistener.com/api/rest/v4/clusters/67890/",
            "plain_text": "The court finds in favor of the plaintiff...",
            "date_created": "2024-01-15T12:00:00Z",
            "download_url": "https://example.com/opinion.pdf",
        }

        result = legal_client._parse_single_opinion(item)
        assert result is not None
        assert result.document_id == "cl-opinion-12345"
        assert result.document_type == "court_opinion"
        assert result.download_url == "https://example.com/opinion.pdf"

    def test_parse_opinion_missing_id(self, legal_client):
        """Test parsing opinion with missing ID returns None."""
        result = legal_client._parse_single_opinion({})
        assert result is None

    def test_parse_opinions_response(self, legal_client):
        """Test parsing full API response."""
        data = {
            "results": [
                {"id": 1, "plain_text": "Opinion 1", "date_created": "2024-01-01"},
                {"id": 2, "plain_text": "Opinion 2", "date_created": "2024-01-02"},
            ]
        }
        results = legal_client._parse_opinions_response(data)
        assert len(results) == 2
        assert results[0].document_id == "cl-opinion-1"
        assert results[1].document_id == "cl-opinion-2"

    def test_get_headers_without_token(self, legal_client):
        """Test headers without API token."""
        headers = legal_client._get_headers()
        assert "Authorization" not in headers
        assert headers["Content-Type"] == "application/json"

    def test_get_headers_with_token(self, tmp_path):
        """Test headers with API token."""
        settings = LegalClientSettings(
            document_cache_dir=str(tmp_path / "docs"),
            api_token="test_token_123",
        )
        client = LegalClient(settings=settings)
        headers = client._get_headers()
        assert headers["Authorization"] == "Token test_token_123"

    def test_get_download_headers(self, legal_client):
        """Test download headers contain browser-like User-Agent, Accept, and Referer."""
        url = "https://www.courts.michigan.gov/some/path/to/opinion.pdf"
        headers = legal_client._get_download_headers(url)
        assert "User-Agent" in headers
        assert "Mozilla" in headers["User-Agent"]
        assert "Accept" in headers
        assert "application/pdf" in headers["Accept"]
        assert "Accept-Language" in headers
        assert "Connection" in headers
        assert headers["Referer"] == "https://www.courts.michigan.gov/"

    def test_get_download_headers_texas(self, legal_client):
        """Test Referer header is dynamically set for Texas courts."""
        url = "https://search.txcourts.gov/SearchMedia.aspx?MediaVersionID=abc"
        headers = legal_client._get_download_headers(url)
        assert headers["Referer"] == "https://search.txcourts.gov/"

    def test_get_download_headers_courtlistener(self, legal_client):
        """Test API Token is included for CourtListener PDF downloads."""
        url = "https://www.courtlistener.com/api/rest/v4/opinions/123.pdf"
        headers = legal_client._get_download_headers(url)
        assert headers["Referer"] == "https://www.courtlistener.com/"
        assert "Authorization" in headers
        assert headers["Authorization"] == "Token test_token_123"
