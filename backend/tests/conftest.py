"""Test configuration and shared fixtures."""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Set test environment variables before importing settings
os.environ.setdefault("POSTGRES_DATABASE_URL", "postgresql://test:test@localhost:5432/test_db")
os.environ.setdefault("OPENSEARCH__HOST", "http://localhost:9200")
os.environ.setdefault("OLLAMA_HOST", "http://localhost:11434")
os.environ.setdefault("JINA_API_KEY", "test_jina_key")
os.environ.setdefault("REDIS__HOST", "localhost")


@pytest.fixture
def mock_settings():
    """Create mock settings for testing."""
    from src.config import Settings
    with patch.dict(os.environ, {
        "POSTGRES_DATABASE_URL": "postgresql://test:test@localhost:5432/test_db",
        "OPENSEARCH__HOST": "http://localhost:9200",
        "OLLAMA_HOST": "http://localhost:11434",
        "JINA_API_KEY": "test_key",
    }):
        return Settings()


@pytest.fixture
def mock_opensearch_client():
    """Create a mock OpenSearch client."""
    client = MagicMock()
    client.health_check.return_value = True
    client.search_unified.return_value = {
        "hits": {
            "hits": [
                {
                    "_score": 0.85,
                    "_source": {
                        "document_id": "cl-opinion-12345",
                        "chunk_text": "The court held that the defendant was liable...",
                        "title": "Smith v. Jones",
                        "court": "9th Circuit",
                        "jurisdiction": "federal",
                        "date_filed": "2024-01-15",
                        "section_title": "Holding",
                    }
                }
            ],
            "total": {"value": 1},
        }
    }
    client.setup_indices.return_value = {"hybrid_index": True, "rrf_pipeline": True}
    return client


@pytest.fixture
def mock_ollama_client():
    """Create a mock Ollama client."""
    client = AsyncMock()
    client.health_check.return_value = True
    client.generate.return_value = "Based on Smith v. Jones, the court established..."
    client.model = "llama3.2:1b"
    return client


@pytest.fixture
def mock_embeddings_client():
    """Create a mock embeddings client."""
    client = AsyncMock()
    client.embed_query.return_value = [0.1] * 1024
    client.embed_passages.return_value = [[0.1] * 1024]
    return client


@pytest.fixture
def mock_langfuse_tracer():
    """Create a mock Langfuse tracer."""
    tracer = MagicMock()
    tracer.enabled = False
    tracer.create_trace.return_value = None
    return tracer


@pytest.fixture
def mock_cache_client():
    """Create a mock Redis cache client."""
    client = MagicMock()
    client.get.return_value = None
    client.set.return_value = True
    client.health_check.return_value = True
    return client


@pytest.fixture
def sample_legal_document():
    """Create a sample legal document dictionary."""
    return {
        "id": "test-uuid",
        "document_id": "cl-opinion-12345",
        "title": "Smith v. Jones",
        "document_type": "court_opinion",
        "jurisdiction": "federal",
        "court": "9th Circuit",
        "date_filed": "2024-01-15",
        "parties": {"plaintiff": "Smith", "defendant": "Jones"},
        "citations": ["123 F.3d 456"],
        "summary": "Defendant found liable for breach of contract.",
        "raw_text": "This is the full opinion text with multiple sections...",
        "sections": {
            "Background": "The parties entered into a contract in 2020...",
            "Holding": "The court holds that the defendant breached...",
            "Reasoning": "Based on prior precedent in Doe v. Roe...",
        },
        "source_url": "https://www.courtlistener.com/opinion/12345/smith-v-jones/",
    }
