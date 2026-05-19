"""API integration test fixtures."""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("POSTGRES_DATABASE_URL", "postgresql://test:test@localhost:5432/test_db")
os.environ.setdefault("OPENSEARCH__HOST", "http://localhost:9200")
os.environ.setdefault("OLLAMA_HOST", "http://localhost:11434")
os.environ.setdefault("JINA_API_KEY", "test_jina_key")
