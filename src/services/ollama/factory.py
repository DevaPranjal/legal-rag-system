"""Factory for OllamaClient."""

from src.config import get_settings
from src.services.ollama.client import OllamaClient


def make_ollama_client() -> OllamaClient:
    """Create OllamaClient instance from settings."""
    settings = get_settings()
    return OllamaClient(
        host=settings.ollama_host,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout,
    )
