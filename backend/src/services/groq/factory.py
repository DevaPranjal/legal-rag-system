"""Factory for GroqClient."""

from src.config import get_settings
from src.services.groq.client import GroqClient


def make_groq_client() -> GroqClient:
    """Create GroqClient instance from settings."""
    settings = get_settings()
    return GroqClient(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
    )
