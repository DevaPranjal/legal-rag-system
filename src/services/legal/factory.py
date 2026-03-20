"""Factory for LegalClient."""

from src.config import get_settings
from src.services.legal.client import LegalClient


def make_legal_client() -> LegalClient:
    """Create LegalClient instance from settings."""
    settings = get_settings()
    return LegalClient(settings=settings.legal)
