"""Factory for PDFParserService."""

from src.config import get_settings
from src.services.pdf_parser.parser import PDFParserService


def make_pdf_parser_service() -> PDFParserService:
    """Create PDFParserService instance from settings."""
    settings = get_settings()
    return PDFParserService(settings=settings.pdf_parser)
