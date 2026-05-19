"""Pydantic models for parsed documents."""

from typing import Dict, List, Optional

from pydantic import BaseModel


class ParsedSection(BaseModel):
    """A parsed section of a legal document."""
    title: str
    content: str
    word_count: int = 0


class ParsedLegalDocument(BaseModel):
    """Result of parsing a legal document."""
    document_id: str
    raw_text: str
    sections: Dict[str, str]  # section_title -> content
    page_count: int = 0
    word_count: int = 0
    parser_used: str = "unknown"
    parser_metadata: Optional[Dict] = None
