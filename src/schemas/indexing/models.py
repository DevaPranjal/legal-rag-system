"""Pydantic models for text chunking."""

from typing import Optional

from pydantic import BaseModel


class ChunkMetadata(BaseModel):
    """Metadata for a text chunk."""
    chunk_index: int
    word_count: int
    start_char: int = 0
    end_char: int = 0
    section_title: Optional[str] = None


class TextChunk(BaseModel):
    """A single text chunk with metadata."""
    text: str
    document_id: str
    db_id: str = ""
    metadata: ChunkMetadata
