"""Pydantic models for search API requests and responses."""

from typing import List, Optional

from pydantic import BaseModel, Field


class HybridSearchRequest(BaseModel):
    """Request model for hybrid search supporting all search modes."""

    query: str = Field(..., description="Search query text", min_length=1, max_length=500)
    size: int = Field(10, description="Number of results to return", ge=1, le=100)
    from_: int = Field(0, description="Offset for pagination", ge=0, alias="from")
    jurisdiction: Optional[str] = Field(None, description="Filter by jurisdiction (e.g., 'federal', 'state')")
    court: Optional[str] = Field(None, description="Filter by court (e.g., '9th Circuit')")
    document_type: Optional[str] = Field(None, description="Filter by document type (e.g., 'court_opinion')")
    date_after: Optional[str] = Field(None, description="Filter documents filed after this date (YYYY-MM-DD)")
    date_before: Optional[str] = Field(None, description="Filter documents filed before this date (YYYY-MM-DD)")
    use_hybrid: bool = Field(True, description="Enable hybrid search (BM25 + vector) with automatic embedding generation")
    min_score: float = Field(0.0, description="Minimum score threshold for results", ge=0.0)

    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "query": "summary judgment standard breach of contract",
                "size": 10,
                "jurisdiction": "federal",
                "court": "9th Circuit",
                "use_hybrid": True,
            }
        }


class SearchHit(BaseModel):
    """Individual search result."""

    document_id: str
    title: str
    court: Optional[str] = None
    jurisdiction: Optional[str] = None
    date_filed: Optional[str] = None
    score: float
    highlights: Optional[dict] = None

    # Chunk-specific fields (for unified search)
    chunk_text: Optional[str] = Field(None, description="Text content of the matching chunk")
    chunk_id: Optional[str] = Field(None, description="Unique identifier of the chunk")
    section_title: Optional[str] = Field(None, description="Section name where the chunk was found")
    document_type: Optional[str] = Field(None, description="Type of legal document")


class SearchResponse(BaseModel):
    """Search response model."""

    query: str
    total: int
    hits: List[SearchHit]
    size: int = Field(description="Number of results requested")
    from_: int = Field(alias="from", description="Offset used for pagination")
    search_mode: Optional[str] = Field(None, description="Search mode used: bm25, vector, or hybrid")
    error: Optional[str] = None

    class Config:
        populate_by_name = True
