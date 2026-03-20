"""API request/response schemas for the Legal RAG system."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Request schema for legal document search."""
    query: str = Field(..., min_length=1, description="Search query")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results")
    use_hybrid: bool = Field(default=True, description="Use hybrid search (BM25 + vector)")
    jurisdiction: Optional[str] = Field(default=None, description="Filter by jurisdiction")
    court: Optional[str] = Field(default=None, description="Filter by court")
    document_type: Optional[str] = Field(default=None, description="Filter by document type")


class SearchResult(BaseModel):
    """A single search result."""
    document_id: str
    chunk_text: str
    score: float
    title: Optional[str] = None
    court: Optional[str] = None
    jurisdiction: Optional[str] = None
    date_filed: Optional[str] = None
    section_title: Optional[str] = None


class SearchResponse(BaseModel):
    """Response schema for search endpoint."""
    query: str
    results: List[SearchResult]
    total_results: int
    search_type: str = "hybrid"


class AskRequest(BaseModel):
    """Request schema for legal Q&A."""
    question: str = Field(..., min_length=1, description="Legal question to answer")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of documents to retrieve")
    use_hybrid: bool = Field(default=True, description="Use hybrid search")
    model: Optional[str] = Field(default=None, description="LLM model override")
    jurisdiction: Optional[str] = Field(default=None, description="Filter by jurisdiction")
    court: Optional[str] = Field(default=None, description="Filter by court")


class AskResponse(BaseModel):
    """Response schema for legal Q&A."""
    question: str
    answer: str
    sources: List[Dict]
    model: str
    cached: bool = False
    disclaimer: str = "This information is for research purposes only and does not constitute legal advice."
