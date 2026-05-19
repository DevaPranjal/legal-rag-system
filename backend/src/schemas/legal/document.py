"""Pydantic schemas for legal documents."""

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class LegalDocumentMetadata(BaseModel):
    """Metadata for a legal document from the API source."""

    document_id: str = Field(..., description="External unique identifier")
    title: str = Field(..., description="Document title or case name")
    document_type: str = Field(default="court_opinion", description="Type: court_opinion, statute, regulation, filing")
    jurisdiction: Optional[str] = Field(default=None, description="Jurisdiction (federal, state:CA, etc.)")
    court: Optional[str] = Field(default=None, description="Court name")
    date_filed: Optional[str] = Field(default=None, description="Date filed or enacted")
    parties: Optional[Dict] = Field(default=None, description="Parties involved")
    citations: Optional[List[str]] = Field(default=None, description="Official legal citations")
    summary: Optional[str] = Field(default=None, description="Summary or syllabus")
    full_text: Optional[str] = Field(default=None, description="The complete plain text content")
    source_url: Optional[str] = Field(default=None, description="URL to original document")
    download_url: Optional[str] = Field(default=None, description="URL to download PDF/text")


class CourtOpinion(BaseModel):
    """Schema for a court opinion from CourtListener."""

    id: int
    absolute_url: Optional[str] = None
    cluster: Optional[str] = None
    cluster_id: Optional[int] = None
    author: Optional[Dict] = None
    type: Optional[str] = None
    sha1: Optional[str] = None
    page_count: Optional[int] = None
    download_url: Optional[str] = None
    local_path: Optional[str] = None
    plain_text: Optional[str] = None
    html: Optional[str] = None
    html_with_citations: Optional[str] = None
    date_created: Optional[str] = None
    date_modified: Optional[str] = None


class OpinionCluster(BaseModel):
    """Schema for an opinion cluster from CourtListener."""

    id: int
    absolute_url: Optional[str] = None
    case_name: Optional[str] = None
    case_name_short: Optional[str] = None
    date_filed: Optional[str] = None
    docket: Optional[str] = None
    docket_id: Optional[int] = None
    court: Optional[str] = None
    court_id: Optional[str] = None
    judges: Optional[str] = None
    nature_of_suit: Optional[str] = None
    citations: Optional[List[Dict]] = None
    syllabus: Optional[str] = None
    headnotes: Optional[str] = None
    summary: Optional[str] = None
    sub_opinions: Optional[List[Dict]] = None


class LegalDocumentSchema(BaseModel):
    """Complete legal document schema for internal processing."""

    document_id: str
    title: str
    document_type: str = "court_opinion"
    jurisdiction: Optional[str] = None
    court: Optional[str] = None
    date_filed: Optional[str] = None
    parties: Optional[Dict] = None
    citations: Optional[List[str]] = None
    summary: Optional[str] = None
    raw_text: Optional[str] = None
    sections: Optional[Dict[str, str]] = None
    source_url: Optional[str] = None
    download_url: Optional[str] = None
