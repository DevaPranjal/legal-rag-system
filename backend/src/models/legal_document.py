import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, String, Text
from sqlalchemy.dialects.postgresql import UUID
from src.db.interfaces.postgresql import Base


class LegalDocument(Base):
    __tablename__ = "legal_documents"

    # Core identity
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(String, unique=True, nullable=False, index=True)

    # Document metadata
    title = Column(String, nullable=False)
    document_type = Column(String, nullable=False, index=True)  # court_opinion, statute, regulation, filing
    jurisdiction = Column(String, nullable=True, index=True)    # federal, state:CA, etc.
    court = Column(String, nullable=True, index=True)           # Supreme Court, 9th Circuit, etc.
    date_filed = Column(DateTime, nullable=True, index=True)
    parties = Column(JSON, nullable=True)                       # Plaintiff/defendant info
    citations = Column(JSON, nullable=True)                     # Official citations
    summary = Column(Text, nullable=True)                       # Brief summary/syllabus

    # Full content
    raw_text = Column(Text, nullable=True)
    sections = Column(JSON, nullable=True)                      # Structured sections (Facts, Holding, etc.)
    source_url = Column(String, nullable=True)

    # Processing metadata
    parser_used = Column(String, nullable=True)
    parser_metadata = Column(JSON, nullable=True)
    pdf_processed = Column(Boolean, default=False, nullable=False)
    pdf_processing_date = Column(DateTime, nullable=True)

    # Timestamps
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    def __repr__(self):
        return f"<LegalDocument(id={self.id}, title='{self.title[:50]}...', type='{self.document_type}')>"
