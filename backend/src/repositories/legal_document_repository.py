"""Repository for legal document database operations."""

import logging
from typing import Dict, List, Optional

from sqlalchemy.orm import Session
from src.models.legal_document import LegalDocument

logger = logging.getLogger(__name__)


class LegalDocumentRepository:
    """Repository for CRUD operations on LegalDocument model."""

    def __init__(self, session: Session):
        self.session = session

    def get_by_document_id(self, document_id: str) -> Optional[LegalDocument]:
        """Get a document by its external document ID."""
        return self.session.query(LegalDocument).filter_by(document_id=document_id).first()

    def get_all(self, limit: int = 100, offset: int = 0) -> List[LegalDocument]:
        """Get all documents with pagination."""
        return self.session.query(LegalDocument).offset(offset).limit(limit).all()

    def get_by_type(self, document_type: str, limit: int = 100) -> List[LegalDocument]:
        """Get documents by type."""
        return self.session.query(LegalDocument).filter_by(document_type=document_type).limit(limit).all()

    def get_by_court(self, court: str, limit: int = 100) -> List[LegalDocument]:
        """Get documents by court."""
        return self.session.query(LegalDocument).filter_by(court=court).limit(limit).all()

    def get_processed(self, limit: int = 100) -> List[LegalDocument]:
        """Get all processed (parsed) documents."""
        return self.session.query(LegalDocument).filter_by(pdf_processed=True).limit(limit).all()

    def get_unprocessed(self, limit: int = 100) -> List[LegalDocument]:
        """Get all unprocessed documents."""
        return self.session.query(LegalDocument).filter_by(pdf_processed=False).limit(limit).all()

    def count(self) -> int:
        """Get total document count."""
        return self.session.query(LegalDocument).count()

    def count_processed(self) -> int:
        """Get processed document count."""
        return self.session.query(LegalDocument).filter_by(pdf_processed=True).count()

    def to_dict(self, doc: LegalDocument) -> Dict:
        """Convert a LegalDocument model to a dictionary for indexing."""
        return {
            "id": str(doc.id),
            "document_id": doc.document_id,
            "title": doc.title,
            "document_type": doc.document_type,
            "jurisdiction": doc.jurisdiction,
            "court": doc.court,
            "date_filed": doc.date_filed.isoformat() if doc.date_filed else None,
            "parties": doc.parties,
            "citations": doc.citations,
            "summary": doc.summary,
            "raw_text": doc.raw_text,
            "sections": doc.sections,
            "source_url": doc.source_url,
        }
