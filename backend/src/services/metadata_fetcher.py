"""Service for fetching legal documents with processing and database storage."""

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session
from src.config import Settings
from src.models.legal_document import LegalDocument
from src.schemas.legal.document import LegalDocumentMetadata
from src.schemas.pdf_parser.models import ParsedLegalDocument
from src.services.legal.client import LegalClient
from src.services.pdf_parser.parser import PDFParserService

logger = logging.getLogger(__name__)


class LegalMetadataFetcher:
    """Service for fetching legal documents with processing and database storage."""

    def __init__(
        self,
        legal_client: LegalClient,
        pdf_parser: PDFParserService,
        document_cache_dir: Optional[Path] = None,
        max_concurrent_downloads: int = 5,
        max_concurrent_parsing: int = 3,
        settings: Optional[Settings] = None,
    ):
        self.legal_client = legal_client
        self.pdf_parser = pdf_parser
        self.document_cache_dir = document_cache_dir or Path("./data/legal_docs")
        self.max_concurrent_downloads = max_concurrent_downloads
        self.max_concurrent_parsing = max_concurrent_parsing
        self.settings = settings

        self.document_cache_dir.mkdir(parents=True, exist_ok=True)

    async def fetch_and_process_documents(
        self,
        max_results: Optional[int] = None,
        date_after: Optional[str] = None,
        date_before: Optional[str] = None,
        court: Optional[str] = None,
        process_documents: bool = True,
        store_to_db: bool = True,
        db_session: Optional[Session] = None,
    ) -> Dict[str, Any]:
        """
        Fetch legal documents, process them, and store to database.

        Args:
            max_results: Maximum documents to fetch
            date_after: Fetch documents after this date
            date_before: Fetch documents before this date
            court: Court filter
            process_documents: Whether to process (parse) downloaded documents
            store_to_db: Whether to store to database
            db_session: Database session (required if store_to_db=True)

        Returns:
            Dictionary with processing statistics
        """
        stats = {
            "documents_fetched": 0,
            "documents_processed": 0,
            "documents_stored": 0,
            "errors": 0,
        }

        # Step 1: Fetch document metadata
        logger.info("Fetching legal document metadata...")
        documents = await self.legal_client.fetch_opinions(
            max_results=max_results,
            date_after=date_after,
            date_before=date_before,
            court=court,
        )
        stats["documents_fetched"] = len(documents)
        logger.info(f"Fetched {len(documents)} documents")

        if not documents:
            return stats

        # Step 2: Process documents (download + parse)
        parsed_documents: Dict[str, ParsedLegalDocument] = {}
        if process_documents:
            parsed_documents = await self._process_documents_batch(documents)
            stats["documents_processed"] = len(parsed_documents)

        # Step 3: Store to database
        if store_to_db and db_session:
            stored = self._store_documents_to_db(documents, parsed_documents, db_session)
            stats["documents_stored"] = stored
        elif store_to_db and not db_session:
            logger.warning("store_to_db is True but no db_session provided")

        logger.info(f"Processing complete: {stats}")
        return stats

    async def _process_documents_batch(
        self, documents: List[LegalDocumentMetadata]
    ) -> Dict[str, ParsedLegalDocument]:
        """Process documents batch with async concurrency."""
        parsed: Dict[str, ParsedLegalDocument] = {}
        download_sem = asyncio.Semaphore(self.max_concurrent_downloads)
        parse_sem = asyncio.Semaphore(self.max_concurrent_parsing)

        tasks = [
            self._download_and_parse(doc, download_sem, parse_sem)
            for doc in documents
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for doc, result in zip(documents, results):
            if isinstance(result, Exception):
                logger.error(f"Error processing {doc.document_id}: {result}")
            elif result is not None:
                parsed[doc.document_id] = result

        return parsed

    async def _download_and_parse(
        self,
        doc: LegalDocumentMetadata,
        download_sem: asyncio.Semaphore,
        parse_sem: asyncio.Semaphore,
    ) -> Optional[ParsedLegalDocument]:
        """Download and parse a single document."""
        try:
            # 1. Download PDF if URL available (Preferred)
            if doc.download_url:
                async with download_sem:
                    file_path = await self.legal_client.download_document(
                        url=doc.download_url,
                        document_id=doc.document_id,
                    )

                if file_path:
                    async with parse_sem:
                        parsed = self.pdf_parser.parse_pdf(file_path, doc.document_id)
                        if parsed:
                            return parsed

            # 2. Try plain text from API fallback if PDF failed or wasn't available
            if hasattr(doc, 'full_text') and doc.full_text and len(doc.full_text) > 100:
                async with parse_sem:
                    return self.pdf_parser.parse_text(doc.full_text, doc.document_id)
            elif doc.summary and len(doc.summary) > 100:
                async with parse_sem:
                    return self.pdf_parser.parse_text(doc.summary, doc.document_id)

            return None

        except Exception as e:
            logger.error(f"Failed to process {doc.document_id}: {e}")
            return None

    def _store_documents_to_db(
        self,
        documents: List[LegalDocumentMetadata],
        parsed_documents: Dict[str, ParsedLegalDocument],
        db_session: Session,
    ) -> int:
        """Store documents and parsed content to database."""
        stored_count = 0

        for doc in documents:
            try:
                # Check if document already exists
                existing = db_session.query(LegalDocument).filter_by(
                    document_id=doc.document_id
                ).first()

                parsed = parsed_documents.get(doc.document_id)

                if existing:
                    if not existing.pdf_processed and parsed:
                        existing.raw_text = parsed.raw_text
                        existing.sections = parsed.sections
                        existing.parser_used = parsed.parser_used
                        existing.parser_metadata = parsed.parser_metadata
                        existing.pdf_processed = True
                        existing.pdf_processing_date = datetime.utcnow()
                        stored_count += 1
                        logger.info(f"Updated document {doc.document_id} with parsed PDF content")
                    else:
                        logger.debug(f"Document {doc.document_id} already exists, skipping")
                    continue

                legal_doc = LegalDocument(
                    document_id=doc.document_id,
                    title=doc.title,
                    document_type=doc.document_type,
                    jurisdiction=doc.jurisdiction,
                    court=doc.court,
                    date_filed=datetime.fromisoformat(doc.date_filed) if doc.date_filed else None,
                    parties=doc.parties,
                    citations=doc.citations,
                    summary=doc.summary,
                    raw_text=parsed.raw_text if parsed else None,
                    sections=parsed.sections if parsed else None,
                    source_url=doc.source_url,
                    parser_used=parsed.parser_used if parsed else None,
                    parser_metadata=parsed.parser_metadata if parsed else None,
                    pdf_processed=parsed is not None,
                    pdf_processing_date=datetime.utcnow() if parsed else None,
                )

                db_session.add(legal_doc)
                stored_count += 1

            except Exception as e:
                logger.error(f"Failed to store document {doc.document_id}: {e}")

        try:
            db_session.commit()
        except Exception as e:
            logger.error(f"Failed to commit documents: {e}")
            db_session.rollback()
            return 0

        logger.info(f"Stored {stored_count} documents to database")
        return stored_count


def make_metadata_fetcher(
    legal_client: LegalClient,
    pdf_parser: PDFParserService,
    document_cache_dir: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> LegalMetadataFetcher:
    """Create LegalMetadataFetcher instance."""
    if settings is None:
        from src.config import get_settings
        settings = get_settings()

    return LegalMetadataFetcher(
        legal_client=legal_client,
        pdf_parser=pdf_parser,
        document_cache_dir=document_cache_dir or Path(settings.legal.document_cache_dir),
        max_concurrent_downloads=settings.legal.max_concurrent_downloads,
        max_concurrent_parsing=settings.legal.max_concurrent_parsing,
        settings=settings,
    )
