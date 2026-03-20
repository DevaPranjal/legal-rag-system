"""Multi-format legal document parser."""

import logging
import re
from pathlib import Path
from typing import Dict, Optional

from src.config import PDFParserSettings
from src.schemas.pdf_parser.models import ParsedLegalDocument

logger = logging.getLogger(__name__)


class PDFParserService:
    """Service for parsing legal documents in multiple formats (PDF, HTML, plain text)."""

    def __init__(self, settings: PDFParserSettings):
        self._settings = settings
        self._docling_converter = None

    def _get_docling_converter(self):
        """Lazy-initialize docling converter with OCR disabled.

        OCR is disabled because court opinions are digitally-created PDFs
        (not scanned images), and the RapidOCR engine tries to download
        model weights into the system Python directory at runtime, which
        fails with Permission Denied in containers running as non-root.
        """
        if self._docling_converter is None:
            try:
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import DocumentConverter, PdfFormatOption

                pipeline_options = PdfPipelineOptions(do_ocr=False)
                self._docling_converter = DocumentConverter(
                    allowed_formats=[InputFormat.PDF],
                    format_options={
                        InputFormat.PDF: PdfFormatOption(
                            pipeline_options=pipeline_options,
                        )
                    },
                )
                logger.info("Docling converter initialized (OCR disabled)")
            except ImportError:
                logger.warning("Docling not available - PDF parsing will be limited")
        return self._docling_converter

    def parse_pdf(self, pdf_path: Path, document_id: str) -> Optional[ParsedLegalDocument]:
        """
        Parse a PDF legal document using docling.

        Args:
            pdf_path: Path to the PDF file
            document_id: Document identifier

        Returns:
            ParsedLegalDocument or None if parsing fails
        """
        try:
            file_size_mb = pdf_path.stat().st_size / (1024 * 1024)
            if file_size_mb > self._settings.max_file_size_mb:
                logger.warning(f"PDF too large ({file_size_mb:.1f}MB > {self._settings.max_file_size_mb}MB): {pdf_path.name}")
                return None

            converter = self._get_docling_converter()
            if converter is None:
                logger.error("Docling converter not available")
                return None

            result = converter.convert(str(pdf_path))
            doc = result.document

            # Extract raw text
            raw_text = doc.export_to_markdown()

            # Extract sections
            sections = self._extract_legal_sections(raw_text)

            word_count = len(raw_text.split())

            return ParsedLegalDocument(
                document_id=document_id,
                raw_text=raw_text,
                sections=sections,
                word_count=word_count,
                parser_used="docling",
                parser_metadata={"file_size_mb": round(file_size_mb, 2)},
            )

        except Exception as e:
            logger.error(f"Failed to parse PDF {pdf_path.name}: {e}")
            return None

    def parse_html(self, html_content: str, document_id: str) -> Optional[ParsedLegalDocument]:
        """
        Parse an HTML legal document.

        Args:
            html_content: Raw HTML content
            document_id: Document identifier

        Returns:
            ParsedLegalDocument or None if parsing fails
        """
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(html_content, "html.parser")

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            raw_text = soup.get_text(separator="\n", strip=True)
            sections = self._extract_legal_sections(raw_text)
            word_count = len(raw_text.split())

            return ParsedLegalDocument(
                document_id=document_id,
                raw_text=raw_text,
                sections=sections,
                word_count=word_count,
                parser_used="beautifulsoup",
            )

        except Exception as e:
            logger.error(f"Failed to parse HTML for {document_id}: {e}")
            return None

    def parse_text(self, text_content: str, document_id: str) -> Optional[ParsedLegalDocument]:
        """
        Parse plain text legal content.

        Args:
            text_content: Raw text content
            document_id: Document identifier

        Returns:
            ParsedLegalDocument or None
        """
        try:
            sections = self._extract_legal_sections(text_content)
            word_count = len(text_content.split())

            return ParsedLegalDocument(
                document_id=document_id,
                raw_text=text_content,
                sections=sections,
                word_count=word_count,
                parser_used="plaintext",
            )
        except Exception as e:
            logger.error(f"Failed to parse text for {document_id}: {e}")
            return None

    def _extract_legal_sections(self, text: str) -> Dict[str, str]:
        """
        Extract structured sections from legal document text.

        Identifies common legal document sections like Facts, Holding, Reasoning,
        Dissent, Concurrence, etc.
        """
        sections: Dict[str, str] = {}

        # Common legal document section headers
        section_patterns = [
            r"(?i)\b(BACKGROUND|FACTUAL BACKGROUND)\b",
            r"(?i)\b(STATEMENT OF FACTS|FACTS)\b",
            r"(?i)\b(PROCEDURAL HISTORY|PROCEDURAL BACKGROUND)\b",
            r"(?i)\b(ISSUE[S]? PRESENTED|QUESTION[S]? PRESENTED)\b",
            r"(?i)\b(STANDARD OF REVIEW)\b",
            r"(?i)\b(DISCUSSION|ANALYSIS)\b",
            r"(?i)\b(HOLDING|DECISION)\b",
            r"(?i)\b(REASONING|RATIONALE)\b",
            r"(?i)\b(CONCLUSION)\b",
            r"(?i)\b(DISSENT|DISSENTING OPINION)\b",
            r"(?i)\b(CONCURRENCE|CONCURRING OPINION)\b",
            r"(?i)\b(ORDER)\b",
            r"(?i)\b(DISPOSITION)\b",
        ]

        # Try to find sections by header patterns
        lines = text.split("\n")
        current_section = "Full Text"
        current_content = []

        for line in lines:
            matched = False
            for pattern in section_patterns:
                if re.match(pattern, line.strip()):
                    # Save previous section
                    if current_content:
                        content = "\n".join(current_content).strip()
                        if content:
                            sections[current_section] = content

                    # Start new section
                    current_section = line.strip()
                    current_content = []
                    matched = True
                    break

            if not matched:
                current_content.append(line)

        # Save last section
        if current_content:
            content = "\n".join(current_content).strip()
            if content:
                sections[current_section] = content

        # If no sections found, store as single section
        if not sections:
            sections["Full Text"] = text

        return sections
