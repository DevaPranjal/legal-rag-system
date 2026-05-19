"""Legal-aware text chunker for document indexing."""

import json
import logging
import re
from typing import Dict, List, Optional, Union

from src.schemas.indexing.models import ChunkMetadata, TextChunk

logger = logging.getLogger(__name__)


class TextChunker:
    """Service for chunking legal text into overlapping segments.

    Uses section-aware chunking that preserves legal document structure.
    Default: 600 words per chunk with 100 word overlap.
    """

    def __init__(self, chunk_size: int = 600, overlap_size: int = 100, min_chunk_size: int = 100):
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.min_chunk_size = min_chunk_size

        # Legal section headers to skip/combine
        self._metadata_headers = {
            "footnotes", "endnotes", "appendix", "table of contents",
            "table of authorities", "certificate of service",
        }

        logger.info(f"TextChunker initialized: chunk_size={chunk_size}, overlap={overlap_size}")

    def _split_into_words(self, text: str) -> List[str]:
        """Split text into words."""
        return text.split()

    def _reconstruct_text(self, words: List[str]) -> str:
        """Reconstruct text from words."""
        return " ".join(words)

    def chunk_document(
        self,
        title: str,
        summary: str,
        full_text: str,
        document_id: str,
        db_id: str = "",
        sections: Optional[Union[Dict[str, str], str, list]] = None,
    ) -> List[TextChunk]:
        """Chunk a legal document using hybrid section-based approach.

        Strategy:
        - For sections 100-800 words: Use as single chunk with title context
        - For sections <100 words: Combine with adjacent sections
        - For sections >800 words: Split with overlap
        - Always prepend title + summary as header for context
        """
        if sections and isinstance(sections, (dict, str, list)):
            parsed_sections = self._parse_sections(sections)
            if parsed_sections and len(parsed_sections) > 1:
                return self._chunk_by_sections(title, summary, document_id, db_id, parsed_sections)

        # Fallback: chunk full text
        parts = [title]
        if summary:
            parts.append(str(summary))
        if full_text:
            parts.append(str(full_text))
            
        text = "\n\n".join(parts)
        return self.chunk_text(text, document_id, db_id)

    def chunk_text(self, text: str, document_id: str, db_id: str = "") -> List[TextChunk]:
        """Chunk text into overlapping segments."""
        words = self._split_into_words(text)
        total_words = len(words)

        if total_words <= self.chunk_size:
            return [
                TextChunk(
                    text=text.strip(),
                    document_id=document_id,
                    db_id=db_id,
                    metadata=ChunkMetadata(
                        chunk_index=0,
                        word_count=total_words,
                        start_char=0,
                        end_char=len(text),
                    ),
                )
            ]

        chunks = []
        start = 0
        chunk_index = 0
        char_pos = 0

        while start < total_words:
            end = min(start + self.chunk_size, total_words)
            chunk_words = words[start:end]
            chunk_text = self._reconstruct_text(chunk_words)

            if len(chunk_words) >= self.min_chunk_size or start + self.chunk_size >= total_words:
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        document_id=document_id,
                        db_id=db_id,
                        metadata=ChunkMetadata(
                            chunk_index=chunk_index,
                            word_count=len(chunk_words),
                            start_char=char_pos,
                            end_char=char_pos + len(chunk_text),
                        ),
                    )
                )
                chunk_index += 1

            char_pos += len(chunk_text) + 1
            start = end - self.overlap_size if end < total_words else total_words

        return chunks

    def _parse_sections(self, sections: Union[Dict[str, str], str, list]) -> Dict[str, str]:
        """Parse sections data into a dictionary."""
        if isinstance(sections, dict):
            return sections
        elif isinstance(sections, str):
            try:
                parsed = json.loads(sections)
                if isinstance(parsed, dict):
                    return parsed
            except (json.JSONDecodeError, TypeError):
                pass
        elif isinstance(sections, list):
            result = {}
            for i, item in enumerate(sections):
                if isinstance(item, dict):
                    title = item.get("title", f"Section {i + 1}")
                    content = item.get("content", "")
                    result[title] = content
                elif isinstance(item, str):
                    result[f"Section {i + 1}"] = item
            return result
        return {}

    def _chunk_by_sections(
        self, title: str, summary: str, document_id: str, db_id: str, sections: Dict[str, str]
    ) -> List[TextChunk]:
        """Section-based chunking preserving legal document structure."""
        chunks = []
        header = f"{title}\n\n{summary}" if summary else title
        chunk_index = 0
        small_sections = []

        # Filter out metadata sections
        filtered_sections = {
            k: v for k, v in sections.items()
            if k.lower() not in self._metadata_headers and len(v.strip()) > 20
        }

        for section_title, content in filtered_sections.items():
            section_text = f"[{section_title}]\n{content}"
            word_count = len(section_text.split())

            if word_count < self.min_chunk_size:
                small_sections.append((section_title, content))
                continue

            # Flush accumulated small sections
            if small_sections:
                combined = self._combine_small_sections(header, small_sections, chunk_index, document_id, db_id)
                chunks.extend(combined)
                chunk_index += len(combined)
                small_sections = []

            if word_count <= self.chunk_size * 1.3:
                # Section fits in one chunk
                full_text = f"{header}\n\n{section_text}"
                chunks.append(
                    TextChunk(
                        text=full_text,
                        document_id=document_id,
                        db_id=db_id,
                        metadata=ChunkMetadata(
                            chunk_index=chunk_index,
                            word_count=len(full_text.split()),
                            section_title=section_title,
                        ),
                    )
                )
                chunk_index += 1
            else:
                # Split large section
                sub_chunks = self._split_large_section(
                    f"{header}\n\n{section_text}", section_title, chunk_index, document_id, db_id
                )
                chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)

        # Flush remaining small sections
        if small_sections:
            combined = self._combine_small_sections(header, small_sections, chunk_index, document_id, db_id)
            chunks.extend(combined)

        return chunks

    def _combine_small_sections(
        self, header: str, sections: List, base_index: int, document_id: str, db_id: str
    ) -> List[TextChunk]:
        """Combine small sections into chunks."""
        combined_text = header + "\n\n"
        combined_title_parts = []

        for title, content in sections:
            combined_text += f"[{title}]\n{content}\n\n"
            combined_title_parts.append(title)

        combined_text = combined_text.strip()
        words = combined_text.split()

        if len(words) <= self.chunk_size * 1.3:
            return [
                TextChunk(
                    text=combined_text,
                    document_id=document_id,
                    db_id=db_id,
                    metadata=ChunkMetadata(
                        chunk_index=base_index,
                        word_count=len(words),
                        section_title=" + ".join(combined_title_parts),
                    ),
                )
            ]

        # If combined is too large, split
        return self._split_large_section(
            combined_text, " + ".join(combined_title_parts), base_index, document_id, db_id
        )

    def _split_large_section(
        self, text: str, section_title: str, base_index: int, document_id: str, db_id: str
    ) -> List[TextChunk]:
        """Split large sections using word-based chunking with overlap."""
        words = text.split()
        chunks = []
        start = 0
        idx = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            chunks.append(
                TextChunk(
                    text=chunk_text,
                    document_id=document_id,
                    db_id=db_id,
                    metadata=ChunkMetadata(
                        chunk_index=base_index + idx,
                        word_count=len(chunk_words),
                        section_title=section_title,
                    ),
                )
            )
            idx += 1
            start = end - self.overlap_size if end < len(words) else len(words)

        return chunks
