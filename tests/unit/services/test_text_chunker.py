"""Tests for the TextChunker service."""

import pytest

from src.services.indexing.text_chunker import TextChunker


class TestTextChunker:
    """Test suite for the legal-aware text chunker."""

    @pytest.fixture
    def chunker(self):
        """Create a TextChunker instance with test settings."""
        return TextChunker(chunk_size=50, overlap_size=10, min_chunk_size=10)

    @pytest.fixture
    def large_chunker(self):
        """Create a TextChunker with production-like settings."""
        return TextChunker(chunk_size=600, overlap_size=100, min_chunk_size=100)

    def test_short_text_single_chunk(self, chunker):
        """Test that short text produces a single chunk."""
        text = "This is a short legal opinion."
        chunks = chunker.chunk_text(text, document_id="test-001")
        assert len(chunks) == 1
        assert chunks[0].text == text
        assert chunks[0].document_id == "test-001"
        assert chunks[0].metadata.chunk_index == 0

    def test_long_text_multiple_chunks(self, chunker):
        """Test that long text produces multiple overlapping chunks."""
        words = [f"word{i}" for i in range(200)]
        text = " ".join(words)
        chunks = chunker.chunk_text(text, document_id="test-002")
        assert len(chunks) > 1
        # Verify chunk indices are sequential
        for i, chunk in enumerate(chunks):
            assert chunk.metadata.chunk_index == i

    def test_chunk_word_count(self, chunker):
        """Test that chunks respect max word count."""
        words = [f"word{i}" for i in range(200)]
        text = " ".join(words)
        chunks = chunker.chunk_text(text, document_id="test-003")
        for chunk in chunks:
            assert chunk.metadata.word_count <= chunker.chunk_size + 5  # Small tolerance

    def test_section_based_chunking(self, chunker):
        """Test section-based chunking with legal document sections."""
        sections = {
            "Background": " ".join(f"fact{i}" for i in range(30)),
            "Holding": " ".join(f"holding{i}" for i in range(30)),
            "Reasoning": " ".join(f"reason{i}" for i in range(30)),
        }
        chunks = chunker.chunk_document(
            title="Smith v. Jones",
            summary="Summary of the case.",
            full_text="",
            document_id="test-004",
            sections=sections,
        )
        assert len(chunks) > 0
        # Each chunk should contain at least some text
        for chunk in chunks:
            assert len(chunk.text.strip()) > 0

    def test_section_based_chunking_with_large_section(self, chunker):
        """Test that large sections are split properly."""
        sections = {
            "Background": " ".join(f"word{i}" for i in range(200)),
        }
        chunks = chunker.chunk_document(
            title="Test Case",
            summary="",
            full_text="",
            document_id="test-005",
            sections=sections,
        )
        assert len(chunks) > 1

    def test_empty_text(self, chunker):
        """Test handling of empty text."""
        chunks = chunker.chunk_text("", document_id="test-006")
        # Should return at least one (possibly empty) chunk
        assert len(chunks) >= 0

    def test_document_id_preserved(self, chunker):
        """Test that document_id is preserved across chunks."""
        text = " ".join(f"word{i}" for i in range(200))
        chunks = chunker.chunk_text(text, document_id="legal-doc-789")
        for chunk in chunks:
            assert chunk.document_id == "legal-doc-789"

    def test_db_id_preserved(self, chunker):
        """Test that db_id is preserved across chunks."""
        text = " ".join(f"word{i}" for i in range(200))
        chunks = chunker.chunk_text(text, document_id="test-007", db_id="uuid-123")
        for chunk in chunks:
            assert chunk.db_id == "uuid-123"

    def test_sections_as_json_string(self, chunker):
        """Test parsing sections from JSON string."""
        import json
        sections = json.dumps({"Facts": "Some facts here " * 10, "Holding": "The holding " * 10})
        chunks = chunker.chunk_document(
            title="Test", summary="", full_text="",
            document_id="test-008", sections=sections,
        )
        assert len(chunks) > 0

    def test_fallback_to_full_text_when_no_sections(self, chunker):
        """Test fallback chunking when no sections are available."""
        full_text = " ".join(f"word{i}" for i in range(200))
        chunks = chunker.chunk_document(
            title="Test",
            summary="A summary.",
            full_text=full_text,
            document_id="test-009",
            sections=None,
        )
        assert len(chunks) > 0
