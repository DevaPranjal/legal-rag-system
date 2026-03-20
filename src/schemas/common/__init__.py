"""Common schema re-exports for convenient imports.

Usage:
    from src.schemas.common import HealthResponse, TextChunk, SearchHit, ...
"""

# API schemas
from src.schemas.api.ask import AskRequest, AskResponse, SearchRequest, SearchResult
from src.schemas.api.health import HealthResponse, ServiceStatus
from src.schemas.api.search import HybridSearchRequest, SearchHit, SearchResponse

# Embeddings schemas
from src.schemas.embeddings.jina import JinaEmbeddingRequest, JinaEmbeddingResponse

# Indexing schemas (chunking)
from src.schemas.indexing.models import ChunkMetadata, TextChunk

# Legal document schemas
from src.schemas.legal.document import LegalDocumentMetadata, OpinionCluster, OpinionResult

# Ollama schemas
from src.schemas.ollama import RAGResponse

# PDF Parser schemas
from src.schemas.pdf_parser.models import ParsedLegalDocument

__all__ = [
    # API
    "HealthResponse",
    "ServiceStatus",
    "SearchRequest",
    "SearchResult",
    "AskRequest",
    "AskResponse",
    "HybridSearchRequest",
    "SearchHit",
    "SearchResponse",
    # Indexing
    "ChunkMetadata",
    "TextChunk",
    # Embeddings
    "JinaEmbeddingRequest",
    "JinaEmbeddingResponse",
    # Legal
    "LegalDocumentMetadata",
    "OpinionResult",
    "OpinionCluster",
    # Ollama
    "RAGResponse",
    # PDF Parser
    "ParsedLegalDocument",
]
