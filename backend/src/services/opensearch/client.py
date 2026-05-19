"""Unified OpenSearch client supporting BM25 and hybrid search for legal documents."""

import logging
from typing import Any, Dict, List, Optional

from opensearchpy import OpenSearch
from src.config import Settings

from .index_config_hybrid import LEGAL_DOCUMENTS_CHUNKS_MAPPING, HYBRID_RRF_PIPELINE
from .query_builder import QueryBuilder

logger = logging.getLogger(__name__)


class OpenSearchClient:
    """OpenSearch client supporting BM25 and hybrid search with native RRF."""

    def __init__(self, host: str, settings: Settings):
        self.host = host
        self.settings = settings
        self.index_name = f"{settings.opensearch.index_name}-{settings.opensearch.chunk_index_suffix}"
        self.pipeline_name = settings.opensearch.rrf_pipeline_name

        self.client = OpenSearch(
            hosts=[host],
            use_ssl=False,
            verify_certs=False,
            ssl_show_warn=False,
        )

    def health_check(self) -> bool:
        """Check if OpenSearch cluster is healthy."""
        try:
            health = self.client.cluster.health()
            return health.get("status") in ("green", "yellow")
        except Exception as e:
            logger.error(f"OpenSearch health check failed: {e}")
            return False

    def get_index_stats(self) -> Dict:
        """Get statistics for the hybrid index."""
        try:
            if not self.client.indices.exists(index=self.index_name):
                return {"exists": False, "doc_count": 0}

            stats = self.client.count(index=self.index_name)
            return {
                "exists": True,
                "doc_count": stats.get("count", 0),
                "index_name": self.index_name,
            }
        except Exception as e:
            logger.error(f"Failed to get index stats: {e}")
            return {"exists": False, "error": str(e)}

    def setup_indices(self, force: bool = False) -> Dict[str, bool]:
        """Setup the hybrid search index and RRF pipeline."""
        return {
            "hybrid_index": self._create_hybrid_index(force),
            "rrf_pipeline": self._create_rrf_pipeline(force),
        }

    def _create_hybrid_index(self, force: bool = False) -> bool:
        """Create hybrid index for all search types."""
        try:
            if self.client.indices.exists(index=self.index_name):
                if force:
                    self.client.indices.delete(index=self.index_name)
                    logger.info(f"Deleted existing index: {self.index_name}")
                else:
                    return False

            self.client.indices.create(
                index=self.index_name,
                body=LEGAL_DOCUMENTS_CHUNKS_MAPPING,
            )
            logger.info(f"Created hybrid index: {self.index_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to create hybrid index: {e}")
            return False

    def _create_rrf_pipeline(self, force: bool = False) -> bool:
        """Create RRF search pipeline for native hybrid search."""
        try:
            try:
                existing = self.client.transport.perform_request(
                    "GET", f"/_search/pipeline/{self.pipeline_name}"
                )
                if existing and not force:
                    return False
            except Exception:
                pass

            self.client.transport.perform_request(
                "PUT",
                f"/_search/pipeline/{self.pipeline_name}",
                body=HYBRID_RRF_PIPELINE,
            )
            logger.info(f"Created RRF pipeline: {self.pipeline_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to create RRF pipeline: {e}")
            return False

    def search_unified(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
        size: int = 10,
        from_: int = 0,
        jurisdiction: Optional[str] = None,
        court: Optional[str] = None,
        document_type: Optional[str] = None,
        latest: bool = False,
        use_hybrid: bool = True,
        min_score: float = 0.0,
    ) -> Dict:
        """Unified search supporting BM25, vector, and hybrid modes."""
        try:
            if use_hybrid and query_embedding:
                return self._search_hybrid_native(
                    query, query_embedding, size, jurisdiction, court, document_type, min_score
                )
            else:
                return self._search_bm25_only(
                    query, size, from_, jurisdiction, court, document_type, latest
                )
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return {"hits": {"hits": [], "total": {"value": 0}}}

    def _search_bm25_only(
        self, query: str, size: int, from_: int,
        jurisdiction: Optional[str], court: Optional[str],
        document_type: Optional[str], latest: bool,
    ) -> Dict:
        """Pure BM25 search implementation."""
        body = QueryBuilder.build_bm25_query(
            query=query, size=size, from_=from_,
            jurisdiction=jurisdiction, court=court,
            document_type=document_type, latest=latest,
        )
        return self.client.search(index=self.index_name, body=body)

    def _search_hybrid_native(
        self, query: str, query_embedding: List[float], size: int,
        jurisdiction: Optional[str], court: Optional[str],
        document_type: Optional[str], min_score: float,
    ) -> Dict:
        """Native OpenSearch hybrid search with RRF pipeline."""
        body = QueryBuilder.build_hybrid_query(
            query=query, query_embedding=query_embedding, size=size,
            jurisdiction=jurisdiction, court=court,
            document_type=document_type, min_score=min_score,
        )
        return self.client.search(
            index=self.index_name,
            body=body,
            params={"search_pipeline": self.pipeline_name},
        )

    def search_chunks_hybrid(
        self,
        query: str,
        query_embedding: List[float],
        size: int = 10,
        jurisdiction: Optional[str] = None,
        court: Optional[str] = None,
        min_score: float = 0.0,
    ) -> Dict:
        """Hybrid search combining BM25 and vector similarity using native RRF."""
        return self._search_hybrid_native(
            query, query_embedding, size, jurisdiction, court, None, min_score
        )

    def search_chunks_vector(
        self, query_embedding: List[float], size: int = 10,
        jurisdiction: Optional[str] = None,
    ) -> Dict:
        """Pure vector search on chunks."""
        body = QueryBuilder.build_vector_query(
            query_embedding=query_embedding, size=size,
            jurisdiction=jurisdiction,
        )
        return self.client.search(index=self.index_name, body=body)

    def index_chunk(self, chunk_data: Dict[str, Any], embedding: List[float]) -> bool:
        """Index a single chunk with its embedding."""
        try:
            doc = {**chunk_data, "embedding": embedding}
            doc_id = f"{chunk_data.get('document_id', 'unknown')}_{chunk_data.get('chunk_index', 0)}"

            self.client.index(
                index=self.index_name,
                id=doc_id,
                body=doc,
            )
            return True
        except Exception as e:
            logger.error(f"Failed to index chunk: {e}")
            return False

    def bulk_index_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, int]:
        """Bulk index multiple chunks with embeddings."""
        actions = []
        for chunk in chunks:
            chunk_data = chunk["chunk_data"]
            embedding = chunk["embedding"]
            doc_id = f"{chunk_data.get('document_id', 'unknown')}_{chunk_data.get('chunk_index', 0)}"

            actions.append({"index": {"_index": self.index_name, "_id": doc_id}})
            actions.append({**chunk_data, "embedding": embedding})

        if not actions:
            return {"success": 0, "failed": 0}

        try:
            response = self.client.bulk(body=actions)
            errors = sum(1 for item in response.get("items", []) if item.get("index", {}).get("error"))
            success = len(chunks) - errors
            return {"success": success, "failed": errors}
        except Exception as e:
            logger.error(f"Bulk index failed: {e}")
            return {"success": 0, "failed": len(chunks)}

    def delete_document_chunks(self, document_id: str) -> bool:
        """Delete all chunks for a specific document."""
        try:
            self.client.delete_by_query(
                index=self.index_name,
                body={"query": {"term": {"document_id": document_id}}},
            )
            return True
        except Exception as e:
            logger.error(f"Failed to delete chunks for {document_id}: {e}")
            return False

    def get_chunks_by_document(self, document_id: str) -> List[Dict]:
        """Get all chunks for a specific document."""
        try:
            response = self.client.search(
                index=self.index_name,
                body={
                    "size": 1000,
                    "query": {"term": {"document_id": document_id}},
                    "sort": [{"chunk_index": {"order": "asc"}}],
                },
            )
            return [hit["_source"] for hit in response["hits"]["hits"]]
        except Exception as e:
            logger.error(f"Failed to get chunks for {document_id}: {e}")
            return []
