"""Document catalog endpoints - browse and explore indexed documents."""

import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from src.dependencies import OpenSearchDep, LegalClientDep

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/catalog", tags=["catalog"])


class DocumentSummary(BaseModel):
    """Summary of an indexed document."""
    document_id: str
    title: str
    court: Optional[str] = None
    jurisdiction: Optional[str] = None
    date_filed: Optional[str] = None
    chunk_count: int = 0
    source_url: Optional[str] = None


class CatalogStats(BaseModel):
    """Statistics about the document catalog."""
    total_documents: int
    total_chunks: int
    courts: List[dict] = Field(default_factory=list)
    jurisdictions: List[dict] = Field(default_factory=list)
    date_range: dict = Field(default_factory=dict)


class CatalogResponse(BaseModel):
    """Response for catalog listing."""
    documents: List[DocumentSummary]
    total: int
    page: int
    page_size: int


class CourtListenerSearchResult(BaseModel):
    """Result from CourtListener search."""
    opinion_id: str
    title: str
    court: Optional[str] = None
    date_filed: Optional[str] = None
    summary: Optional[str] = None
    source_url: str
    is_indexed: bool = False


class OnDemandSearchResponse(BaseModel):
    """Response for on-demand CourtListener search."""
    query: str
    results: List[CourtListenerSearchResult]
    total_found: int
    message: str


@router.get("/stats", response_model=CatalogStats)
async def get_catalog_stats(
    opensearch_client: OpenSearchDep,
):
    """
    Get statistics about the indexed document catalog.

    Returns counts of documents, chunks, courts, and jurisdictions.
    """
    try:
        # Get total counts and aggregations
        response = opensearch_client.client.search(
            index=opensearch_client.index_name,
            body={
                "size": 0,
                "aggs": {
                    "unique_documents": {
                        "cardinality": {"field": "document_id"}
                    },
                    "courts": {
                        "terms": {"field": "court", "size": 50}
                    },
                    "jurisdictions": {
                        "terms": {"field": "jurisdiction", "size": 50}
                    },
                    "date_range": {
                        "stats": {"field": "date_filed"}
                    }
                }
            }
        )

        aggs = response.get("aggregations", {})
        total_chunks = response.get("hits", {}).get("total", {}).get("value", 0)

        return CatalogStats(
            total_documents=aggs.get("unique_documents", {}).get("value", 0),
            total_chunks=total_chunks,
            courts=[
                {"name": bucket["key"], "count": bucket["doc_count"]}
                for bucket in aggs.get("courts", {}).get("buckets", [])
            ],
            jurisdictions=[
                {"name": bucket["key"], "count": bucket["doc_count"]}
                for bucket in aggs.get("jurisdictions", {}).get("buckets", [])
            ],
            date_range={
                "min": aggs.get("date_range", {}).get("min_as_string"),
                "max": aggs.get("date_range", {}).get("max_as_string"),
            }
        )

    except Exception as e:
        logger.error(f"Failed to get catalog stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get catalog stats: {str(e)}")


@router.get("/documents", response_model=CatalogResponse)
async def list_documents(
    opensearch_client: OpenSearchDep,
    page: int = Query(default=1, ge=1, description="Page number"),
    page_size: int = Query(default=20, ge=1, le=100, description="Items per page"),
    court: Optional[str] = Query(default=None, description="Filter by court"),
    jurisdiction: Optional[str] = Query(default=None, description="Filter by jurisdiction"),
    search: Optional[str] = Query(default=None, description="Search in titles"),
):
    """
    List all indexed documents with pagination and filtering.

    Returns document summaries with metadata and chunk counts.
    """
    try:
        # Build query
        must_clauses = []
        if court:
            must_clauses.append({"term": {"court": court}})
        if jurisdiction:
            must_clauses.append({"term": {"jurisdiction": jurisdiction}})
        if search:
            must_clauses.append({"match": {"title": search}})

        query = {"match_all": {}} if not must_clauses else {"bool": {"must": must_clauses}}

        # Aggregate by document_id to get unique documents
        response = opensearch_client.client.search(
            index=opensearch_client.index_name,
            body={
                "size": 0,
                "query": query,
                "aggs": {
                    "documents": {
                        "terms": {
                            "field": "document_id",
                            "size": 10000,  # Get all unique docs
                            "order": {"_key": "desc"}
                        },
                        "aggs": {
                            "doc_info": {
                                "top_hits": {
                                    "size": 1,
                                    "_source": ["title", "court", "jurisdiction", "date_filed", "source_url"]
                                }
                            }
                        }
                    }
                }
            }
        )

        buckets = response.get("aggregations", {}).get("documents", {}).get("buckets", [])
        total = len(buckets)

        # Paginate
        start = (page - 1) * page_size
        end = start + page_size
        page_buckets = buckets[start:end]

        documents = []
        for bucket in page_buckets:
            doc_id = bucket["key"]
            chunk_count = bucket["doc_count"]

            # Get document info from top hit
            hits = bucket.get("doc_info", {}).get("hits", {}).get("hits", [])
            if hits:
                source = hits[0].get("_source", {})
                documents.append(DocumentSummary(
                    document_id=doc_id,
                    title=source.get("title", doc_id),
                    court=source.get("court"),
                    jurisdiction=source.get("jurisdiction"),
                    date_filed=source.get("date_filed"),
                    chunk_count=chunk_count,
                    source_url=source.get("source_url"),
                ))

        return CatalogResponse(
            documents=documents,
            total=total,
            page=page,
            page_size=page_size,
        )

    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {str(e)}")


@router.get("/documents/{document_id}")
async def get_document_details(
    document_id: str,
    opensearch_client: OpenSearchDep,
):
    """
    Get detailed information about a specific document including all chunks.
    """
    try:
        response = opensearch_client.client.search(
            index=opensearch_client.index_name,
            body={
                "size": 100,
                "query": {"term": {"document_id": document_id}},
                "sort": [{"chunk_id": "asc"}],
                "_source": ["title", "court", "jurisdiction", "date_filed", "source_url",
                           "chunk_text", "chunk_id", "section_title"]
            }
        )

        hits = response.get("hits", {}).get("hits", [])
        if not hits:
            raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

        # Get metadata from first chunk
        first_source = hits[0].get("_source", {})

        chunks = [
            {
                "chunk_id": hit["_source"].get("chunk_id"),
                "section_title": hit["_source"].get("section_title"),
                "text_preview": hit["_source"].get("chunk_text", "")[:300] + "..."
            }
            for hit in hits
        ]

        return {
            "document_id": document_id,
            "title": first_source.get("title"),
            "court": first_source.get("court"),
            "jurisdiction": first_source.get("jurisdiction"),
            "date_filed": first_source.get("date_filed"),
            "source_url": first_source.get("source_url"),
            "chunk_count": len(hits),
            "chunks": chunks,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get document details: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get document: {str(e)}")


@router.get("/courts")
async def list_courts(
    opensearch_client: OpenSearchDep,
):
    """
    List all courts with document counts.
    """
    try:
        response = opensearch_client.client.search(
            index=opensearch_client.index_name,
            body={
                "size": 0,
                "aggs": {
                    "courts": {
                        "terms": {"field": "court", "size": 100},
                        "aggs": {
                            "unique_docs": {
                                "cardinality": {"field": "document_id"}
                            }
                        }
                    }
                }
            }
        )

        buckets = response.get("aggregations", {}).get("courts", {}).get("buckets", [])
        return {
            "courts": [
                {
                    "name": bucket["key"],
                    "document_count": bucket.get("unique_docs", {}).get("value", 0),
                    "chunk_count": bucket["doc_count"]
                }
                for bucket in buckets
            ]
        }

    except Exception as e:
        logger.error(f"Failed to list courts: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search-courtlistener", response_model=OnDemandSearchResponse)
async def search_courtlistener_on_demand(
    query: str = Query(..., min_length=3, description="Search query"),
    max_results: int = Query(default=10, ge=1, le=25, description="Max results"),
    court: Optional[str] = Query(default=None, description="Court filter (e.g., 'scotus', 'ca9')"),
    legal_client: LegalClientDep = None,
    opensearch_client: OpenSearchDep = None,
):
    """
    Search CourtListener API on-demand for documents not in our index.

    This allows users to find and potentially request indexing of new documents
    when their query doesn't match existing indexed content.

    Note: This does NOT automatically index the results. It just shows what's
    available on CourtListener that could be added.
    """
    try:
        # First, check if we have local results
        local_doc_ids = set()
        try:
            local_response = opensearch_client.client.search(
                index=opensearch_client.index_name,
                body={
                    "size": 0,
                    "query": {"match": {"chunk_text": query}},
                    "aggs": {
                        "docs": {"terms": {"field": "document_id", "size": 100}}
                    }
                }
            )
            local_doc_ids = {
                bucket["key"]
                for bucket in local_response.get("aggregations", {}).get("docs", {}).get("buckets", [])
            }
        except Exception as e:
            logger.warning(f"Failed to check local index: {e}")

        # Search CourtListener
        opinions = await legal_client.fetch_opinions(
            max_results=max_results,
            court=court,
        )

        results = []
        for opinion in opinions:
            is_indexed = opinion.document_id in local_doc_ids
            results.append(CourtListenerSearchResult(
                opinion_id=opinion.document_id,
                title=opinion.title,
                court=opinion.court,
                date_filed=opinion.date_filed,
                summary=opinion.summary[:200] + "..." if opinion.summary else None,
                source_url=opinion.source_url,
                is_indexed=is_indexed,
            ))

        indexed_count = sum(1 for r in results if r.is_indexed)
        new_count = len(results) - indexed_count

        message = f"Found {len(results)} documents. {indexed_count} already indexed, {new_count} available for indexing."

        return OnDemandSearchResponse(
            query=query,
            results=results,
            total_found=len(results),
            message=message,
        )

    except Exception as e:
        logger.error(f"CourtListener search failed: {e}")
        raise HTTPException(status_code=500, detail=f"CourtListener search failed: {str(e)}")
