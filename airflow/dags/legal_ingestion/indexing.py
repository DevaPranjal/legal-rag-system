"""Indexing task — chunk, embed, and index legal documents to OpenSearch hybrid index."""

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from src.db.factory import make_database
from src.services.indexing.factory import make_hybrid_indexing_service
from src.services.opensearch.factory import make_opensearch_client_fresh

logger = logging.getLogger(__name__)


async def _index_documents_with_chunks(documents):
    """Async helper to index legal documents with chunking and embeddings.

    :param documents: List of LegalDocument ORM objects or dicts
    :returns: Batch indexing statistics
    """
    indexing_service = make_hybrid_indexing_service()

    documents_data = []
    for doc in documents:
        if hasattr(doc, "__dict__"):
            doc_dict = {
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
        else:
            doc_dict = doc
        documents_data.append(doc_dict)

    stats = await indexing_service.index_documents_batch(documents=documents_data, replace_existing=True)

    return stats


def index_documents_hybrid(**context):
    """Index legal documents with chunking and vector embeddings for hybrid search.

    This task:
    1. Fetches recently processed documents from PostgreSQL
    2. Chunks them into overlapping segments (600 words, 100 word overlap)
    3. Generates embeddings using Jina AI (jina-embeddings-v3, 1024-dim)
    4. Indexes chunks with embeddings into OpenSearch hybrid index
    5. Uses RRF pipeline for combined BM25 + vector search

    Reads XCom from fetch task to know how many documents were stored.
    Falls back to querying documents from the last 24 hours if no XCom data.
    """
    try:
        database = make_database()

        ti = context.get("ti")

        # Get fetch results from previous task via XCom
        fetch_results = None
        if ti:
            fetch_results = ti.xcom_pull(task_ids="fetch_daily_documents", key="fetch_results")

        with database.get_session() as session:
            from src.models.legal_document import LegalDocument

            if fetch_results and fetch_results.get("documents_stored", 0) > 0:
                # Get the most recently stored documents
                from sqlalchemy import desc

                documents = (
                    session.query(LegalDocument)
                    .order_by(desc(LegalDocument.created_at))
                    .limit(fetch_results["documents_stored"])
                    .all()
                )
            else:
                # Fallback: get documents from the last 24 hours
                cutoff_date = datetime.now(timezone.utc) - timedelta(days=1)
                documents = (
                    session.query(LegalDocument)
                    .filter(LegalDocument.created_at >= cutoff_date)
                    .all()
                )

            if not documents:
                logger.info("No documents to index for hybrid search")
                return {"documents_processed": 0, "total_chunks_created": 0}

            logger.info(f"Indexing {len(documents)} legal documents for hybrid search")

            # Run async indexing
            stats = asyncio.run(_index_documents_with_chunks(documents))

            logger.info(
                f"Hybrid indexing complete: {stats['documents_processed']} documents, "
                f"{stats['total_chunks_created']} chunks created, "
                f"{stats['total_chunks_indexed']} chunks indexed"
            )

            if ti:
                ti.xcom_push(key="hybrid_index_stats", value=stats)

            return stats

    except Exception as e:
        logger.error(f"Failed to index documents for hybrid search: {e}")
        raise


def verify_hybrid_index(**context):
    """Verify hybrid index health and get statistics.

    Checks the OpenSearch index to confirm:
    - Total number of chunks indexed
    - Number of unique legal documents
    - Average chunks per document
    - Index size on disk
    """
    try:
        opensearch_client = make_opensearch_client_fresh()

        stats = opensearch_client.client.indices.stats(index=opensearch_client.index_name)
        count = opensearch_client.client.count(index=opensearch_client.index_name)

        # Count unique documents via cardinality aggregation
        doc_count_query = {
            "aggs": {"unique_documents": {"cardinality": {"field": "document_id"}}},
            "size": 0,
        }
        doc_count_response = opensearch_client.client.search(
            index=opensearch_client.index_name, body=doc_count_query
        )
        unique_documents = doc_count_response["aggregations"]["unique_documents"]["value"]

        result = {
            "index_name": opensearch_client.index_name,
            "total_chunks": count["count"],
            "unique_documents": unique_documents,
            "avg_chunks_per_document": (count["count"] / unique_documents if unique_documents > 0 else 0),
            "index_size_mb": stats["indices"][opensearch_client.index_name]["total"]["store"]["size_in_bytes"]
            / (1024 * 1024),
        }

        logger.info(
            f"Hybrid index stats: {result['total_chunks']} chunks, "
            f"{result['unique_documents']} documents, "
            f"{result['avg_chunks_per_document']:.1f} chunks/document"
        )

        return result

    except Exception as e:
        logger.error(f"Failed to verify hybrid index: {e}")
        raise
