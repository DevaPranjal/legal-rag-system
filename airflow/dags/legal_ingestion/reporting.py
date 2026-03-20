"""Reporting task — generate daily ingestion report from all task results."""

import json
import logging
from datetime import datetime

from .common import get_cached_services

logger = logging.getLogger(__name__)


def generate_daily_report(**context):
    """Generate a daily report of the legal document ingestion pipeline results.

    Collects statistics from all previous tasks via XCom and generates a
    comprehensive summary report including:
    - Fetch statistics (documents fetched, stored, target date)
    - Indexing statistics (chunks created, embedded, indexed)
    - Database totals (total legal documents in PostgreSQL)
    - OpenSearch index stats (total chunks, unique documents, index size)
    """
    logger.info("Generating daily legal ingestion report")

    ti = context.get("ti")
    if not ti:
        logger.warning("No task instance available, generating basic report")
        return {"status": "basic_report", "message": "No task instance for XCom data"}

    # Pull results from previous tasks
    fetch_stats = ti.xcom_pull(task_ids="fetch_daily_documents", key="fetch_results") or {}
    hybrid_stats = ti.xcom_pull(task_ids="index_documents_hybrid", key="hybrid_index_stats") or {}

    report = {
        "execution_date": context.get("execution_date", datetime.now()).isoformat(),
        "fetch_statistics": {
            "documents_fetched": fetch_stats.get("documents_fetched", 0),
            "documents_processed": fetch_stats.get("documents_processed", 0),
            "documents_stored": fetch_stats.get("documents_stored", 0),
            "target_date": fetch_stats.get("date", "unknown"),
            "errors": fetch_stats.get("errors", 0),
        },
        "indexing_statistics": {
            "documents_processed": hybrid_stats.get("documents_processed", 0),
            "chunks_created": hybrid_stats.get("total_chunks_created", 0),
            "chunks_indexed": hybrid_stats.get("total_chunks_indexed", 0),
            "embeddings_generated": hybrid_stats.get("total_embeddings_generated", 0),
            "indexing_errors": hybrid_stats.get("total_errors", 0),
        },
        "pipeline_status": "success" if fetch_stats and hybrid_stats else "partial",
    }

    # Add database and OpenSearch statistics
    try:
        _legal_client, _pdf_parser, database, _metadata_fetcher, opensearch_client = get_cached_services()

        # Total documents in PostgreSQL
        with database.get_session() as session:
            from sqlalchemy import func
            from src.models.legal_document import LegalDocument

            total_documents = session.query(func.count(LegalDocument.id)).scalar()
            total_processed = (
                session.query(func.count(LegalDocument.id))
                .filter(LegalDocument.pdf_processed == True)  # noqa: E712
                .scalar()
            )
            report["database_statistics"] = {
                "total_documents": total_documents,
                "total_processed": total_processed,
            }

        # OpenSearch index stats
        if opensearch_client.health_check():
            try:
                stats_response = opensearch_client.client.indices.stats(index=opensearch_client.index_name)
                count_response = opensearch_client.client.count(index=opensearch_client.index_name)
                index_stats = stats_response["indices"][opensearch_client.index_name]["total"]

                # Count unique documents
                doc_count_query = {
                    "aggs": {"unique_documents": {"cardinality": {"field": "document_id"}}},
                    "size": 0,
                }
                doc_count_response = opensearch_client.client.search(
                    index=opensearch_client.index_name, body=doc_count_query
                )
                unique_documents = doc_count_response["aggregations"]["unique_documents"]["value"]

                report["opensearch_statistics"] = {
                    "index_name": opensearch_client.index_name,
                    "total_chunks": count_response["count"],
                    "unique_documents": unique_documents,
                    "index_size_mb": round(index_stats["store"]["size_in_bytes"] / (1024 * 1024), 2),
                }
            except Exception as stats_error:
                logger.error(f"Failed to get OpenSearch statistics: {stats_error}")
                report["opensearch_statistics"] = {
                    "index_name": opensearch_client.index_name,
                    "error": str(stats_error),
                }

    except Exception as e:
        logger.error(f"Failed to get statistics: {e}")
        report["error"] = str(e)

    # Log the report
    logger.info("=" * 60)
    logger.info("DAILY LEGAL INGESTION REPORT")
    logger.info("=" * 60)
    logger.info(json.dumps(report, indent=2, default=str))
    logger.info("=" * 60)

    ti.xcom_push(key="daily_report", value=report)

    return report
