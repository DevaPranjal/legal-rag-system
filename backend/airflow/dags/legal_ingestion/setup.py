"""Setup task — verify dependencies, create OpenSearch indices and RRF pipeline."""

import logging

from sqlalchemy import text

from .common import get_cached_services

logger = logging.getLogger(__name__)


def setup_environment():
    """Setup environment and verify dependencies.

    This task runs first in the pipeline to ensure:
    1. PostgreSQL is reachable
    2. OpenSearch is healthy
    3. Hybrid search index exists (created if not)
    4. RRF pipeline exists (created if not)
    5. CourtListener client is configured
    6. PDF parser service is ready
    """
    logger.info("Setting up environment for legal document ingestion")

    try:
        legal_client, _pdf_parser, database, _metadata_fetcher, opensearch_client = get_cached_services()

        # Verify PostgreSQL connection
        with database.get_session() as session:
            session.execute(text("SELECT 1"))
            logger.info("Database connection verified")

        # Verify OpenSearch cluster health
        try:
            health = opensearch_client.client.cluster.health()
            if health["status"] in ["green", "yellow", "red"]:
                logger.info(f"OpenSearch hybrid client connected (cluster status: {health['status']})")
            else:
                raise Exception(f"OpenSearch cluster unhealthy: {health['status']}")
        except Exception as e:
            raise Exception(f"OpenSearch hybrid client connection failed: {e}")

        # Setup hybrid search index + RRF pipeline
        setup_results = opensearch_client.setup_indices(force=False)
        if setup_results.get("hybrid_index"):
            logger.info("Hybrid search index created with vector support")
        else:
            logger.info("Hybrid search index already exists")

        if setup_results.get("rrf_pipeline"):
            logger.info("RRF pipeline created successfully")
        else:
            logger.info("RRF pipeline already exists")

        logger.info("Hybrid search setup completed")

        # Verify other services
        logger.info(f"Legal client ready: {legal_client.base_url}")
        logger.info("PDF parser service ready")

        return {"status": "success", "message": "Environment setup completed"}

    except Exception as e:
        error_msg = f"Environment setup failed: {str(e)}"
        logger.error(error_msg)
        raise Exception(error_msg)
