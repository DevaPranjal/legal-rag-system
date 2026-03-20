"""Common utilities and cached services for legal ingestion DAG tasks."""

import logging
import sys
from functools import lru_cache
from typing import Any, Tuple

sys.path.insert(0, "/opt/airflow")

from src.db.factory import make_database
from src.services.legal.factory import make_legal_client
from src.services.metadata_fetcher import make_metadata_fetcher
from src.services.opensearch.factory import make_opensearch_client
from src.services.pdf_parser.factory import make_pdf_parser_service

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_cached_services() -> Tuple[Any, Any, Any, Any, Any]:
    """Get cached service instances using lru_cache for automatic memoization.

    All service instances are created once and reused across tasks in the same
    Airflow worker process. This avoids repeatedly initializing expensive
    connections (DB, OpenSearch, etc.) for each task.

    :returns: Tuple of (legal_client, pdf_parser, database, metadata_fetcher, opensearch_client)
    """
    logger.info("Initializing services (cached with lru_cache)")

    # Initialize core services
    legal_client = make_legal_client()
    pdf_parser = make_pdf_parser_service()
    database = make_database()
    opensearch_client = make_opensearch_client()

    # Create metadata fetcher with dependencies
    metadata_fetcher = make_metadata_fetcher(legal_client, pdf_parser)

    logger.info("All services initialized and cached with lru_cache")
    return legal_client, pdf_parser, database, metadata_fetcher, opensearch_client
