"""Fetching task — fetch legal documents from CourtListener and store to PostgreSQL."""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Optional

from .common import get_cached_services

logger = logging.getLogger(__name__)


async def run_legal_ingestion_pipeline(
    date_after: str,
    date_before: str,
    process_documents: bool = True,
) -> dict:
    """Async wrapper for the legal document ingestion pipeline.

    :param date_after: Fetch documents after this date (YYYY-MM-DD format)
    :param date_before: Fetch documents before this date (YYYY-MM-DD format)
    :param process_documents: Whether to download and process PDFs/HTML
    :returns: Dictionary with ingestion statistics
    """
    legal_client, _, database, metadata_fetcher, _ = get_cached_services()

    max_results = legal_client.max_results
    logger.info(f"Using default max_results from config: {max_results}")

    with database.get_session() as session:
        return await metadata_fetcher.fetch_and_process_documents(
            max_results=max_results,
            date_after=date_after,
            date_before=date_before,
            process_documents=process_documents,
            store_to_db=True,
            db_session=session,
        )


def fetch_daily_documents(**context):
    """Fetch daily legal documents from CourtListener and store in PostgreSQL.

    This task:
    1. Determines the target date (defaults to yesterday)
    2. Fetches court opinions from CourtListener API
    3. Downloads and processes PDFs/HTML documents
    4. Stores metadata and parsed content in PostgreSQL

    Note: OpenSearch indexing is handled by a separate dedicated task.
    """
    logger.info("Starting daily legal document fetching task")

    execution_date = context.get("execution_date")
    if execution_date:
        target_dt = execution_date - timedelta(days=1)
        target_date = target_dt.strftime("%Y-%m-%d")
    else:
        yesterday = datetime.now() - timedelta(days=1)
        target_date = yesterday.strftime("%Y-%m-%d")

    logger.info(f"Fetching legal documents for date: {target_date}")

    # Use target_date + 1 day as the end bound because CourtListener
    # stores timezone-aware datetimes (US Pacific). Querying
    # gte=2026-03-03 & lte=2026-03-03 can miss documents created
    # later that same day. Using lte=next_day captures the full day.
    next_day = (datetime.strptime(target_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

    results = asyncio.run(
        run_legal_ingestion_pipeline(
            date_after=target_date,
            date_before=next_day,
            process_documents=True,
        )
    )

    logger.info(
        f"Daily fetch complete: {results['documents_fetched']} documents fetched, "
        f"{results['documents_stored']} stored for {target_date}"
    )

    results["date"] = target_date
    ti = context.get("ti")
    if ti:
        ti.xcom_push(key="fetch_results", value=results)

    return results
