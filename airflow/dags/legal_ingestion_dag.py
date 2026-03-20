"""Legal Document Ingestion DAG.

Daily pipeline: setup → fetch from CourtListener → chunk & embed → hybrid OpenSearch indexing → report → cleanup

This DAG follows the exact same modular pattern as the ArXiv Paper Curator:
- Modular task files in legal_ingestion/ package
- lru_cache for service instances
- XCom for inter-task communication
- Async processing for I/O-bound operations
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from legal_ingestion.fetching import fetch_daily_documents
from legal_ingestion.indexing import index_documents_hybrid, verify_hybrid_index
from legal_ingestion.reporting import generate_daily_report

# Import task functions from modular structure
from legal_ingestion.setup import setup_environment

# Default DAG arguments
default_args = {
    "owner": "legal-rag",
    "depends_on_past": False,
    "start_date": datetime(2025, 8, 8),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=30),
    "catchup": False,
}

# Create the DAG
dag = DAG(
    "legal_document_ingestion",
    default_args=default_args,
    description="Daily legal document pipeline: fetch from CourtListener → store to PostgreSQL → chunk & embed → hybrid OpenSearch indexing",
    schedule="0 6 * * 1-5",  # Monday-Friday at 6 AM UTC
    max_active_runs=1,
    catchup=False,
    tags=["legal", "court-opinions", "ingestion", "hybrid-search", "embeddings", "chunks"],
)

# ============================================================
# Task definitions
# ============================================================

# 1. Setup: verify DB, OpenSearch, create indices and RRF pipeline
setup_task = PythonOperator(
    task_id="setup_environment",
    python_callable=setup_environment,
    dag=dag,
)

# 2. Fetch: download court opinions from CourtListener, parse, store to PostgreSQL
fetch_task = PythonOperator(
    task_id="fetch_daily_documents",
    python_callable=fetch_daily_documents,
    dag=dag,
)

# 3. Index: chunk documents, generate Jina embeddings, bulk index to OpenSearch
index_hybrid_task = PythonOperator(
    task_id="index_documents_hybrid",
    python_callable=index_documents_hybrid,
    dag=dag,
)

# 4. Report: aggregate statistics from all tasks into a daily report
report_task = PythonOperator(
    task_id="generate_daily_report",
    python_callable=generate_daily_report,
    dag=dag,
)

# 5. Cleanup: remove cached documents older than 30 days to manage disk space
cleanup_task = BashOperator(
    task_id="cleanup_temp_files",
    bash_command="""
    echo "Cleaning up temporary legal document files..."
    # Remove cached PDFs older than 30 days
    find /tmp -name "*.pdf" -type f -mtime +30 -delete 2>/dev/null || true
    # Remove cached HTML files older than 30 days
    find /tmp -name "*.html" -type f -mtime +30 -delete 2>/dev/null || true
    # Remove cached documents from the download directory
    find /opt/airflow/data/legal_docs -name "*.pdf" -type f -mtime +30 -delete 2>/dev/null || true
    find /opt/airflow/data/legal_docs -name "*.html" -type f -mtime +30 -delete 2>/dev/null || true
    echo "Cleanup completed"
    """,
    dag=dag,
)

# ============================================================
# Task dependencies
# ============================================================
# Pipeline: setup -> fetch -> hybrid index -> report -> cleanup
setup_task >> fetch_task >> index_hybrid_task >> report_task >> cleanup_task
