"""Tools for the agentic legal RAG workflow."""

import logging
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.tools import tool

from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)


async def retrieve_legal_documents(
    query: str,
    opensearch_client: OpenSearchClient,
    embeddings_client: JinaEmbeddingsClient,
    top_k: int = 5,
    jurisdiction: Optional[str] = None,
    court: Optional[str] = None,
    use_hybrid: bool = True,
) -> list:
    """Retrieve relevant legal documents using hybrid search.

    :param query: Search query
    :param opensearch_client: OpenSearch client
    :param embeddings_client: Embeddings client
    :param top_k: Number of documents to retrieve
    :param jurisdiction: Optional jurisdiction filter
    :param court: Optional court filter
    :param use_hybrid: Whether to use hybrid search
    :returns: List of document dictionaries
    """
    try:
        query_embedding = await embeddings_client.embed_query(query)

        response = opensearch_client.search_unified(
            query=query,
            query_embedding=query_embedding,
            size=top_k,
            jurisdiction=jurisdiction,
            court=court,
            use_hybrid=use_hybrid,
        )

        hits = response.get("hits", {}).get("hits", [])
        documents = []
        for hit in hits:
            source = hit.get("_source", {})
            documents.append({
                "chunk_text": source.get("chunk_text", ""),
                "title": source.get("title", "Unknown"),
                "document_id": source.get("document_id", ""),
                "court": source.get("court", ""),
                "jurisdiction": source.get("jurisdiction", ""),
                "date_filed": source.get("date_filed", ""),
                "section_title": source.get("section_title", ""),
                "source_url": source.get("source_url", "") or source.get("url", ""),
                "score": hit.get("_score", 0.0),
            })

        logger.info(f"Retrieved {len(documents)} documents for query: {query[:50]}...")
        return documents

    except Exception as e:
        logger.error(f"Document retrieval failed: {e}")
        return []


def create_retriever_tool(
    opensearch_client: OpenSearchClient,
    embeddings_client: JinaEmbeddingsClient,
    top_k: int = 5,
    use_hybrid: bool = True,
):
    """Create a retriever tool that wraps OpenSearch service.

    :param opensearch_client: Existing OpenSearch service
    :param embeddings_client: Existing Jina embeddings service
    :param top_k: Number of chunks to retrieve
    :param use_hybrid: Use hybrid search (BM25 + vector)
    :returns: LangChain tool for retrieving legal documents
    """

    @tool
    async def retrieve_legal_documents(query: str) -> List[Document]:
        """Search and return relevant legal documents from court opinions.

        Use this tool when the user asks about:
        - Legal concepts, principles, or definitions
        - Court cases, rulings, or precedents
        - Statutes, laws, or regulations
        - Legal procedures or processes
        - Rights, obligations, or liabilities

        :param query: The search query describing what legal documents to find
        :returns: List of relevant legal document excerpts with metadata
        """
        logger.info(f"Retrieving legal documents for query: {query[:100]}...")
        logger.debug(f"Search mode: {'hybrid' if use_hybrid else 'bm25'}, top_k: {top_k}")

        # Check if index exists and has documents
        index_stats = opensearch_client.get_index_stats()
        if not index_stats.get("exists"):
            logger.warning("OpenSearch index does not exist - no documents to search")
            return []
        if index_stats.get("doc_count", 0) == 0:
            logger.warning("OpenSearch index is empty - no documents indexed yet")
            return []

        # Generate query embedding
        logger.debug("Generating query embedding")
        query_embedding = await embeddings_client.embed_query(query)
        logger.debug(f"Generated embedding with {len(query_embedding)} dimensions")

        # Search using OpenSearch
        logger.debug("Searching OpenSearch")
        search_results = opensearch_client.search_unified(
            query=query,
            query_embedding=query_embedding,
            size=top_k,
            use_hybrid=use_hybrid,
        )

        # Convert SearchHit to LangChain Document
        documents = []
        hits = search_results.get("hits", {}).get("hits", [])
        logger.info(f"Found {len(hits)} documents from OpenSearch")

        for hit in hits:
            source = hit.get("_source", {})
            doc = Document(
                page_content=source.get("chunk_text", ""),
                metadata={
                    "document_id": source.get("document_id", ""),
                    "title": source.get("title", ""),
                    "court": source.get("court", ""),
                    "jurisdiction": source.get("jurisdiction", ""),
                    "date_filed": source.get("date_filed", ""),
                    "section_title": source.get("section_title", ""),
                    "score": hit.get("_score", 0.0),
                    "source_url": source.get("source_url", "") or source.get("url", ""),
                    "search_mode": "hybrid" if use_hybrid else "bm25",
                    "top_k": top_k,
                },
            )
            documents.append(doc)

        logger.debug(f"Converted {len(documents)} hits to LangChain Documents")
        logger.info(f"Retrieved {len(documents)} legal documents successfully")

        return documents

    return retrieve_legal_documents
