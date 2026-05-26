"""Factory for AgenticLegalRAGService."""

from typing import Optional

from src.services.agents.agentic_rag import AgenticLegalRAGService
from src.services.agents.config import GraphConfig
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.langfuse.client import LangfuseTracer
from src.services.groq.client import GroqClient
from src.services.opensearch.client import OpenSearchClient


def make_agentic_rag_service(
    opensearch_client: OpenSearchClient,
    groq_client: GroqClient,
    embeddings_client: JinaEmbeddingsClient,
    langfuse_tracer: Optional[LangfuseTracer] = None,
    graph_config: Optional[GraphConfig] = None,
) -> AgenticLegalRAGService:
    """Create AgenticLegalRAGService instance.

    :param opensearch_client: OpenSearch client for document search
    :param groq_client: Groq client for LLM generation
    :param embeddings_client: Jina embeddings client
    :param langfuse_tracer: Optional Langfuse tracer for observability
    :param graph_config: Optional graph configuration
    :returns: Configured AgenticLegalRAGService instance
    """
    return AgenticLegalRAGService(
        opensearch_client=opensearch_client,
        groq_client=groq_client,
        embeddings_client=embeddings_client,
        langfuse_tracer=langfuse_tracer,
        graph_config=graph_config,
    )
