"""Process tool results node - extracts sources from retrieved documents."""

import logging
from typing import Dict, List

from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime

from ..context import Context
from ..models import SourceItem
from ..state import AgentState

logger = logging.getLogger(__name__)


async def ainvoke_process_tool_results_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, List[SourceItem]]:
    """Process tool results and extract sources.

    This node runs after the ToolNode and extracts SourceItem objects
    from the Document objects returned by the retrieval tool.

    :param state: Current agent state
    :param runtime: Runtime context
    :returns: Dictionary with relevant_sources populated
    """
    logger.info("NODE: process_tool_results")

    messages = state["messages"]
    sources = []
    seen_ids = set()

    # Find the most recent ToolMessage (from tool_retrieve node)
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            # The tool returns a list of Document objects
            # Documents have metadata with source_url, title, court, etc.
            try:
                documents = msg.content
                if isinstance(documents, list):
                    for doc in documents:
                        # Check if it's a Document object with metadata attribute
                        if hasattr(doc, 'metadata'):
                            metadata = doc.metadata
                        elif isinstance(doc, dict):
                            # Fallback for dict representation
                            metadata = doc
                        else:
                            logger.warning(f"Unexpected document type: {type(doc)}")
                            continue

                        doc_id = metadata.get("document_id", "")

                        if doc_id and doc_id not in seen_ids:
                            seen_ids.add(doc_id)
                            source_url = metadata.get("source_url", "") or metadata.get("url", "")

                            source = SourceItem(
                                document_id=doc_id,
                                title=metadata.get("title", "Unknown"),
                                court=metadata.get("court", ""),
                                jurisdiction=metadata.get("jurisdiction", ""),
                                date_filed=metadata.get("date_filed"),
                                url=source_url,
                                relevance_score=metadata.get("score", 0.0),
                            )
                            sources.append(source)
                            logger.debug(f"Extracted source: {doc_id[:20]}... with URL: {source_url[:50] if source_url else 'N/A'}")
            except Exception as e:
                logger.error(f"Failed to extract sources from tool message: {e}")
            break  # Only process the most recent tool message

    logger.info(f"Extracted {len(sources)} sources from tool results")
    return {"relevant_sources": sources}
