"""Shared utilities for agent nodes."""

import logging
from typing import Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ..models import ReasoningStep, SourceItem, ToolArtefact

logger = logging.getLogger(__name__)


def format_sources_for_display(documents: List[Dict]) -> List[Dict]:
    """Format document sources for API response display.

    :param documents: List of document dictionaries
    :returns: List of formatted source dictionaries
    """
    sources = []
    seen_ids = set()

    for doc in documents:
        doc_id = doc.get("document_id", "")
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)

        sources.append({
            "title": doc.get("title", "Unknown"),
            "document_id": doc_id,
            "court": doc.get("court", ""),
            "jurisdiction": doc.get("jurisdiction", ""),
            "date_filed": doc.get("date_filed", ""),
            "section": doc.get("section_title", ""),
            "score": round(doc.get("score", 0.0), 4),
        })

    return sources


def extract_sources_from_documents(documents: List[Dict]) -> List[SourceItem]:
    """Extract SourceItem objects from document dictionaries.

    :param documents: List of document dictionaries from search
    :returns: List of SourceItem objects
    """
    sources = []
    seen_ids = set()

    for doc in documents:
        doc_id = doc.get("document_id", "")
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)

        source = SourceItem(
            document_id=doc_id,
            title=doc.get("title", "Unknown"),
            court=doc.get("court", ""),
            jurisdiction=doc.get("jurisdiction", ""),
            date_filed=doc.get("date_filed"),
            url=doc.get("source_url", ""),
            relevance_score=doc.get("score", 0.0),
        )
        sources.append(source)

    return sources


def extract_tool_artefacts(messages: List) -> List[ToolArtefact]:
    """Extract tool artifacts from messages.

    :param messages: List of messages from graph state
    :returns: List of ToolArtefact objects
    """
    artefacts = []

    for msg in messages:
        if isinstance(msg, ToolMessage):
            artefact = ToolArtefact(
                tool_name=getattr(msg, "name", "unknown"),
                tool_call_id=getattr(msg, "tool_call_id", ""),
                content=msg.content,
                metadata={},
            )
            artefacts.append(artefact)

    return artefacts


def create_reasoning_step(
    step_name: str,
    description: str,
    metadata: Optional[Dict] = None,
) -> ReasoningStep:
    """Create a reasoning step record.

    :param step_name: Name of the step/node
    :param description: Human-readable description
    :param metadata: Additional metadata
    :returns: ReasoningStep object
    """
    return ReasoningStep(
        step_name=step_name,
        description=description,
        metadata=metadata or {},
    )


def filter_messages(messages: List) -> List[AIMessage | HumanMessage]:
    """Filter messages to include only HumanMessage and AIMessage types.

    Excludes tool messages and other internal message types.

    :param messages: List of messages to filter
    :returns: Filtered list of messages
    """
    return [msg for msg in messages if isinstance(msg, (HumanMessage, AIMessage))]


def get_latest_query(messages: List) -> str:
    """Get the latest user query from messages.

    :param messages: List of messages
    :returns: Latest query text
    :raises ValueError: If no user query found
    """
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content

    raise ValueError("No user query found in messages")


def get_latest_context(messages: List) -> str:
    """Get the latest context from tool messages, formatted with source labels.

    Parses LangChain Document objects from ToolMessage content and formats
    each chunk with [Source: title | Section: section | Court: court] labels
    so the LLM can cite specific sources in its answer.

    :param messages: List of messages
    :returns: Formatted context text with source labels, or empty string
    """
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            content = msg.content if hasattr(msg, "content") else ""
            if not content:
                return ""

            # If content is already a plain string (e.g. from serialization),
            # try to parse it as a list of Document-like objects
            if isinstance(content, str):
                # Try to parse as a list of document dicts
                try:
                    import ast
                    parsed = ast.literal_eval(content)
                    if isinstance(parsed, list):
                        return _format_documents_with_labels(parsed)
                except (ValueError, SyntaxError):
                    pass
                # Already a string — return as-is
                return content
            elif isinstance(content, list):
                return _format_documents_with_labels(content)
            else:
                return str(content)

    return ""


def _format_documents_with_labels(documents: list) -> str:
    """Format a list of Document-like objects with source labels.

    :param documents: List of Document objects or dicts
    :returns: Formatted context string with source attribution per chunk
    """
    formatted_chunks = []

    for doc in documents:
        # Handle LangChain Document objects
        if hasattr(doc, "page_content") and hasattr(doc, "metadata"):
            text = doc.page_content
            meta = doc.metadata
        elif isinstance(doc, dict):
            text = doc.get("page_content", doc.get("chunk_text", ""))
            meta = doc.get("metadata", doc)
        else:
            text = str(doc)
            meta = {}

        title = meta.get("title", "Unknown")
        section = meta.get("section_title", "N/A")
        court = meta.get("court", "")
        source_url = meta.get("source_url", "")

        # Build label
        label_parts = [f"Source: {title}"]
        if section and section != "N/A":
            label_parts.append(f"Section: {section}")
        if court:
            label_parts.append(f"Court: {court}")
        if source_url:
            label_parts.append(f"URL: {source_url}")

        label = " | ".join(label_parts)
        formatted_chunks.append(f"[{label}]\n{text}")

    return "\n\n---\n\n".join(formatted_chunks)

