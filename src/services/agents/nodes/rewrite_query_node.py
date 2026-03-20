"""Rewrite query node - rewrites query for better retrieval."""

import logging
import time
from typing import Dict

from langgraph.runtime import Runtime

from ..context import Context
from ..models import RewrittenQuery
from ..prompts import REWRITE_QUERY_PROMPT
from ..state import AgentState
from .utils import get_latest_query

logger = logging.getLogger(__name__)


async def ainvoke_rewrite_query_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, str]:
    """Rewrite the query to improve retrieval results using LLM.

    This function uses an LLM to rewrite the user's query with better
    legal terminology for improved document retrieval.

    :param state: Current agent state
    :param runtime: Runtime context
    :returns: Dictionary with rewritten_query
    """
    logger.info("NODE: rewrite_query")
    start_time = time.time()

    original_query = state.get("original_query") or get_latest_query(state["messages"])
    logger.info(f"Rewriting query: {original_query[:80]}...")

    # Create span for query rewriting
    span = None
    if runtime.context.langfuse_enabled and runtime.context.trace:
        try:
            span = runtime.context.langfuse_tracer.create_span(
                trace=runtime.context.trace,
                name="query_rewriting",
                input_data={
                    "original_query": original_query,
                    "retrieval_attempts": state.get("retrieval_attempts", 0),
                },
                metadata={
                    "node": "rewrite_query",
                    "model": runtime.context.model_name,
                },
            )
            logger.debug("Created Langfuse span for query rewriting")
        except Exception as e:
            logger.warning(f"Failed to create span for rewrite_query node: {e}")

    try:
        # Create rewrite prompt from template
        rewrite_prompt = REWRITE_QUERY_PROMPT.format(query=original_query)

        # Get LLM from runtime context
        llm = runtime.context.ollama_client.get_langchain_model(
            model=runtime.context.model_name,
            temperature=0.3,  # Slightly higher temperature for creativity
        )

        # Create structured output LLM for rewriting
        structured_llm = llm.with_structured_output(RewrittenQuery)

        # Invoke LLM for query rewriting
        logger.info("Invoking LLM for query rewriting")
        response = await structured_llm.ainvoke(rewrite_prompt)

        rewritten = response.rewritten_query.strip()
        if not rewritten or len(rewritten) < 5:
            rewritten = original_query  # Fallback to original

        logger.info(f"Query rewritten: '{original_query[:50]}...' -> '{rewritten[:50]}...'")

        # Update span with successful result
        if span:
            execution_time = (time.time() - start_time) * 1000
            runtime.context.langfuse_tracer.end_span(
                span,
                output={
                    "rewritten_query": rewritten,
                    "reasoning": response.reasoning,
                },
                metadata={"execution_time_ms": execution_time},
            )

        return {"rewritten_query": rewritten}

    except Exception as e:
        logger.error(f"Query rewrite failed: {e}, using original query")

        # Update span with error
        if span:
            execution_time = (time.time() - start_time) * 1000
            runtime.context.langfuse_tracer.end_span(
                span,
                output={
                    "rewritten_query": original_query,
                    "error": str(e),
                },
                metadata={"execution_time_ms": execution_time, "fallback": True},
                level="WARNING",
            )

        return {"rewritten_query": original_query}
