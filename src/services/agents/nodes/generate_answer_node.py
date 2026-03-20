"""Generate answer node - produces cited legal answer from retrieved documents."""

import logging
import time
from typing import Dict, List

from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from ..context import Context
from ..models import SourceItem
from ..prompts import GENERATE_ANSWER_PROMPT
from ..state import AgentState
from .utils import get_latest_context, get_latest_query

logger = logging.getLogger(__name__)


async def ainvoke_generate_answer_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, List[SourceItem] | list]:
    """Generate a legal answer from retrieved documents with citations.

    This function uses an LLM to generate a comprehensive answer
    based on the retrieved and graded legal documents.

    :param state: Current agent state
    :param runtime: Runtime context
    :returns: Dictionary with messages and relevant_sources
    """
    logger.info("NODE: generate_answer")
    start_time = time.time()

    question = state.get("original_query") or get_latest_query(state["messages"])
    retrieved_context = get_latest_context(state["messages"])

    # Create span for answer generation
    span = None
    if runtime.context.langfuse_enabled and runtime.context.trace:
        try:
            span = runtime.context.langfuse_tracer.create_span(
                trace=runtime.context.trace,
                name="answer_generation",
                input_data={
                    "question": question,
                    "context_length": len(retrieved_context) if retrieved_context else 0,
                },
                metadata={
                    "node": "generate_answer",
                    "model": runtime.context.model_name,
                },
            )
            logger.debug("Created Langfuse span for answer generation")
        except Exception as e:
            logger.warning(f"Failed to create span for generate_answer node: {e}")

    if not retrieved_context:
        logger.warning("No context available for answer generation")
        fallback_answer = (
            "I was unable to find sufficiently relevant legal documents to answer your question. "
            "Please try rephrasing your question or providing more specific legal terms.\n\n"
            "**Disclaimer**: This system provides legal information for research purposes only "
            "and does not constitute legal advice."
        )

        if span:
            execution_time = (time.time() - start_time) * 1000
            runtime.context.langfuse_tracer.end_span(
                span,
                output={"answer": fallback_answer, "reason": "no_context"},
                metadata={"execution_time_ms": execution_time},
            )

        return {
            "messages": [AIMessage(content=fallback_answer)],
            "relevant_sources": [],
        }

    logger.debug(f"Generating answer with context of length {len(retrieved_context)}")

    try:
        # Create generation prompt from template
        generation_prompt = GENERATE_ANSWER_PROMPT.format(
            context=retrieved_context[:8000],  # Limit context size
            question=question,
        )

        # Get LLM from runtime context
        llm = runtime.context.ollama_client.get_langchain_model(
            model=runtime.context.model_name,
            temperature=runtime.context.temperature,
        )

        # Invoke LLM for answer generation
        logger.info("Invoking LLM for answer generation")
        response = await llm.ainvoke(generation_prompt)

        answer = response.content if hasattr(response, "content") else str(response)
        answer = answer.strip()

        if not answer:
            answer = "I was unable to generate an answer. Please try again."

        logger.info(f"Answer generated: {len(answer)} characters")

        # Update span with successful result
        if span:
            execution_time = (time.time() - start_time) * 1000
            runtime.context.langfuse_tracer.end_span(
                span,
                output={
                    "answer_length": len(answer),
                    "answer_preview": answer[:200],
                },
                metadata={
                    "execution_time_ms": execution_time,
                    "context_length": len(retrieved_context),
                },
            )

        return {
            "messages": [AIMessage(content=answer)],
            "relevant_sources": state.get("relevant_sources", []),
        }

    except Exception as e:
        logger.error(f"Answer generation failed: {e}")
        error_answer = f"An error occurred while generating the answer: {str(e)}"

        if span:
            execution_time = (time.time() - start_time) * 1000
            runtime.context.langfuse_tracer.end_span(
                span,
                output={"error": str(e)},
                metadata={"execution_time_ms": execution_time},
                level="ERROR",
            )

        return {
            "messages": [AIMessage(content=error_answer)],
            "relevant_sources": [],
        }
