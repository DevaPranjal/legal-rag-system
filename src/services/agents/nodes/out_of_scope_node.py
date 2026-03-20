"""Out of scope node - handles queries outside legal domain."""

import logging
import time
from typing import Dict

from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from ..context import Context
from ..prompts import OUT_OF_SCOPE_RESPONSE
from ..state import AgentState

logger = logging.getLogger(__name__)


async def ainvoke_out_of_scope_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, list]:
    """Handle out-of-scope queries with a helpful response.

    This function returns a standard message explaining that the query
    is outside the scope of the legal research system.

    :param state: Current agent state
    :param runtime: Runtime context
    :returns: Dictionary with messages containing out-of-scope response
    """
    logger.info("NODE: out_of_scope")
    start_time = time.time()

    # Create span for out of scope response
    span = None
    if runtime.context.langfuse_enabled and runtime.context.trace:
        try:
            guardrail_result = state.get("guardrail_result")
            span = runtime.context.langfuse_tracer.create_span(
                trace=runtime.context.trace,
                name="out_of_scope_response",
                input_data={
                    "guardrail_score": guardrail_result.score if guardrail_result else None,
                    "guardrail_reason": guardrail_result.reason if guardrail_result else None,
                },
                metadata={
                    "node": "out_of_scope",
                },
            )
            logger.debug("Created Langfuse span for out of scope response")
        except Exception as e:
            logger.warning(f"Failed to create span for out_of_scope node: {e}")

    logger.info("Returning out-of-scope response")

    # Update span with result
    if span:
        execution_time = (time.time() - start_time) * 1000
        runtime.context.langfuse_tracer.end_span(
            span,
            output={"response_type": "out_of_scope"},
            metadata={"execution_time_ms": execution_time},
        )

    return {
        "messages": [AIMessage(content=OUT_OF_SCOPE_RESPONSE)],
        "relevant_sources": [],
    }
