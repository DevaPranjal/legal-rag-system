"""Agentic RAG API endpoint for legal Q&A."""

import logging
from typing import Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from src.dependencies import AgenticRAGDep, CacheDep, LangfuseDep

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["agentic"])


class AgenticAskRequest(BaseModel):
    """Request for agentic legal Q&A."""
    question: str = Field(..., min_length=1, description="Legal question to answer")
    model: Optional[str] = Field(default=None, description="LLM model override")
    user_id: str = Field(default="api_user", description="User identifier for tracing")


class AgenticAskResponse(BaseModel):
    """Response from agentic legal Q&A."""
    question: str
    answer: str
    sources: List[Dict]
    reasoning_steps: List[str]
    is_in_scope: bool
    retrieval_count: int
    model: str
    disclaimer: str
    trace_id: Optional[str] = Field(default=None, description="Langfuse trace ID for feedback")


@router.post("/ask-agentic-legal", response_model=AgenticAskResponse)
async def ask_agentic_legal(
    request: AgenticAskRequest,
    agentic_rag_service: AgenticRAGDep,
    cache_client: CacheDep,
):
    """
    Answer a legal question using the agentic RAG pipeline.

    The agentic pipeline includes:
    - Guardrail checking (legal domain validation)
    - Document retrieval with hybrid search
    - Document relevance grading
    - Query rewriting (if needed)
    - Answer generation with citations

    Returns the answer along with reasoning steps for transparency.
    """
    # Check cache first
    if cache_client:
        cached = cache_client.get(request.question)
        if cached:
            logger.info("Cache hit for agentic legal question")
            return AgenticAskResponse(**cached)

    try:
        result = await agentic_rag_service.ask(
            query=request.question,
            user_id=request.user_id,
            model=request.model,
        )

        # Cache result
        if cache_client:
            cache_client.set(request.question, result)

        return AgenticAskResponse(**result)

    except Exception as e:
        logger.error(f"Agentic RAG endpoint failed: {e}")
        raise HTTPException(status_code=500, detail=f"Agentic RAG failed: {str(e)}")


class FeedbackRequest(BaseModel):
    """Request for submitting feedback on a response."""
    trace_id: str = Field(..., description="Langfuse trace ID from the response")
    score: float = Field(..., ge=-1.0, le=1.0, description="Feedback score (-1 to 1)")
    feedback_type: Literal["thumbs_up", "thumbs_down", "rating"] = Field(
        default="rating", description="Type of feedback"
    )
    comment: Optional[str] = Field(default=None, description="Optional feedback comment")


class FeedbackResponse(BaseModel):
    """Response from feedback submission."""
    success: bool
    message: str


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: FeedbackRequest,
    langfuse: LangfuseDep,
):
    """
    Submit user feedback for a RAG response.

    Use the trace_id from the AgenticAskResponse to link feedback
    to the specific query that generated the response.
    """
    if not langfuse.enabled:
        return FeedbackResponse(
            success=False,
            message="Feedback submission is disabled (Langfuse not configured)"
        )

    # Convert thumbs to numeric score if needed
    score = request.score
    if request.feedback_type == "thumbs_up":
        score = 1.0
    elif request.feedback_type == "thumbs_down":
        score = -1.0

    success = langfuse.submit_feedback(
        trace_id=request.trace_id,
        score=score,
        name="user-feedback",
        comment=request.comment,
    )

    if success:
        return FeedbackResponse(
            success=True,
            message="Feedback submitted successfully"
        )
    else:
        raise HTTPException(
            status_code=500,
            detail="Failed to submit feedback to Langfuse"
        )
