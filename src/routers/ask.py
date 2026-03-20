"""Legal Q&A endpoints with RAG (sync and streaming)."""

import json
import logging
import time
from typing import Dict, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from src.dependencies import CacheDep, EmbeddingsDep, LangfuseDep, OllamaDep, OpenSearchDep
from src.schemas.api.ask import AskRequest, AskResponse
from src.services.ollama.prompts import LEGAL_RAG_SYSTEM_PROMPT, format_legal_rag_prompt

logger = logging.getLogger(__name__)

ask_router = APIRouter(tags=["ask"])
stream_router = APIRouter(tags=["stream"])


async def _retrieve_chunks(
    request: AskRequest,
    opensearch_client,
    embeddings_service,
) -> tuple[List[Dict], str | None]:
    """Retrieve relevant document chunks for RAG.

    Returns:
        Tuple of (chunks list, error message if any)
    """
    # Check if index has documents first
    index_stats = opensearch_client.get_index_stats()
    if not index_stats.get("exists"):
        return [], "index_not_exists"
    if index_stats.get("doc_count", 0) == 0:
        return [], "index_empty"

    query_embedding = await embeddings_service.embed_query(request.question)

    response = opensearch_client.search_unified(
        query=request.question,
        query_embedding=query_embedding,
        size=request.top_k,
        jurisdiction=request.jurisdiction,
        court=request.court,
        use_hybrid=request.use_hybrid,
    )

    hits = response.get("hits", {}).get("hits", [])
    chunks = []
    for hit in hits:
        source = hit.get("_source", {})
        chunks.append({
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
    return chunks, None


def _get_empty_result_message(error_code: str | None) -> str:
    """Get appropriate error message based on the retrieval error code."""
    if error_code == "index_not_exists":
        return (
            "The search index has not been created yet. "
            "Please run the ingestion pipeline (Airflow DAG) to index legal documents before querying."
        )
    elif error_code == "index_empty":
        return (
            "No legal documents have been indexed yet. "
            "Please run the ingestion pipeline (Airflow DAG) to fetch and index documents from CourtListener."
        )
    else:
        return (
            "I could not find any relevant legal documents to answer your question. "
            "Please try rephrasing your query or broadening your search terms."
        )


@ask_router.post("/ask-legal", response_model=AskResponse)
async def ask_legal_question(
    request: AskRequest,
    opensearch_client: OpenSearchDep,
    embeddings_service: EmbeddingsDep,
    ollama_client: OllamaDep,
    langfuse_tracer: LangfuseDep,
    cache_client: CacheDep,
):
    """
    Answer a legal question using RAG with document retrieval and LLM generation.

    Returns a cited answer with sources and disclaimer.
    """
    start_time = time.time()

    # Check cache
    if cache_client:
        cached = cache_client.get(request.question)
        if cached:
            logger.info("Cache hit for legal question")
            cached["cached"] = True
            return AskResponse(**cached)

    # Create Langfuse trace for this request
    trace = None
    if langfuse_tracer.enabled:
        trace = langfuse_tracer.create_trace(
            name="standard_rag_request",
            input=request.question,
            user_id="api_user",
            metadata={
                "question": request.question,
                "top_k": request.top_k,
                "use_hybrid": request.use_hybrid,
                "model": request.model or ollama_client.model,
            },
        )

    try:
        # Retrieve relevant chunks with tracing
        retrieval_span = None
        if trace:
            retrieval_span = langfuse_tracer.create_span(
                trace=trace,
                name="document_retrieval",
                input_data={"question": request.question, "top_k": request.top_k},
                metadata={"use_hybrid": request.use_hybrid},
            )

        chunks, retrieval_error = await _retrieve_chunks(request, opensearch_client, embeddings_service)

        if retrieval_span:
            langfuse_tracer.end_span(
                retrieval_span,
                output={"chunks_found": len(chunks), "retrieval_error": retrieval_error},
                metadata={"chunk_titles": [c.get("title", "") for c in chunks[:5]]},
            )

        if not chunks:
            error_message = _get_empty_result_message(retrieval_error)
            if trace:
                langfuse_tracer.end_trace(trace, output={"answer": error_message, "retrieval_error": retrieval_error})
            return AskResponse(
                question=request.question,
                answer=error_message,
                sources=[],
                model=request.model or ollama_client.model,
            )

        # Format prompt
        prompt = format_legal_rag_prompt(request.question, chunks)
        model = request.model or ollama_client.model

        # Generate answer with tracing
        generation_span = None
        if trace:
            generation_span = langfuse_tracer.create_span(
                trace=trace,
                name="llm_generation",
                input_data={"prompt_length": len(prompt)},
                metadata={"model": model},
            )

        answer = await ollama_client.generate(
            prompt=prompt,
            system=LEGAL_RAG_SYSTEM_PROMPT,
            model=model,
        )

        if generation_span:
            langfuse_tracer.end_span(
                generation_span,
                output={"answer_length": len(answer)},
            )

        # Build sources
        sources = [
            {
                "title": c["title"],
                "document_id": c["document_id"],
                "court": c["court"],
                "section": c["section_title"],
                "score": round(c["score"], 4),
            }
            for c in chunks
        ]

        result = AskResponse(
            question=request.question,
            answer=answer,
            sources=sources,
            model=model,
        )

        # Cache result
        if cache_client:
            cache_client.set(request.question, result.model_dump())

        elapsed = time.time() - start_time
        logger.info(f"Legal Q&A completed in {elapsed:.2f}s using {len(chunks)} chunks")

        # End trace with success
        if trace:
            langfuse_tracer.end_trace(
                trace,
                output={
                    "answer_length": len(answer),
                    "sources_count": len(sources),
                    "execution_time": elapsed,
                },
            )
            # CRITICAL: Flush to send trace to Langfuse server
            langfuse_tracer.flush()

        return result

    except Exception as e:
        logger.error(f"Legal Q&A failed: {e}")
        if trace:
            langfuse_tracer.end_trace(trace, output={"error": str(e)}, level="ERROR")
            langfuse_tracer.flush()
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {str(e)}")


@stream_router.post("/stream-legal")
async def stream_legal_answer(
    request: AskRequest,
    opensearch_client: OpenSearchDep,
    embeddings_service: EmbeddingsDep,
    ollama_client: OllamaDep,
    langfuse_tracer: LangfuseDep,
    cache_client: CacheDep,
):
    """
    Stream a legal answer using RAG with Server-Sent Events.
    Now supports caching - if answer is cached, it streams from cache instead of LLM.
    """
    # Check cache first
    cached_result = None
    if cache_client:
        cached_result = cache_client.get(request.question)
        if cached_result:
            logger.info("Cache hit for streaming question - will stream cached response")

    # Create Langfuse trace for streaming request
    trace = None
    if langfuse_tracer.enabled:
        trace = langfuse_tracer.create_trace(
            name="standard_rag_stream_request",
            input=request.question,
            user_id="api_user",
            metadata={
                "question": request.question,
                "top_k": request.top_k,
                "use_hybrid": request.use_hybrid,
                "model": request.model or ollama_client.model,
                "cached": cached_result is not None,
            },
        )

    try:
        # If cached, stream the cached response
        if cached_result:
            async def stream_cached_response():
                # Send sources first
                sources = cached_result.get("sources", [])
                yield f"data: {json.dumps({'type': 'sources', 'content': sources})}\n\n"

                # Stream answer character by character for smooth display
                answer_text = cached_result.get("answer", "")
                for char in answer_text:
                    yield f"data: {json.dumps({'type': 'token', 'content': char})}\n\n"

                # Send disclaimer
                yield f"data: {json.dumps({'type': 'disclaimer', 'content': 'This information is for research purposes only and does not constitute legal advice.'})}\n\n"

                # End trace
                if trace:
                    langfuse_tracer.end_trace(
                        trace,
                        output={"cached": True, "answer_length": len(answer_text)},
                    )
                    langfuse_tracer.flush()

                # Done signal
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

            return StreamingResponse(stream_cached_response(), media_type="text/event-stream")

        # Not cached - proceed with normal retrieval
        start_time = time.time()
        retrieval_span = None
        if trace:
            retrieval_span = langfuse_tracer.create_span(
                trace=trace,
                name="document_retrieval",
                input_data={"question": request.question, "top_k": request.top_k},
            )

        chunks, retrieval_error = await _retrieve_chunks(request, opensearch_client, embeddings_service)

        if retrieval_span:
            langfuse_tracer.end_span(
                retrieval_span,
                output={"chunks_found": len(chunks), "retrieval_error": retrieval_error},
            )

        if not chunks:
            error_message = _get_empty_result_message(retrieval_error)
            if trace:
                langfuse_tracer.end_trace(trace, output={"error": error_message, "retrieval_error": retrieval_error})
                langfuse_tracer.flush()

            async def empty_response():
                yield f"data: {json.dumps({'type': 'error', 'content': error_message})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return StreamingResponse(empty_response(), media_type="text/event-stream")

        # Format prompt
        prompt = format_legal_rag_prompt(request.question, chunks)
        model = request.model or ollama_client.model

        # Build sources
        sources = [
            {
                "title": c["title"],
                "document_id": c["document_id"],
                "court": c["court"],
                "section": c["section_title"],
                "score": round(c["score"], 4),
                "source_url": c.get("source_url", ""),
            }
            for c in chunks
        ]

        async def generate_stream():
            # Send sources first
            yield f"data: {json.dumps({'type': 'sources', 'content': sources})}\n\n"

            # Create generation span
            generation_span = None
            if trace:
                generation_span = langfuse_tracer.create_span(
                    trace=trace,
                    name="llm_generation_stream",
                    input_data={"prompt_length": len(prompt)},
                    metadata={"model": model},
                )

            token_count = 0
            full_answer = ""  # Collect full answer for caching
            # Stream answer tokens
            async for token in ollama_client.generate_stream(
                prompt=prompt,
                system=LEGAL_RAG_SYSTEM_PROMPT,
                model=model,
            ):
                token_count += 1
                full_answer += token
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

            # End generation span
            if generation_span:
                langfuse_tracer.end_span(
                    generation_span,
                    output={"tokens_generated": token_count},
                )

            # Cache the result
            if cache_client and full_answer:
                try:
                    cache_data = {
                        "question": request.question,
                        "answer": full_answer,
                        "sources": sources,
                        "model": model,
                    }
                    cache_client.set(request.question, cache_data)
                    logger.info(f"Cached streaming response for question: {request.question[:50]}...")
                except Exception as e:
                    logger.error(f"Failed to cache streaming response: {e}")

            # Send disclaimer
            yield f"data: {json.dumps({'type': 'disclaimer', 'content': 'This information is for research purposes only and does not constitute legal advice.'})}\n\n"

            # End trace
            if trace:
                elapsed = time.time() - start_time
                langfuse_tracer.end_trace(
                    trace,
                    output={
                        "tokens_generated": token_count,
                        "sources_count": len(sources),
                        "execution_time": elapsed,
                    },
                )
                # CRITICAL: Flush to send trace to Langfuse server
                langfuse_tracer.flush()

            # Done signal
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return StreamingResponse(generate_stream(), media_type="text/event-stream")

    except Exception as e:
        logger.error(f"Streaming failed: {e}")
        raise HTTPException(status_code=500, detail=f"Streaming failed: {str(e)}")
