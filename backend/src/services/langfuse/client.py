import logging
from contextlib import contextmanager
from typing import Any, Dict, Optional

from langfuse import Langfuse
from src.config import Settings

logger = logging.getLogger(__name__)


class LangfuseTracer:
    """Wrapper for Langfuse v3 tracing client with CallbackHandler support.

    In Langfuse v3, tracing is built on OpenTelemetry. The old client.trace()
    method has been replaced with start_as_current_span() and start_span().
    This wrapper provides a stable API for the rest of the application.
    """

    def __init__(self, settings: Settings):
        self.settings = settings.langfuse
        self.client: Optional[Langfuse] = None
        self._enabled = False

        if self.settings.enabled and self.settings.public_key and self.settings.secret_key:
            try:
                # Initialize Langfuse v3 client
                self.client = Langfuse(
                    public_key=self.settings.public_key,
                    secret_key=self.settings.secret_key,
                    host=self.settings.host,
                    flush_at=self.settings.flush_at,
                    flush_interval=self.settings.flush_interval,
                    debug=self.settings.debug,
                )
                self._enabled = True
                logger.info(f"Langfuse v3 tracing initialized (host: {self.settings.host})")
            except Exception as e:
                logger.error(f"Failed to initialize Langfuse: {e}")
                self.client = None
                self._enabled = False
        else:
            logger.info("Langfuse tracing disabled or missing credentials")

    @property
    def enabled(self) -> bool:
        """Check if Langfuse tracing is enabled and client is initialized."""
        return self._enabled and self.client is not None

    def create_trace(
        self,
        name: str,
        input: Optional[Any] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[list[str]] = None,
    ):
        """
        Create a new trace by starting a root span.

        In Langfuse v3, traces are created implicitly when you start the first
        span. We use start_span() (not start_as_current_span) to avoid relying
        on async context propagation issues in FastAPI/LangGraph.

        Args:
            name: Name for the trace
            input: Input data for the trace (query text, etc.)
            user_id: Optional user identifier
            session_id: Optional session identifier
            metadata: Additional metadata to attach
            tags: Optional tags for the trace

        Returns:
            LangfuseSpan object if Langfuse is enabled, None otherwise
        """
        if not self.client:
            return None

        try:
            # In v3, start_span creates a span (and implicitly a trace).
            # We use this as our "root span" which acts like the old trace object.
            root_span = self.client.start_span(
                name=name,
                input=input,
                metadata=metadata or {},
            )

            # Set trace-level attributes (user_id, session_id, tags)
            # via update_trace on the root span
            trace_updates = {}
            if user_id:
                trace_updates["user_id"] = user_id
            if session_id:
                trace_updates["session_id"] = session_id
            if tags:
                trace_updates["tags"] = tags

            if trace_updates:
                root_span.update_trace(**trace_updates)

            return root_span
        except Exception as e:
            logger.error(f"Error creating trace: {e}")
            return None

    def end_trace(
        self,
        trace,
        output: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        level: Optional[str] = None,
    ):
        """
        End a trace (root span) with output and metadata.

        Args:
            trace: Root span object from create_trace()
            output: Operation output
            metadata: Additional metadata to attach
            level: Log level (e.g., "ERROR", "WARNING")
        """
        if not trace:
            return

        try:
            update_data = {}
            if output is not None:
                update_data["output"] = output
            if metadata:
                update_data["metadata"] = metadata
            if level:
                update_data["level"] = level

            if update_data:
                trace.update(**update_data)
            trace.end()
        except Exception as e:
            logger.error(f"Error ending trace: {e}")

    def create_span(
        self,
        trace,
        name: str,
        input_data: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Create a child span within a trace (root span).

        In v3, child spans are created from parent span objects
        using parent_span.start_span().

        Args:
            trace: Parent span object (root span from create_trace)
            name: Name for this span
            input_data: Input to this operation
            metadata: Additional metadata

        Returns:
            LangfuseSpan object if successful, None otherwise
        """
        if not trace:
            return None

        try:
            span = trace.start_span(
                name=name,
                input=input_data,
                metadata=metadata or {},
            )
            return span
        except Exception as e:
            logger.error(f"Error creating span: {e}")
            return None

    def end_span(
        self,
        span,
        output: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        level: Optional[str] = None,
    ):
        """
        End a span with output and metadata.

        Args:
            span: Span object from create_span()
            output: Operation output
            metadata: Additional metadata to attach
            level: Log level (e.g., "ERROR", "WARNING")
        """
        if not span:
            return

        try:
            update_data = {}
            if output is not None:
                update_data["output"] = output
            if metadata:
                update_data["metadata"] = metadata
            if level:
                update_data["level"] = level

            if update_data:
                span.update(**update_data)
            span.end()
        except Exception as e:
            logger.error(f"Error ending span: {e}")

    def get_callback_handler(
        self,
        trace_id: Optional[str] = None,
    ):
        """
        Get a CallbackHandler for LangChain/LangGraph integration.

        In Langfuse v3, the CallbackHandler constructor only accepts
        public_key, update_trace, and trace_context.

        Args:
            trace_id: Optional trace ID to link the handler to an existing trace

        Returns:
            CallbackHandler instance if Langfuse is enabled, None otherwise
        """
        if not self.client:
            return None

        try:
            from langfuse.langchain import CallbackHandler

            kwargs = {"update_trace": True}
            if trace_id:
                kwargs["trace_context"] = {"trace_id": trace_id}

            handler = CallbackHandler(**kwargs)
            return handler
        except Exception as e:
            logger.error(f"Error creating CallbackHandler: {e}")
            return None

    @contextmanager
    def trace_langgraph_agent(
        self,
        name: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[list[str]] = None,
    ):
        """
        Context manager to wrap LangGraph agent execution with tracing.

        Args:
            name: Name for the trace span (e.g., "agentic_rag_graph")
            user_id: Optional user identifier
            session_id: Optional session identifier
            metadata: Additional metadata to attach
            tags: Optional tags for the trace

        Yields:
            Tuple of (root_span, callback_handler) for graph execution
        """
        if not self.client:
            # Return no-op context if Langfuse is disabled
            yield (None, None)
            return

        # Create root span as the trace
        root_span = self.create_trace(
            name=name,
            user_id=user_id,
            session_id=session_id,
            metadata=metadata,
            tags=tags,
        )

        # Create callback handler linked to this trace
        trace_id = self.get_trace_id(root_span)
        handler = self.get_callback_handler(trace_id=trace_id)

        try:
            yield (root_span, handler)
        finally:
            if root_span:
                root_span.end()
            self.flush()

    def get_trace_id(self, trace=None) -> Optional[str]:
        """
        Get the trace ID from a span object or the current context.

        In v3, spans have a trace_id property accessible via the
        underlying OpenTelemetry span.

        Args:
            trace: Optional span object to get trace ID from

        Returns:
            Trace ID string or None if trace is disabled
        """
        if trace:
            # v3 LangfuseSpan objects expose trace_id
            if hasattr(trace, "trace_id"):
                return trace.trace_id
            if hasattr(trace, "id"):
                return trace.id

        if not self.client:
            return None

        try:
            trace_id = self.client.get_current_trace_id()
            return trace_id
        except Exception as e:
            logger.error(f"Error getting trace ID: {e}")
            return None

    def submit_feedback(
        self,
        trace_id: str,
        score: float,
        name: str = "user-feedback",
        comment: Optional[str] = None,
    ) -> bool:
        """
        Submit user feedback for a trace.

        Args:
            trace_id: Trace ID from get_trace_id()
            score: Feedback score (0-1 or -1 to 1)
            name: Name of the score (default: "user-feedback")
            comment: Optional feedback comment

        Returns:
            True if feedback was submitted successfully, False otherwise
        """
        if not self.client:
            logger.warning("Cannot submit feedback: Langfuse is disabled")
            return False

        try:
            # v3 uses create_score() instead of score()
            self.client.create_score(
                trace_id=trace_id,
                name=name,
                value=score,
                comment=comment,
            )
            logger.info(f"Submitted feedback for trace {trace_id}: score={score}")
            return True
        except Exception as e:
            logger.error(f"Error submitting feedback: {e}")
            return False

    def flush(self):
        """Flush any pending traces."""
        if self.client:
            try:
                self.client.flush()
            except Exception as e:
                logger.error(f"Error flushing Langfuse: {e}")

    def shutdown(self):
        """Shutdown the Langfuse client."""
        if self.client:
            try:
                self.client.flush()
                self.client.shutdown()
            except Exception as e:
                logger.error(f"Error shutting down Langfuse: {e}")

    @contextmanager
    def start_generation(
        self,
        name: str,
        model: str,
        input_data: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Start a generation span for LLM calls.

        Note: start_generation() is deprecated in v3 but still functional.
        It will eventually be replaced with start_observation(as_type='generation').

        Args:
            name: Name for this generation (e.g., "decision_llm", "grading_llm")
            model: Model identifier (e.g., "llama3.2:1b", "gpt-4o")
            input_data: Input to the LLM (prompt or messages)
            metadata: Additional metadata (temperature, max_tokens, etc.)

        Yields:
            Generation context object for updates
        """
        if not self.client:
            # No-op context when disabled
            yield None
            return

        generation = None
        try:
            generation = self.client.start_generation(
                name=name,
                model=model,
                input=input_data,
                metadata=metadata or {},
            )
            yield generation
        except Exception as e:
            logger.error(f"Error creating generation span: {e}")
            yield None
        finally:
            if generation:
                generation.end()
            self.flush()

    @contextmanager
    def start_span(
        self,
        name: str,
        input_data: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Start a generic span for non-LLM operations.

        Args:
            name: Name for this span (e.g., "retrieve_papers", "grade_documents")
            input_data: Input to this operation
            metadata: Additional metadata

        Yields:
            Span context object for updates
        """
        if not self.client:
            # No-op context when disabled
            yield None
            return

        span = None
        try:
            span = self.client.start_span(
                name=name,
                input=input_data,
                metadata=metadata or {},
            )
            yield span
        except Exception as e:
            logger.error(f"Error creating span: {e}")
            yield None
        finally:
            if span:
                span.end()
            self.flush()

    def update_generation(
        self,
        generation,
        output: Any,
        usage_metadata: Optional[Dict[str, Any]] = None,
        completion_start_time: Optional[float] = None,
    ):
        """
        Update a generation span with output and usage metrics.

        Args:
            generation: Generation object from start_generation()
            output: LLM output/response
            usage_metadata: Token usage and timing info
                - prompt_tokens: int
                - completion_tokens: int
                - total_tokens: int
                - latency_ms: float
            completion_start_time: Optional start time for latency calculation
        """
        if not generation:
            return

        try:
            update_data = {"output": output}

            if usage_metadata:
                # Add usage metadata following Langfuse format
                if "prompt_tokens" in usage_metadata:
                    update_data["usage_details"] = {
                        "input": usage_metadata.get("prompt_tokens", 0),
                        "output": usage_metadata.get("completion_tokens", 0),
                        "total": usage_metadata.get("total_tokens", 0),
                    }

                # Add timing metadata
                if "latency_ms" in usage_metadata:
                    update_data["metadata"] = update_data.get("metadata", {})
                    update_data["metadata"]["latency_ms"] = usage_metadata["latency_ms"]

            generation.update(**update_data)
            generation.end()
        except Exception as e:
            logger.error(f"Error updating generation: {e}")

    def update_span(
        self,
        span,
        output: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        level: Optional[str] = None,
        status_message: Optional[str] = None,
    ):
        """
        Update a span with output and metadata (without ending it).

        Args:
            span: Span object from start_span()
            output: Operation output
            metadata: Additional metadata to attach
            level: Log level (e.g., "ERROR", "WARNING") for error tracking
            status_message: Status or error message
        """
        if not span:
            return

        try:
            update_data = {}
            if output is not None:
                update_data["output"] = output
            if metadata:
                update_data["metadata"] = metadata
            if level:
                update_data["level"] = level
            if status_message:
                update_data["status_message"] = status_message

            if update_data:
                span.update(**update_data)
        except Exception as e:
            logger.error(f"Error updating span: {e}")
