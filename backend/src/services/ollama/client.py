"""Ollama LLM client for legal Q&A generation."""

import logging
from typing import TYPE_CHECKING, AsyncGenerator, Dict, Optional

import httpx

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)


class OllamaClient:
    """Client for interacting with Ollama LLM."""

    def __init__(self, host: str = "http://localhost:11434", model: str = "llama3.2:1b", timeout: int = 300):
        self.host = host
        self.model = model
        self.timeout = timeout

    def health_check(self) -> bool:
        """Check if Ollama is available."""
        try:
            response = httpx.get(f"{self.host}/api/tags", timeout=10)
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Ollama health check failed: {e}")
            return False

    async def generate(self, prompt: str, system: str = "", model: Optional[str] = None) -> str:
        """Generate a response from the LLM."""
        model_to_use = model or self.model

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.host}/api/generate",
                    json={
                        "model": model_to_use,
                        "prompt": prompt,
                        "system": system,
                        "stream": False,
                        "options": {
                            "temperature": 0.0,
                            "num_ctx": 8192,
                        },
                    },
                )
                response.raise_for_status()
                data = response.json()
                return data.get("response", "")

        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            raise

    async def generate_stream(
        self, prompt: str, system: str = "", model: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """Stream a response from the LLM."""
        model_to_use = model or self.model

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self.host}/api/generate",
                    json={
                        "model": model_to_use,
                        "prompt": prompt,
                        "system": system,
                        "stream": True,
                        "options": {
                            "temperature": 0.0,
                            "num_ctx": 8192,
                        },
                    },
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.strip():
                            import json
                            data = json.loads(line)
                            token = data.get("response", "")
                            if token:
                                yield token
                            if data.get("done", False):
                                break

        except Exception as e:
            logger.error(f"Ollama streaming failed: {e}")
            raise

    async def chat(self, messages: list, model: Optional[str] = None) -> str:
        """Chat API for multi-turn conversations."""
        model_to_use = model or self.model

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.host}/api/chat",
                    json={
                        "model": model_to_use,
                        "messages": messages,
                        "stream": False,
                        "options": {
                            "temperature": 0.0,
                            "num_ctx": 8192,
                        },
                    },
                )
                response.raise_for_status()
                data = response.json()
                return data.get("message", {}).get("content", "")

        except Exception as e:
            logger.error(f"Ollama chat failed: {e}")
            raise

    def get_langchain_model(
        self,
        model: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs,
    ) -> "ChatOllama":
        """
        Get a LangChain-compatible ChatOllama model.

        This allows the Ollama client to be used with LangChain's
        with_structured_output() for type-safe LLM responses.

        Args:
            model: Model name override (defaults to instance model)
            temperature: Sampling temperature (0.0 for deterministic)
            **kwargs: Additional arguments passed to ChatOllama

        Returns:
            ChatOllama instance for LangChain integration
        """
        from langchain_ollama import ChatOllama

        return ChatOllama(
            base_url=self.host,
            model=model or self.model,
            temperature=temperature,
            num_ctx=8192,
            timeout=self.timeout,
            **kwargs,
        )
