"""Groq cloud LLM client for legal Q&A generation."""

import logging
from typing import TYPE_CHECKING, AsyncGenerator, Dict, Optional

import httpx

if TYPE_CHECKING:
    from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)

GROQ_API_BASE = "https://api.groq.com/openai/v1"


class GroqClient:
    """Client for interacting with the Groq cloud LLM API."""

    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key
        self.model = model
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def health_check(self) -> bool:
        """Check if the Groq API is reachable and the API key is valid."""
        try:
            response = httpx.get(
                f"{GROQ_API_BASE}/models",
                headers=self._headers,
                timeout=10,
            )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Groq health check failed: {e}")
            return False

    async def generate(self, prompt: str, system: str = "", model: Optional[str] = None) -> str:
        """Generate a response from the Groq LLM (non-streaming)."""
        model_to_use = model or self.model

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    f"{GROQ_API_BASE}/chat/completions",
                    headers=self._headers,
                    json={
                        "model": model_to_use,
                        "messages": messages,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]

        except Exception as e:
            logger.error(f"Groq generation failed: {e}")
            raise

    async def generate_stream(
        self, prompt: str, system: str = "", model: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """Stream a response token-by-token from the Groq LLM."""
        import json

        model_to_use = model or self.model

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream(
                    "POST",
                    f"{GROQ_API_BASE}/chat/completions",
                    headers=self._headers,
                    json={
                        "model": model_to_use,
                        "messages": messages,
                        "temperature": 0.0,
                        "stream": True,
                    },
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            payload = line[6:].strip()
                            if payload == "[DONE]":
                                break
                            try:
                                chunk = json.loads(payload)
                                delta = chunk["choices"][0].get("delta", {})
                                token = delta.get("content", "")
                                if token:
                                    yield token
                            except (json.JSONDecodeError, KeyError, IndexError):
                                continue

        except Exception as e:
            logger.error(f"Groq streaming failed: {e}")
            raise

    async def chat(self, messages: list, model: Optional[str] = None) -> str:
        """Multi-turn chat API (OpenAI-compatible message format)."""
        model_to_use = model or self.model

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    f"{GROQ_API_BASE}/chat/completions",
                    headers=self._headers,
                    json={
                        "model": model_to_use,
                        "messages": messages,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]

        except Exception as e:
            logger.error(f"Groq chat failed: {e}")
            raise

    def get_langchain_model(
        self,
        model: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs,
    ) -> "ChatGroq":
        """
        Get a LangChain-compatible ChatGroq model.

        This allows the GroqClient to be used with LangChain's
        with_structured_output() for type-safe LLM responses.

        Args:
            model: Model name override (defaults to instance model)
            temperature: Sampling temperature (0.0 for deterministic)
            **kwargs: Additional arguments passed to ChatGroq

        Returns:
            ChatGroq instance for LangChain integration
        """
        from langchain_groq import ChatGroq

        return ChatGroq(
            api_key=self.api_key,
            model_name=model or self.model,
            temperature=temperature,
            **kwargs,
        )
