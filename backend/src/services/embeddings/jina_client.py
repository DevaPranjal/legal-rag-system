"""Jina AI Embeddings client for generating vector embeddings."""

import logging
from typing import List, Optional

import httpx

logger = logging.getLogger(__name__)

JINA_API_URL = "https://api.jina.ai/v1/embeddings"


class JinaEmbeddingsClient:
    """Client for Jina AI Embeddings API."""

    def __init__(self, api_key: str, model: str = "jina-embeddings-v3"):
        self.api_key = api_key
        self.model = model
        self._dimension = 1024

    async def embed_query(self, text: str) -> List[float]:
        """Generate embedding for a search query."""
        embeddings = await self._generate_embeddings([text], task="retrieval.query")
        return embeddings[0] if embeddings else []

    async def embed_passages(self, texts: List[str], batch_size: int = 50) -> List[List[float]]:
        """Generate embeddings for document passages in batches."""
        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = await self._generate_embeddings(batch, task="retrieval.passage")
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    async def _generate_embeddings(self, texts: List[str], task: str = "retrieval.passage") -> List[List[float]]:
        """Call Jina API to generate embeddings."""
        if not self.api_key or self.api_key == "your_jina_api_key_here":
            logger.warning("Jina API key not configured - returning zero vectors")
            return [[0.0] * self._dimension for _ in texts]

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    JINA_API_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "input": texts,
                        "task": task,
                    },
                )
                response.raise_for_status()
                data = response.json()

            embeddings = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]
            return embeddings

        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            return [[0.0] * self._dimension for _ in texts]
