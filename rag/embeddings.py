"""Embedding generation using Gemini API."""

import httpx
from typing import List
import os
from backend.config import settings


async def generate_embedding(text: str) -> List[float]:
    """
    Generate embedding for text using Gemini API.
    
    Args:
        text: Text to embed
    
    Returns:
        Embedding vector as list of floats
    """
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{settings.gemini_base_url}/embeddings",
            headers={
                "x-goog-api-key": settings.gemini_api_key,
                "Content-Type": "application/json",
            },
            json={
                "model": "models/embedding-001",
                "content": {
                    "parts": [{"text": text}]
                }
            }
        )
        response.raise_for_status()
        data = response.json()
        return data["embedding"]["values"]


def generate_embedding_sync(text: str) -> List[float]:
    """
    Synchronous wrapper for embedding generation (for scripts).
    
    Args:
        text: Text to embed
    
    Returns:
        Embedding vector as list of floats
    """
    import asyncio
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    return loop.run_until_complete(generate_embedding(text))


async def generate_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for multiple texts (batch processing).
    
    Args:
        texts: List of texts to embed
    
    Returns:
        List of embedding vectors
    """
    embeddings = []
    for text in texts:
        embedding = await generate_embedding(text)
        embeddings.append(embedding)
    return embeddings
