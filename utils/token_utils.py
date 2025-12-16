"""Token estimation utilities for validating chunk sizes."""

from typing import Union
from utils.chunking import estimate_tokens


def validate_chunk_size(text: str, max_tokens: int = 500, model: str = "gpt-3.5-turbo") -> bool:
    """
    Validate if a text chunk is within the token size limit.

    Args:
        text: The text to validate
        max_tokens: Maximum allowed tokens
        model: Model to use for token estimation

    Returns:
        True if within limit, False otherwise
    """
    token_count = estimate_tokens(text, model)
    return token_count <= max_tokens


def get_chunk_token_info(text: str, model: str = "gpt-3.5-turbo") -> dict:
    """
    Get detailed token information for a text chunk.

    Args:
        text: The text to analyze
        model: Model to use for token estimation

    Returns:
        Dictionary with token count and validation info
    """
    token_count = estimate_tokens(text, model)

    return {
        "token_count": token_count,
        "within_limit_500": token_count <= 500,
        "within_limit_1000": token_count <= 1000,
        "model_used": model
    }


def estimate_total_tokens_for_book(content: str, chunk_size: int = 500, overlap: int = 50,
                                  model: str = "gpt-3.5-turbo") -> dict:
    """
    Estimate total tokens for a book when chunked.

    Args:
        content: The full book content
        chunk_size: Target chunk size in tokens
        overlap: Overlap size in tokens
        model: Model to use for token estimation

    Returns:
        Dictionary with total token estimates
    """
    from utils.chunking import chunk_text

    chunks_with_tokens = chunk_text(content, chunk_size=chunk_size, overlap=overlap, model=model)
    total_original_tokens = estimate_tokens(content, model)
    total_chunked_tokens = sum(tokens for chunk, tokens in chunks_with_tokens)
    num_chunks = len(chunks_with_tokens)

    return {
        "original_text_tokens": total_original_tokens,
        "chunked_text_tokens": total_chunked_tokens,
        "num_chunks": num_chunks,
        "avg_chunk_tokens": total_chunked_tokens / num_chunks if num_chunks > 0 else 0,
        "model_used": model
    }