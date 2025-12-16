"""Text chunking utilities for the book."""

import tiktoken
from typing import List, Tuple


def estimate_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """
    Estimate the number of tokens in a text using tiktoken.
    
    Args:
        text: Input text to count tokens for
        model: Model name to use for tokenization (determines encoding)
        
    Returns:
        Number of tokens in the text
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # Fall back to cl100k_base if model not found
        encoding = tiktoken.get_encoding("cl100k_base")
    
    return len(encoding.encode(text))


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50, model: str = "gpt-3.5-turbo") -> List[Tuple[str, int]]:
    """
    Chunk text into overlapping segments based on token count.
    
    Args:
        text: The text to be chunked
        chunk_size: Target size of each chunk in tokens
        overlap: Number of overlapping tokens between consecutive chunks
        model: Model to use for token estimation
        
    Returns:
        List of tuples containing (chunk_text, token_count)
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    
    # Encode the entire text
    tokens = encoding.encode(text)
    
    chunks = []
    start_idx = 0
    
    while start_idx < len(tokens):
        # Calculate end position
        end_idx = min(start_idx + chunk_size, len(tokens))
        
        # Decode the chunk back to text
        chunk_tokens = tokens[start_idx:end_idx]
        chunk_text = encoding.decode(chunk_tokens)
        
        # Add to chunks with token count
        chunks.append((chunk_text, len(chunk_tokens)))
        
        # Move start position forward, accounting for overlap
        start_idx = end_idx - overlap
        
        # Prevent infinite loops if overlap >= chunk_size
        if start_idx <= start_idx:  # This prevents a scenario where we don't advance
            start_idx = end_idx
            
        if end_idx >= len(tokens):
            break
    
    return chunks


def chunk_by_paragraph(text: str, max_chunk_size: int = 500, model: str = "gpt-3.5-turbo") -> List[Tuple[str, int]]:
    """
    Chunk text by paragraphs, keeping paragraphs together as long as they fit.
    
    Args:
        text: The text to be chunked
        max_chunk_size: Maximum size of each chunk in tokens
        model: Model to use for token estimation
        
    Returns:
        List of tuples containing (chunk_text, token_count)
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    
    paragraphs = text.split('\n\n')
    chunks = []
    current_chunk = ""
    current_chunk_tokens = 0
    
    for paragraph in paragraphs:
        # Estimate tokens in the paragraph
        paragraph_tokens = len(encoding.encode(paragraph))
        
        # If a single paragraph is too large, fall back to basic chunking
        if paragraph_tokens > max_chunk_size:
            # Add current chunk if it exists
            if current_chunk.strip():
                chunks.append((current_chunk, current_chunk_tokens))
            
            # Chunk the large paragraph using basic method
            sub_chunks = chunk_text(paragraph, max_chunk_size, overlap=20, model=model)
            chunks.extend(sub_chunks)
            
            current_chunk = ""
            current_chunk_tokens = 0
        else:
            # Test if adding the paragraph exceeds the limit
            test_chunk = current_chunk + ('\n\n' if current_chunk else '') + paragraph
            test_tokens = len(encoding.encode(test_chunk))
            
            if test_tokens <= max_chunk_size:
                # Add paragraph to current chunk
                current_chunk = test_chunk
                current_chunk_tokens = test_tokens
            else:
                # Finish current chunk and start a new one
                if current_chunk.strip():
                    chunks.append((current_chunk, current_chunk_tokens))
                
                current_chunk = paragraph
                current_chunk_tokens = paragraph_tokens
    
    # Add the final chunk if it exists
    if current_chunk.strip():
        chunks.append((current_chunk, current_chunk_tokens))
    
    return chunks