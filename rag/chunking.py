"""Text chunking utilities for the book."""

from typing import List, Tuple
import tiktoken


def estimate_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """Estimate the number of tokens in a text using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # Fall back to cl100k_base if model not found
        encoding = tiktoken.get_encoding("cl100k_base")
    
    return len(encoding.encode(text))


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 100,
    model: str = "gpt-3.5-turbo",
) -> List[Tuple[str, int]]:
    """
    Chunk text into deterministic, overlapping chunks based on token count.
    
    Args:
        text: Raw text to chunk
        chunk_size: Target number of tokens per chunk
        overlap: Number of tokens of overlap between consecutive chunks
        model: Model name for token estimation
    
    Returns:
        List of (chunk_text, token_count) tuples
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    
    # Encode the entire text
    tokens = encoding.encode(text)
    chunks = []
    
    # Create chunks with overlap
    start_idx = 0
    while start_idx < len(tokens):
        end_idx = min(start_idx + chunk_size, len(tokens))
        chunk_tokens = tokens[start_idx:end_idx]
        chunk_text = encoding.decode(chunk_tokens)
        
        chunks.append((chunk_text, len(chunk_tokens)))
        
        # Move start position, accounting for overlap
        start_idx = end_idx - overlap
        
        # Prevent infinite loops if overlap >= chunk_size
        if start_idx <= 0 and end_idx < len(tokens):
            start_idx = end_idx
    
    return chunks


def split_by_markdown_sections(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 100,
) -> List[Tuple[str, int, str]]:
    """
    Split text by markdown sections, then chunk each section.
    
    Returns:
        List of (chunk_text, token_count, section_name) tuples
    """
    sections = _parse_markdown_sections(text)
    chunks = []
    
    for section_name, section_content in sections:
        section_chunks = chunk_text(section_content, chunk_size, overlap)
        for chunk_text_content, token_count in section_chunks:
            chunks.append((chunk_text_content, token_count, section_name))
    
    return chunks


def _parse_markdown_sections(text: str) -> List[Tuple[str, str]]:
    """Parse markdown headers and return (section_name, content) pairs."""
    lines = text.split("\n")
    sections = []
    current_section = "Introduction"
    current_content = []
    
    for line in lines:
        if line.startswith("#"):
            # Found a header
            if current_content:
                sections.append((current_section, "\n".join(current_content)))
            current_section = line.lstrip("#").strip()
            current_content = []
        else:
            current_content.append(line)
    
    # Add final section
    if current_content:
        sections.append((current_section, "\n".join(current_content)))
    
    return sections
