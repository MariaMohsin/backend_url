"""Text preprocessing and normalization utilities."""

import re
from typing import List, Tuple


def clean_text(text: str) -> str:
    """
    Clean and normalize text by removing extra whitespace and standardizing formatting.
    
    Args:
        text: The raw text to clean
        
    Returns:
        Cleaned and normalized text
    """
    # Remove extra whitespace while preserving paragraph breaks
    text = re.sub(r'\n\s*\n', '\n\n', text)  # Replace multiple newlines with double newlines
    text = re.sub(r'[ \t]+', ' ', text)     # Replace multiple spaces/tabs with single space
    text = text.strip()                      # Remove leading/trailing whitespace
    
    return text


def extract_sections(text: str, pattern: str = r'^(#+)\s+(.+)$') -> List[Tuple[str, str]]:
    """
    Extract sections from text based on a pattern (e.g., markdown headers).
    
    Args:
        text: The text to extract sections from
        pattern: Regex pattern to identify section headers
        
    Returns:
        List of tuples containing (section_header, section_content)
    """
    sections = []
    lines = text.split('\n')
    
    current_header = "Introduction"
    current_content = []
    
    for line in lines:
        match = re.match(pattern, line.strip())
        if match:
            # Save the previous section if it exists
            if current_content:
                sections.append((current_header, '\n'.join(current_content).strip()))
            
            # Start new section
            current_header = match.group(2).strip()
            current_content = []
        else:
            current_content.append(line)
    
    # Add the final section
    if current_content:
        sections.append((current_header, '\n'.join(current_content).strip()))
    
    return sections


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace in text by converting various whitespace characters to standard spaces.
    
    Args:
        text: The text to normalize
        
    Returns:
        Text with normalized whitespace
    """
    # Replace various whitespace characters with standard spaces
    text = re.sub(r'\u00A0', ' ', text)  # Non-breaking space
    text = re.sub(r'\u2000-\u200F', ' ', text)  # En quad to hair space
    text = re.sub(r'\u2028-\u2029', '\n', text)  # Line separator to newline
    
    # Normalize line endings
    text = re.sub(r'\r\n', '\n', text)  # Convert Windows line endings
    text = re.sub(r'\r', '\n', text)    # Convert Mac line endings
    
    return text


def remove_special_characters(text: str, preserve_formatting: bool = True) -> str:
    """
    Remove special characters from text while optionally preserving formatting.
    
    Args:
        text: The text to clean
        preserve_formatting: Whether to preserve common formatting characters
        
    Returns:
        Text with special characters removed
    """
    if preserve_formatting:
        # Keep alphanumeric, spaces, common punctuation, and formatting characters
        text = re.sub(r'[^\w\s\-\.,!?;:\'"()\[\]{}…—–""''\n]', ' ', text)
    else:
        # Only keep alphanumeric and basic whitespace
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    
    return text


def preprocess_book_content(text: str) -> str:
    """
    Apply all preprocessing steps to book content.
    
    Args:
        text: The raw book content
        
    Returns:
        Preprocessed book content ready for chunking
    """
    # Apply preprocessing steps in order
    text = normalize_whitespace(text)
    text = remove_special_characters(text, preserve_formatting=True)
    text = clean_text(text)
    
    return text