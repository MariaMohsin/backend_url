"""Selection tool implementation."""

from typing import Optional


def process_selected_text(selected_text: str, question: str) -> str:
    """
    Process user-selected text for analysis.
    
    Args:
        selected_text: The text the user selected
        question: The user's question about the text
    
    Returns:
        Analysis of the selected text
    """
    if not selected_text or not selected_text.strip():
        return "Error: No selected text provided. Please provide text to analyze."
    
    if not question or not question.strip():
        return "Error: No question provided. Please ask a question about the selected text."
    
    return f"Analyzing selected text: {selected_text[:100]}... for question: {question}"


def validate_selection_mode(user_input: str) -> bool:
    """
    Check if user input indicates selection-only mode.
    
    Returns True if user has provided specific text to analyze.
    """
    # Heuristics: selection mode if user mentions "selected", "this text", "this part", etc.
    selection_keywords = [
        "selected",
        "this text",
        "this part",
        "highlighted",
        "extract from",
        "about this",
    ]
    
    input_lower = user_input.lower()
    return any(keyword in input_lower for keyword in selection_keywords)
