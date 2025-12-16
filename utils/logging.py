"""Logging and audit trail system for the RAG chatbot."""

import logging
import sys
from datetime import datetime
from typing import Dict, Any
from config import settings


def setup_logging():
    """
    Set up the application logging system.

    Configures logging based on the environment settings.
    """
    # Create a custom logger
    logger = logging.getLogger("rag_chatbot")
    logger.setLevel(getattr(logging, settings.log_level.upper()))

    # Clear any existing handlers
    logger.handlers.clear()

    # Create handlers
    console_handler = logging.StreamHandler(sys.stdout)

    # Create formatters and add it to handlers
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)

    # Add handlers to the logger
    logger.addHandler(console_handler)

    # Also set the root logger to the same level
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.log_level.upper()))

    return logger


# Initialize the logger
logger = setup_logging()


def log_chat_interaction(session_id: str, question: str, answer: str, mode: str,
                        citations: list = None, metadata: Dict[str, Any] = None):
    """
    Log chat interactions for audit purposes.

    Args:
        session_id: Unique identifier for the conversation session
        question: The user's question
        answer: The AI's response
        mode: The mode used ('rag' or 'selection-only')
        citations: List of citations used in the response
        metadata: Additional metadata about the interaction
    """
    if citations is None:
        citations = []
    if metadata is None:
        metadata = {}

    logger.info(f"Chat Interaction - Session: {session_id}, Mode: {mode}")
    logger.info(f"Question: {question}")
    logger.info(f"Answer: {answer}")
    logger.info(f"Citations: {len(citations)} items")
    logger.info(f"Metadata: {metadata}")


def log_indexing_operation(chunks_count: int, book_title: str = "", metadata: Dict[str, Any] = None):
    """
    Log indexing operations for audit purposes.

    Args:
        chunks_count: Number of chunks indexed
        book_title: Title of the book being indexed
        metadata: Additional metadata about the indexing operation
    """
    if metadata is None:
        metadata = {}

    logger.info(f"Indexing Operation - Book: {book_title}, Chunks: {chunks_count}")
    logger.info(f"Metadata: {metadata}")


def log_error(error: Exception, context: str = ""):
    """
    Log errors with context.

    Args:
        error: The exception that occurred
        context: Context information about where the error occurred
    """
    logger.error(f"Error in {context}: {str(error)}", exc_info=True)


def log_api_request(endpoint: str, method: str, user_agent: str = "", ip_address: str = ""):
    """
    Log API requests for monitoring and security.

    Args:
        endpoint: The API endpoint that was called
        method: The HTTP method used (GET, POST, etc.)
        user_agent: The user agent string from the request
        ip_address: The IP address of the requester
    """
    logger.info(f"API Request - {method} {endpoint}, IP: {ip_address}, User-Agent: {user_agent}")