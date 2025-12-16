"""Error handling and fallback utilities for the RAG chatbot."""

from typing import Any, Dict
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from utils.logging import log_error


async def generic_exception_handler(request: Request, exc: Exception):
    """
    Generic exception handler for unhandled exceptions.

    Args:
        request: The incoming request
        exc: The exception that occurred

    Returns:
        JSON response with error details
    """
    log_error(exc, f"Unhandled exception in {request.url.path}")

    return JSONResponse(
        status_code=500,
        content={"message": "An internal server error occurred", "success": False}
    )


def validation_exception_handler(request: Request, exc: HTTPException):
    """
    Exception handler for validation errors.

    Args:
        request: The incoming request
        exc: The validation exception

    Returns:
        JSON response with error details
    """
    log_error(exc, f"Validation error in {request.url.path}")

    return JSONResponse(
        status_code=exc.status_code,
        content={"message": str(exc.detail), "success": False}
    )


def handle_cohere_error(error: Exception, context: str = "") -> str:
    """
    Handle errors from Cohere API calls.

    Args:
        error: The error from Cohere
        context: Context information about where the error occurred

    Returns:
        Fallback response or re-raised error
    """
    log_error(error, f"Cohere API error in {context}")

    # Return a safe fallback response
    return "I'm unable to process your request at the moment. Please try again later."


def handle_qdrant_error(error: Exception, context: str = "") -> str:
    """
    Handle errors from Qdrant API calls.

    Args:
        error: The error from Qdrant
        context: Context information about where the error occurred

    Returns:
        Fallback response or re-raised error
    """
    log_error(error, f"Qdrant API error in {context}")

    # Return a safe fallback response
    return "I'm unable to search the book content at the moment. Please try again later."


def handle_database_error(error: Exception, context: str = ""):
    """
    Handle errors from database operations.

    Args:
        error: The error from database operations
        context: Context information about where the error occurred
    """
    log_error(error, f"Database error in {context}")

    # Re-raise as HTTP error for API endpoints
    raise HTTPException(status_code=500, detail="Database operation failed")


def graceful_error_response(error_type: str, user_message: str = None) -> Dict[str, Any]:
    """
    Generate a graceful error response for the user.

    Args:
        error_type: Type of error that occurred
        user_message: Optional custom message for the user

    Returns:
        Dictionary with error response structure
    """
    error_messages = {
        "cohere": user_message or "I'm having trouble processing this right now. The language model is not responding as expected.",
        "qdrant": user_message or "I'm having trouble accessing the book content right now. The search system is not responding as expected.",
        "database": user_message or "I'm having trouble accessing stored information right now. The database is not responding as expected.",
        "network": user_message or "I'm having trouble connecting to external services right now. Please check your connection and try again.",
        "general": user_message or "I encountered an error while processing your request. Please try again later."
    }

    return {
        "answer": error_messages.get(error_type, error_messages["general"]),
        "mode": "error",
        "citations": [],
        "session_id": "error_session",
        "error_type": error_type
    }