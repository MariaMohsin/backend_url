"""API endpoints for chat functionality."""

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session
from typing import Dict, Any
import uuid

from db.session import get_db
from schemas.chat_schemas import ChatRequest, ChatResponse
from agents.orchestrator_agent import OrchestratorAgent
from utils.logging import log_api_request
from middleware.rate_limiting import check_rate_limit


router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: Request, chat_request: ChatRequest, db: Session = Depends(get_db)):
    """
    Chat endpoint that processes user questions and returns answers.

    Supports both RAG (retrieval-augmented generation) and selection-only modes.
    """
    # Check rate limit
    check_rate_limit(request)

    # Log the API request
    log_api_request("/api/chat", "POST")

    try:
        # Initialize orchestrator agent
        orchestrator = OrchestratorAgent()

        # Route the request based on whether selected text is provided
        result = await orchestrator.route_request(
            query=chat_request.query,  # Changed from 'question' to 'query'
            selected_text=chat_request.selected_text
        )

        # Generate session ID if not provided
        session_id = chat_request.session_id or str(uuid.uuid4())

        # Ensure the result has the expected format
        return ChatResponse(
            answer=str(result.get("answer", "No answer provided")),
            mode=str(result.get("mode", "unknown")),
            citations=result.get("citations", []),
            session_id=session_id
        )
    except Exception as e:
        # Log the error for debugging
        print(f"Error in chat endpoint: {str(e)}")

        # Always return a properly formatted response, even for errors
        return ChatResponse(
            answer=f"Error: {str(e)}",
            mode="error",
            citations=[],
            session_id=chat_request.session_id or str(uuid.uuid4())
        )