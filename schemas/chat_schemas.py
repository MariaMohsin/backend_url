"""Pydantic schemas for chat API requests and responses."""

from pydantic import BaseModel
from typing import List, Optional, Dict
from uuid import UUID
from datetime import datetime


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    query: str  # Changed from 'question' to match frontend API
    selected_text: Optional[str] = None
    session_id: Optional[str] = None


class Citation(BaseModel):
    """Model for citation information."""

    source_id: str
    excerpt: str
    page_reference: Optional[int] = None
    section: Optional[str] = None
    score: Optional[float] = None


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    answer: str
    mode: str  # "rag" or "selection-only"
    citations: List[Citation] = []
    session_id: str
    timestamp: datetime = datetime.utcnow()


class IndexRequest(BaseModel):
    """Request model for index endpoint."""

    book_content: str
    book_metadata: Dict[str, str] = {}


class IndexResponse(BaseModel):
    """Response model for index endpoint."""

    success: bool
    chunks_indexed: int
    message: str


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: str
    version: str
    timestamp: datetime = datetime.utcnow()