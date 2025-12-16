"""Pydantic schemas for chat API."""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime


class ChatRequest(BaseModel):
    """Request model for /chat endpoint."""
    
    query: str = Field(..., description="User's question")
    selected_text: Optional[str] = Field(None, description="Optional user-selected text")
    session_id: Optional[str] = Field(None, description="Session ID for conversation tracking")
    
    class Config:
        example = {
            "query": "What is ROS2?",
            "selected_text": None,
            "session_id": "session-123",
        }


class CitationInfo(BaseModel):
    """Citation information for retrieved content."""
    
    index: int
    text: str
    score: Optional[float] = None
    metadata: Optional[Dict] = None
    id: Optional[str] = None


class ChatResponse(BaseModel):
    """Response model for /chat endpoint."""
    
    answer: str = Field(..., description="The agent's answer")
    citations: List[CitationInfo] = Field(default=[], description="Retrieved or referenced content")
    agent_type: str = Field(..., description="Which agent was used: 'retrieval' or 'selection'")
    routing_reason: Optional[str] = Field(None, description="Why this agent was chosen")
    query: str = Field(..., description="The original query")
    session_id: Optional[str] = Field(None, description="Session ID")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        example = {
            "answer": "ROS2 is a flexible middleware for writing robotic software.",
            "citations": [
                {
                    "index": 1,
                    "text": "ROS2 is the next generation of ROS...",
                    "score": 0.92,
                    "metadata": {"section": "Introduction"},
                    "id": "chunk-123",
                }
            ],
            "agent_type": "retrieval",
            "routing_reason": "Query requires book knowledge",
            "query": "What is ROS2?",
            "session_id": "session-123",
        }


class IndexRequest(BaseModel):
    """Request model for /index endpoint."""
    
    book_content: str = Field(..., description="Raw book text/markdown to index")
    collection_reset: bool = Field(False, description="If true, clear existing index before indexing")
    
    class Config:
        example = {
            "book_content": "# Chapter 1\n\nROS2 is...",
            "collection_reset": False,
        }


class IndexResponse(BaseModel):
    """Response model for /index endpoint."""
    
    success: bool
    chunks_indexed: int
    embeddings_created: int
    collection_info: Optional[Dict] = None
    message: str = Field(..., description="Status message")
