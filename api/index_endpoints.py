"""API endpoints for book indexing functionality."""

from fastapi import APIRouter, HTTPException, Request
from typing import Dict, Any

from schemas.chat_schemas import IndexRequest, IndexResponse
from services.indexing_service import index_book_content
from utils.logging import log_api_request
from middleware.rate_limiting import check_rate_limit


router = APIRouter(prefix="/api", tags=["index"])


@router.post("/index", response_model=IndexResponse)
async def index_endpoint(request: Request, index_request: IndexRequest):
    """
    Index endpoint that processes book content and stores it in the vector database.

    This endpoint chunks the book content, generates embeddings, and stores them
    in Qdrant while saving metadata in Neon Postgres.
    """
    # Check rate limit
    check_rate_limit(request)

    # Log the API request
    log_api_request("/api/index", "POST")

    try:
        result = await index_book_content(
            book_content=index_request.book_content,
            book_metadata=index_request.book_metadata
        )
        return IndexResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")