"""Chat API endpoints."""

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
import uuid
import time

from schemas.chat import ChatRequest, ChatResponse, IndexRequest, IndexResponse
from agents.orchestrator import OrchestratorAgent
from db.session import get_db
from db.crud import ConversationCRUD
from rag.chunking import chunk_text
from rag.embeddings import generate_embedding_sync
from rag.qdrant import QdrantVectorStore

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: Session = Depends(get_db),
) -> ChatResponse:
    """
    Chat endpoint - processes query and returns grounded answer.

    Routes to either retrieval or selection agent based on input.
    """
    try:
        start_time = time.time()

        # Use session ID or generate one
        session_id = request.session_id or str(uuid.uuid4())

        # Initialize orchestrator
        orchestrator = OrchestratorAgent()

        # Run orchestrator to get response
        result = await orchestrator.run(
            user_query=request.query,
            selected_text=request.selected_text,
        )

        # Calculate latency
        latency_ms = (time.time() - start_time) * 1000

        # Store in database for audit
        try:
            citations = [str(c) for c in result.get("citations", [])]
            ConversationCRUD.create(
                db=db,
                session_id=session_id,
                user_query=request.query,
                agent_response=result.get("answer", ""),
                agent_used=result.get("agent_type", "unknown"),
                routing_reason=result.get("routing_reason"),
                retrieved_chunks=result.get("retrieved_chunks", []),
                citations=citations,
                latency_ms=latency_ms,
            )
        except Exception as e:
            # Log but don't fail if database write fails
            print(f"Warning: Failed to log conversation: {e}")

        # Build response
        return ChatResponse(
            answer=result.get("answer", ""),
            citations=result.get("citations", []),
            agent_type=result.get("agent_type", "unknown"),
            routing_reason=result.get("routing_reason"),
            query=request.query,
            session_id=session_id,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")


@router.post("/index", response_model=IndexResponse)
async def index_book(request: IndexRequest) -> IndexResponse:
    """
    Index endpoint - processes book content and creates embeddings.

    Chunks text, generates embeddings, and stores in Qdrant.
    """
    try:
        vector_store = QdrantVectorStore()

        # Reset collection if requested
        if request.collection_reset:
            vector_store.delete_collection()

        # Create collection
        vector_store.create_collection()

        # Chunk the text
        chunks = chunk_text(
            text=request.book_content,
            chunk_size=1000,
            overlap=100,
        )

        # Generate embeddings and store
        embeddings_to_store = []
        for i, (chunk_text, token_count) in enumerate(chunks):
            try:
                embedding = generate_embedding_sync(chunk_text)
                embeddings_to_store.append((
                    chunk_text,
                    embedding,
                    {
                        "chunk_index": i,
                        "token_count": token_count,
                        "source": "book",
                    }
                ))
            except Exception as e:
                print(f"Warning: Failed to embed chunk {i}: {e}")
                continue

        # Store all embeddings
        if embeddings_to_store:
            vector_store.add_points(embeddings_to_store)

        # Get collection info
        collection_info = vector_store.get_collection_info()

        return IndexResponse(
            success=True,
            chunks_indexed=len(chunks),
            embeddings_created=len(embeddings_to_store),
            collection_info=collection_info,
            message=f"Successfully indexed {len(embeddings_to_store)} chunks",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error indexing book: {str(e)}")


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "version": "0.1.0"}
