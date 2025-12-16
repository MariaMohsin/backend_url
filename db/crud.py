"""CRUD operations for database models."""

from sqlalchemy.orm import Session
from sqlalchemy import desc
from datetime import datetime
from uuid import UUID
from typing import List, Optional
import json

from db.models import BookChunk, ConversationTurn


class BookChunkCRUD:
    """CRUD operations for BookChunk model."""

    @staticmethod
    def create(
        db: Session,
        chunk_index: int,
        content: str,
        token_count: int,
        embedding_id: Optional[str] = None,
        source_section: Optional[str] = None,
        page_number: Optional[int] = None,
    ) -> BookChunk:
        """Create a new book chunk."""
        chunk = BookChunk(
            chunk_index=chunk_index,
            content=content,
            token_count=token_count,
            embedding_id=embedding_id,
            source_section=source_section,
            page_number=page_number,
        )
        db.add(chunk)
        db.commit()
        db.refresh(chunk)
        return chunk

    @staticmethod
    def get_by_id(db: Session, chunk_id: UUID) -> Optional[BookChunk]:
        """Get chunk by ID."""
        return db.query(BookChunk).filter(BookChunk.id == chunk_id).first()

    @staticmethod
    def get_all(db: Session, skip: int = 0, limit: int = 100) -> List[BookChunk]:
        """Get all chunks with pagination."""
        return db.query(BookChunk).offset(skip).limit(limit).all()

    @staticmethod
    def get_by_embedding_id(db: Session, embedding_id: str) -> Optional[BookChunk]:
        """Get chunk by Qdrant embedding ID."""
        return db.query(BookChunk).filter(BookChunk.embedding_id == embedding_id).first()

    @staticmethod
    def get_by_indices(db: Session, indices: List[int]) -> List[BookChunk]:
        """Get chunks by a list of indices."""
        return db.query(BookChunk).filter(BookChunk.chunk_index.in_(indices)).all()

    @staticmethod
    def delete(db: Session, chunk_id: UUID) -> bool:
        """Delete a chunk by ID."""
        chunk = db.query(BookChunk).filter(BookChunk.id == chunk_id).first()
        if chunk:
            db.delete(chunk)
            db.commit()
            return True
        return False

    @staticmethod
    def get_count(db: Session) -> int:
        """Get total number of chunks."""
        return db.query(BookChunk).count()


class ConversationCRUD:
    """CRUD operations for ConversationTurn model."""

    @staticmethod
    def create(
        db: Session,
        session_id: str,
        user_query: str,
        agent_response: str,
        agent_used: str,
        routing_reason: Optional[str] = None,
        retrieved_chunks: Optional[List[dict]] = None,
        citations: Optional[List[str]] = None,
        latency_ms: Optional[float] = None,
    ) -> ConversationTurn:
        """Create a new conversation turn."""
        turn = ConversationTurn(
            session_id=session_id,
            user_query=user_query,
            agent_response=agent_response,
            agent_used=agent_used,
            routing_reason=routing_reason,
            retrieved_chunks=json.dumps(retrieved_chunks) if retrieved_chunks else None,
            citations=json.dumps(citations) if citations else None,
            latency_ms=latency_ms,
        )
        db.add(turn)
        db.commit()
        db.refresh(turn)
        return turn

    @staticmethod
    def get_session_history(db: Session, session_id: str, limit: int = 50) -> List[ConversationTurn]:
        """Get conversation history for a session."""
        return (
            db.query(ConversationTurn)
            .filter(ConversationTurn.session_id == session_id)
            .order_by(desc(ConversationTurn.created_at))
            .limit(limit)
            .all()
        )

    @staticmethod
    def get_by_id(db: Session, turn_id: UUID) -> Optional[ConversationTurn]:
        """Get conversation turn by ID."""
        return db.query(ConversationTurn).filter(ConversationTurn.id == turn_id).first()

    @staticmethod
    def get_all(db: Session, skip: int = 0, limit: int = 100) -> List[ConversationTurn]:
        """Get all conversation turns with pagination."""
        return (
            db.query(ConversationTurn)
            .order_by(desc(ConversationTurn.created_at))
            .offset(skip)
            .limit(limit)
            .all()
        )
