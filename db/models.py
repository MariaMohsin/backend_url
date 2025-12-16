"""SQLAlchemy models for the RAG chatbot database."""

from sqlalchemy import Column, String, Integer, DateTime, Text, JSON, Float
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime
import uuid

Base = declarative_base()


class ChunkMetadata(Base):
    """Represents metadata for a chunk of book content in the vector database."""

    __tablename__ = "chunk_metadata"

    chunk_id = Column(String, primary_key=True, index=True)  # Maps to Qdrant point ID
    chapter = Column(String, nullable=True)
    section = Column(String, nullable=True)
    page_reference = Column(Integer, nullable=True)
    token_count = Column(Integer, nullable=False)
    source_file = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def __repr__(self):
        return f"<ChunkMetadata(chunk_id={self.chunk_id}, chapter={self.chapter}, section={self.section})>"


class ChatLog(Base):
    """Stores chat interactions for audit and analysis."""

    __tablename__ = "chat_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String, index=True, nullable=False)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    mode = Column(String(20), nullable=False)  # 'rag' or 'selection-only'
    citations = Column(JSON, nullable=True)  # JSON array of citation objects
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    extra_metadata = Column(JSON, nullable=True)  # Additional metadata about the interaction

    def __repr__(self):
        return f"<ChatLog(session_id={self.session_id}, mode={self.mode}, timestamp={self.timestamp})>"