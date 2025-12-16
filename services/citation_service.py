"""Service for managing and enhancing citations."""

from typing import List, Dict, Any
from vector_store.qdrant_client import QdrantVectorStore
from db.session import SessionLocal
from db.models import ChunkMetadata


class CitationService:
    """Service for managing citations and retrieving detailed source information."""

    def __init__(self):
        """Initialize the citation service."""
        self.vector_store = QdrantVectorStore()

    def enhance_citations(self, citation_ids: List[str]) -> List[Dict[str, Any]]:
        """
        Enhance citation information with detailed source metadata.

        Args:
            citation_ids: List of citation IDs to enhance

        Returns:
            List of enhanced citation dictionaries
        """
        enhanced_citations = []

        for citation_id in citation_ids:
            # Get detailed information from Qdrant
            qdrant_info = self.vector_store.get_by_id(citation_id)

            # Get additional metadata from Postgres
            db = SessionLocal()
            try:
                chunk_metadata = db.query(ChunkMetadata).filter(
                    ChunkMetadata.chunk_id == citation_id
                ).first()
            finally:
                db.close()

            # Combine information from both sources
            enhanced_citation = {
                "source_id": citation_id,
                "excerpt": qdrant_info.get("text", "") if qdrant_info else "",
                "page_reference": chunk_metadata.page_reference if chunk_metadata else None,
                "section": chunk_metadata.section if chunk_metadata else qdrant_info.get("metadata", {}).get("section") if qdrant_info else None,
                "chapter": chunk_metadata.chapter if chunk_metadata else qdrant_info.get("metadata", {}).get("chapter") if qdrant_info else None,
                "source_file": chunk_metadata.source_file if chunk_metadata else qdrant_info.get("metadata", {}).get("source_file") if qdrant_info else None,
                "token_count": chunk_metadata.token_count if chunk_metadata else qdrant_info.get("metadata", {}).get("token_count") if qdrant_info else None,
                "score": qdrant_info.get("score") if qdrant_info else None
            }

            enhanced_citations.append(enhanced_citation)

        return enhanced_citations

    def format_citations_for_response(self, citations: List[Dict[str, Any]], max_excerpt_length: int = 200) -> List[Dict[str, Any]]:
        """
        Format citations for API response with consistent structure.

        Args:
            citations: List of citation dictionaries to format
            max_excerpt_length: Maximum length for excerpt text

        Returns:
            List of formatted citation dictionaries
        """
        formatted_citations = []

        for citation in citations:
            # Truncate excerpt if too long
            excerpt = citation.get("excerpt", "")
            if len(excerpt) > max_excerpt_length:
                excerpt = excerpt[:max_excerpt_length] + "..."

            formatted_citation = {
                "source_id": citation.get("source_id", ""),
                "excerpt": excerpt,
                "page_reference": citation.get("page_reference"),
                "section": citation.get("section"),
                "chapter": citation.get("chapter"),
                "source_file": citation.get("source_file"),
                "score": citation.get("score")
            }

            formatted_citations.append(formatted_citation)

        return formatted_citations

    def get_full_source_text(self, citation_id: str) -> str:
        """
        Retrieve the full text of a source chunk.

        Args:
            citation_id: The ID of the citation to retrieve

        Returns:
            Full text of the source chunk
        """
        qdrant_info = self.vector_store.get_by_id(citation_id)
        return qdrant_info.get("text", "") if qdrant_info else ""