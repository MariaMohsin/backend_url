"""Qdrant vector store integration."""

from qdrant_client import QdrantClient, models
from qdrant_client.models import PointStruct, Distance, VectorParams
from typing import List, Dict, Tuple, Optional
from backend.config import settings
import uuid


class QdrantVectorStore:
    """Wrapper for Qdrant vector operations."""
    
    COLLECTION_NAME = "book_embeddings"
    VECTOR_SIZE = 768  # Gemini embedding-001 uses 768 dimensions
    
    def __init__(self):
        """Initialize Qdrant client."""
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
    
    def create_collection(self) -> bool:
        """
        Create collection if it doesn't exist.
        
        Returns:
            True if created, False if already exists
        """
        try:
            # Check if collection exists
            self.client.get_collection(self.COLLECTION_NAME)
            return False  # Already exists
        except Exception:
            # Collection doesn't exist, create it
            self.client.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=self.VECTOR_SIZE,
                    distance=Distance.COSINE,
                ),
            )
            return True
    
    def add_points(self, embeddings: List[Tuple[str, List[float], Dict]]) -> List[str]:
        """
        Add embedding points to collection.
        
        Args:
            embeddings: List of (text, vector, metadata) tuples
        
        Returns:
            List of point IDs
        """
        points = []
        point_ids = []
        
        for text, vector, metadata in embeddings:
            point_id = str(uuid.uuid4())
            payload = {
                "text": text,
                "metadata": metadata,
            }
            points.append(PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            ))
            point_ids.append(point_id)
        
        # Upsert points (insert or update)
        self.client.upsert(
            collection_name=self.COLLECTION_NAME,
            points=points,
        )
        
        return point_ids
    
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict]:
        """
        Search for similar embeddings.
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            score_threshold: Minimum similarity score
        
        Returns:
            List of search results with text and metadata
        """
        results = self.client.search(
            collection_name=self.COLLECTION_NAME,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
        )
        
        output = []
        for result in results:
            output.append({
                "id": result.id,
                "score": result.score,
                "text": result.payload.get("text", ""),
                "metadata": result.payload.get("metadata", {}),
            })
        
        return output
    
    def get_point(self, point_id: str) -> Optional[Dict]:
        """Get a specific point by ID."""
        try:
            points = self.client.retrieve(
                collection_name=self.COLLECTION_NAME,
                ids=[point_id],
            )
            if points:
                p = points[0]
                return {
                    "id": p.id,
                    "text": p.payload.get("text", ""),
                    "metadata": p.payload.get("metadata", {}),
                }
        except Exception:
            pass
        return None
    
    def delete_point(self, point_id: str) -> bool:
        """Delete a point by ID."""
        try:
            self.client.delete(
                collection_name=self.COLLECTION_NAME,
                points_selector=models.PointIdsList(
                    idxs=[point_id],
                ),
            )
            return True
        except Exception:
            return False
    
    def get_collection_info(self) -> Dict:
        """Get collection statistics."""
        try:
            info = self.client.get_collection(self.COLLECTION_NAME)
            return {
                "points_count": info.points_count,
                "vectors_count": info.vectors_count,
                "segments_count": len(info.config.params.segment_count),
            }
        except Exception:
            return {}
    
    def delete_collection(self) -> bool:
        """Delete the entire collection."""
        try:
            self.client.delete_collection(self.COLLECTION_NAME)
            return True
        except Exception:
            return False
