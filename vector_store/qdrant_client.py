"""Qdrant vector store client for managing embeddings."""

from qdrant_client import QdrantClient
from qdrant_client.http import models
from typing import List, Dict, Optional, Union
from config import settings
import uuid
from utils.logging import logger


class QdrantVectorStore:
    """Wrapper for Qdrant vector operations."""

    COLLECTION_NAME = "book_chunks"
    # Update to match your Cohere model's embedding size (768 for embed-multilingual-v2.0)
    VECTOR_SIZE = 768  # Updated to match embed-multilingual-v2.0 embedding size

    def __init__(self):
        """Initialize Qdrant client."""
        logger.info(f"Initializing Qdrant client with URL: {settings.qdrant_url}")
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            # Use HTTPS for secure connection
        )

        # Check if collection exists, create if not
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """Check if collection exists, create if not."""
        logger.info(f"Checking if collection '{self.COLLECTION_NAME}' exists")
        try:
            collection_info = self.client.get_collection(self.COLLECTION_NAME)
            logger.info(f"Collection '{self.COLLECTION_NAME}' already exists. Points count: {collection_info.points_count}")
        except Exception as e:
            logger.info(f"Collection '{self.COLLECTION_NAME}' does not exist, creating it: {str(e)}")
            # Collection doesn't exist, create it
            self.client.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=models.VectorParams(size=self.VECTOR_SIZE, distance=models.Distance.COSINE),
            )
            logger.info(f"Collection '{self.COLLECTION_NAME}' created successfully")

    def store_embeddings(self, texts: List[str], embeddings: List[List[float]],
                        metadata_list: List[Dict] = None) -> List[str]:
        """
        Store embeddings in Qdrant with associated text and metadata.

        Args:
            texts: List of text chunks to store
            embeddings: List of embedding vectors corresponding to the texts
            metadata_list: Optional list of metadata dictionaries for each text

        Returns:
            List of IDs of the stored vectors
        """
        if metadata_list is None:
            metadata_list = [{}] * len(texts)

        logger.info(f"Storing {len(texts)} embeddings in Qdrant")

        # Generate unique IDs for each point
        ids = [str(uuid.uuid4()) for _ in range(len(texts))]

        # Prepare points for insertion
        points = []
        for i, (text, embedding, metadata) in enumerate(zip(texts, embeddings, metadata_list)):
            payload = {
                "text": text,
                "chunk_id": ids[i],
                **metadata  # Merge additional metadata
            }

            points.append(models.PointStruct(
                id=ids[i],
                vector=embedding,
                payload=payload
            ))

        # Upsert points to Qdrant
        logger.info("Upserting points to Qdrant...")
        self.client.upsert(
            collection_name=self.COLLECTION_NAME,
            points=points
        )
        logger.info("Points successfully upserted to Qdrant")

        return ids

    def search(self, query_embedding: List[float], top_k: int = 10) -> List[Dict]:
        """
        Search for similar embeddings in Qdrant.

        Args:
            query_embedding: Embedding vector to search for similar vectors
            top_k: Number of top results to return

        Returns:
            List of dictionaries containing matched text, metadata, and similarity scores
        """
        logger.info(f"Performing search with top_k={top_k}")

        # Ensure the query_embedding has the correct size
        if len(query_embedding) != self.VECTOR_SIZE:
            logger.error(f"Query embedding size {len(query_embedding)} does not match expected size {self.VECTOR_SIZE}")
            # If there's a size mismatch, return an empty result to prevent crashes
            return []

        # First, try the newer query API which is standard in newer versions of qdrant-client
        try:
            # Using the query_points method which is the current standard in qdrant-client 1.16+
            search_result = self.client.query_points(
                collection_name=self.COLLECTION_NAME,
                query=query_embedding,
                limit=top_k
            )
            results = search_result.points
            logger.info(f"Search completed with query_points, found {len(results)} results")
        except Exception as e:
            logger.error(f"Error during Qdrant search with query_points: {str(e)}")
            # Fallback to older search API if query_points fails
            try:
                results = self.client.search(
                    collection_name=self.COLLECTION_NAME,
                    query_vector=query_embedding,
                    limit=top_k
                )
                logger.info(f"Search completed with fallback search, found {len(results)} results")
            except Exception as fallback_error:
                logger.error(f"Fallback search also failed: {str(fallback_error)}")
                available_methods = [method for method in dir(self.client) if not method.startswith('_')]
                logger.error(f"Available QdrantClient methods: {available_methods}")
                raise AttributeError(f"QdrantClient search failed. query_points error: {str(e)}, fallback error: {str(fallback_error)}")

        return [
            {
                "id": result.id,
                "text": result.payload.get("text", ""),
                "chunk_id": result.payload.get("chunk_id", ""),
                "metadata": {k: v for k, v in result.payload.items() if k not in ["text", "chunk_id"]},
                "score": getattr(result, 'score', getattr(result, 'similarity', 0.0))
            }
            for result in results
        ]

    def get_by_id(self, point_id: str) -> Optional[Dict]:
        """
        Retrieve a specific point by ID.

        Args:
            point_id: ID of the point to retrieve

        Returns:
            Dictionary containing the point's data or None if not found
        """
        points = self.client.retrieve(
            collection_name=self.COLLECTION_NAME,
            ids=[point_id]
        )

        if not points:
            return None

        point = points[0]
        return {
            "id": point.id,
            "text": point.payload.get("text", ""),
            "chunk_id": point.payload.get("chunk_id", ""),
            "metadata": {k: v for k, v in point.payload.items() if k not in ["text", "chunk_id"]},
        }

    def get_collection_info(self) -> Dict:
        """
        Get information about the collection.

        Returns:
            Dictionary with collection statistics
        """
        collection_info = self.client.get_collection(self.COLLECTION_NAME)
        return {
            "vectors_count": collection_info.vectors_count,
            "points_count": collection_info.points_count,
        }

    def delete_collection(self) -> bool:
        """
        Delete the entire collection (use with caution!).

        Returns:
            True if successful, False otherwise
        """
        try:
            self.client.delete_collection(self.COLLECTION_NAME)
            logger.info(f"Collection '{self.COLLECTION_NAME}' deleted successfully")
            return True
        except Exception as e:
            logger.error(f"Error deleting collection: {str(e)}")
            return False

    def count_points(self) -> int:
        """
        Count the number of points in the collection.

        Returns:
            Number of points in the collection
        """
        collection_info = self.client.get_collection(self.COLLECTION_NAME)
        return collection_info.points_count