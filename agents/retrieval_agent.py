"""Retrieval agent for RAG operations."""

from typing import Dict, List, Any
from services.cohere_service import CohereService
from vector_store.qdrant_client import QdrantVectorStore
from schemas.chat_schemas import Citation
from utils.logging import log_chat_interaction, logger


class RetrievalAgent:
    """Agent that performs RAG (retrieval-augmented generation) operations."""

    def __init__(self, cohere_service: CohereService, vector_store: QdrantVectorStore):
        """
        Initialize the retrieval agent with required services.

        Args:
            cohere_service: Instance of Cohere service for embeddings and text generation
            vector_store: Instance of vector store client for similarity search
        """
        self.cohere_service = cohere_service
        self.vector_store = vector_store

    async def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process a query using RAG (retrieval-augmented generation).

        Args:
            query: The user's query to answer

        Returns:
            Dictionary containing the answer, mode, and citations
        """
        try:
            # Log the incoming query
            logger.info(f"Processing query: {query[:50]}...")

            # Generate embedding for the query
            logger.info("Generating embedding for query...")
            query_embeddings = self.cohere_service.generate_embeddings([query])
            query_embedding = query_embeddings[0]
            logger.info(f"Generated embedding of length: {len(query_embedding)}")

            # Search for relevant chunks in the vector store
            logger.info("Performing Qdrant search...")
            # Increased top_k to 10 to retrieve more chunks for better context
            search_results = self.vector_store.search(query_embedding, top_k=10)
            logger.info(f"Search returned {len(search_results)} results")

            if not search_results:
                # Instead of immediately saying "Answer not found", check if book content exists at all
                collection_info = self.vector_store.get_collection_info()
                logger.info(f"Collection info: {collection_info}")

                if collection_info.get('points_count', 0) == 0:
                    return {
                        "answer": "Please index the book first. No content has been indexed yet.",
                        "mode": "rag",
                        "citations": [],
                        "session_id": "temp_session_id"
                    }
                else:
                    # The book has content but this specific query didn't find matches
                    return {
                        "answer": "I couldn't find specific information about this topic in the book.",
                        "mode": "rag",
                        "citations": [],
                        "session_id": "temp_session_id"
                    }

            # Build context from retrieved chunks
            context_parts = []
            citations = []

            for i, result in enumerate(search_results):
                # Only add chunks with a minimum relevance score (to avoid low-quality matches)
                score = result.get("score", 0.0)
                if score >= 0.1:  # Only include chunks with reasonable similarity
                    context_parts.append(f"Source {i+1} (Score: {score:.2f}): {result['text']}")

                    # Create proper Citation objects that match the Pydantic schema
                    citation = Citation(
                        source_id=result.get("id", "unknown"),
                        excerpt=result["text"][:200] + "..." if len(result["text"]) > 200 else result["text"],
                        page_reference=result["metadata"].get("page_reference") or 1,
                        section=result["metadata"].get("section") or "unknown",
                        score=score
                    )
                    citations.append(citation.dict())

            if not context_parts:
                # If all chunks had low scores, return a different message
                return {
                    "answer": "The book doesn't contain relevant information about this topic.",
                    "mode": "rag",
                    "citations": [],
                    "session_id": "temp_session_id"
                }

            context = "\n\n".join(context_parts)

            # Construct the prompt with context and query
            prompt = f"""
            Context from the book:
            {context}

            Question: {query}

            Based on the provided context from the book, please answer the question comprehensively.
            If the information is partially available, provide what relevant information you have.
            If the information is not available in the context, clearly state that the book doesn't contain specific information about this topic.

            Answer:
            """

            # Generate the answer using Cohere
            logger.info("Generating text response...")
            answer = self.cohere_service.generate_text(prompt)
            logger.info("Response generated successfully")

            # Log the interaction for audit purposes
            log_chat_interaction(
                session_id="temp_session_id",  # In a real implementation, this would come from the request
                question=query,  # Changed from 'question' to 'query' to match the parameter name
                answer=answer,
                mode="rag",
                citations=citations
            )

            return {
                "answer": answer,
                "mode": "rag",
                "citations": citations,
                "session_id": "temp_session_id"
            }
        except AttributeError as e:
            logger.error(f"AttributeError in process_query: {str(e)}")
            if "'QdrantClient' object has no attribute 'search'" in str(e):
                return {
                    "answer": "Error: Vector store connection failed. Please check your Qdrant configuration.",
                    "mode": "error",
                    "citations": [],
                    "session_id": "temp_session_id"
                }
            else:
                raise e
        except Exception as e:
            # Log the specific error for debugging
            logger.error(f"Exception in process_query: {str(e)}")
            return {
                "answer": f"Error processing query: {str(e)}",
                "mode": "error",
                "citations": [],
                "session_id": "temp_session_id"
            }