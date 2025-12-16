"""Orchestrator agent that routes queries to the appropriate agent."""

from typing import Dict, Any
from agents.retrieval_agent import RetrievalAgent
from agents.selection_agent import SelectionAgent
from services.cohere_service import CohereService
from vector_store.qdrant_client import QdrantVectorStore
from config import settings


class OrchestratorAgent:
    """Agent that determines which specialized agent should handle a request."""

    def __init__(self):
        """Initialize the orchestrator with required services."""
        self.cohere_service = CohereService()
        self.vector_store = QdrantVectorStore()
        self.retrieval_agent = RetrievalAgent(self.cohere_service, self.vector_store)
        self.selection_agent = SelectionAgent(self.cohere_service)

    async def route_request(self, query: str, selected_text: str = None) -> Dict[str, Any]:
        """
        Route the incoming request to the appropriate agent based on input.

        Args:
            query: The user's query
            selected_text: Optional text selected by the user (if any)

        Returns:
            Dictionary containing the response, mode, and citations
        """
        # If selected text exists, use selection-only mode
        if selected_text and selected_text.strip():
            return await self.selection_agent.process_selection(selected_text, query)
        else:
            # Otherwise use RAG (retrieval-augmented generation)
            return await self.retrieval_agent.process_query(query)