"""Orchestrator Agent - routes queries to appropriate agent."""

from typing import Dict
from agents.model import GeminiModel
from agents.retrieval_agent import RetrievalAgent
from agents.selection_agent import SelectionAgent
from tools.retrieval_tool import create_routing_tool_definition
import json


class OrchestratorAgent:
    """Triage agent that routes to retrieval or selection agent."""

    def __init__(self):
        """Initialize orchestrator."""
        self.model = GeminiModel()
        self.retrieval_agent = RetrievalAgent()
        self.selection_agent = SelectionAgent()
        self.temperature = 0.0  # Deterministic routing

    async def run(
        self,
        user_query: str,
        selected_text: str = None,
    ) -> Dict:
        """
        Route query to appropriate agent.

        Args:
            user_query: The user's question
            selected_text: Optional user-selected text

        Returns:
            Response from the appropriate agent
        """
        # Determine routing based on rules
        if selected_text and selected_text.strip():
            # User provided selected text -> use selection agent
            return await self._route_to_selection(selected_text, user_query)
        else:
            # No selected text -> use retrieval agent
            return await self._route_to_retrieval(user_query)

    async def _route_to_retrieval(self, query: str) -> Dict:
        """Route to retrieval agent."""
        result = await self.retrieval_agent.run(query)
        result["routing_reason"] = "Full query with retrieval"
        return result

    async def _route_to_selection(self, selected_text: str, question: str) -> Dict:
        """Route to selection agent."""
        result = await self.selection_agent.run(selected_text, question)
        result["routing_reason"] = "Selection-only mode (user provided text)"
        return result

    def _make_routing_decision(
        self,
        user_query: str,
        has_selected_text: bool,
    ) -> str:
        """
        Make deterministic routing decision based on rules.

        Returns:
            "retrieval" or "selection"
        """
        if has_selected_text:
            return "selection"
        return "retrieval"
