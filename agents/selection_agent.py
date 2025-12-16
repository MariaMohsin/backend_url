"""Selection-only agent for processing user-provided text."""

from typing import Dict, Any
from services.cohere_service import CohereService
from schemas.chat_schemas import Citation
from utils.logging import log_chat_interaction


class SelectionAgent:
    """Agent that processes only user-provided text without retrieval."""

    def __init__(self, cohere_service: CohereService):
        """
        Initialize the selection agent with required services.

        Args:
            cohere_service: Instance of Cohere service for text generation
        """
        self.cohere_service = cohere_service

    async def process_selection(self, selected_text: str, query: str) -> Dict[str, Any]:
        """
        Process a question based only on the provided selected text.

        Args:
            selected_text: The text selected by the user
            query: The user's query about the selected text

        Returns:
            Dictionary containing the answer, mode, and citations
        """
        # Construct the prompt with selected text and query
        prompt = f"""
        Selected text:
        {selected_text}

        Question: {query}

        Based only on the provided selected text, please answer the question.
        Do not use any external knowledge or information not present in the selected text.
        If the answer is not in the selected text, respond with "Answer not found in selection".

        Answer:
        """

        # Generate the answer using Cohere
        answer = self.cohere_service.generate_text(prompt)

        # Create a citation for the selected text
        citation = Citation(
            source_id="user_selection",
            excerpt=selected_text[:200] + "..." if len(selected_text) > 200 else selected_text,
            page_reference=1,  # Provide a default value to prevent validation errors
            section="user_selection"  # Provide a default value to prevent validation errors
        )

        # Log the interaction for audit purposes
        log_chat_interaction(
            session_id="temp_session_id",  # In a real implementation, this would come from the request
            question=query,  # Changed to match parameter name
            answer=answer,
            mode="selection-only",
            citations=[citation.dict()]
        )

        return {
            "answer": answer,
            "mode": "selection-only",
            "citations": [citation.dict()],
            "session_id": "temp_session_id"
        }