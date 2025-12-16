"""Cohere embedding and language model service wrapper."""

import cohere
from typing import List, Union
import asyncio
from config import settings


class CohereService:
    """Wrapper around Cohere API for embeddings and text generation."""

    def __init__(self):
        """Initialize the Cohere client."""
        self.client = cohere.Client(api_key=settings.cohere_api_key)
        self.embed_model = settings.cohere_embed_model
        self.model = settings.cohere_model

    def generate_embeddings(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """
        Generate embeddings for one or more texts using Cohere.

        Args:
            texts: A single text string or list of text strings to embed

        Returns:
            List of embeddings (each embedding is a list of floats)
        """
        if isinstance(texts, str):
            texts = [texts]

        try:
            # For the newer embedding models, we need to specify the input_type
            response = self.client.embed(
                texts=texts,
                model=self.embed_model,
                input_type="search_document"  # or "search_query" depending on use case
            )

            return [embedding for embedding in response.embeddings]
        except Exception as e:
            print(f"Cohere API error in generate_embeddings: {str(e)}")

            if "401" in str(e) or "unauthorized" in str(e).lower():
                raise Exception("Cohere API unauthorized. Please check your API key.")
            elif "429" in str(e) or "rate limit" in str(e).lower():
                raise Exception("Cohere API rate limit exceeded. Please try again later.")
            else:
                raise Exception(f"Cohere API error: {str(e)}")

    def generate_embeddings_async(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """
        Async wrapper for embedding generation (for compatibility with existing code).

        Args:
            texts: A single text string or list of text strings to embed

        Returns:
            List of embeddings (each embedding is a list of floats)
        """
        return self.generate_embeddings(texts)

    def generate_text(self, prompt: str, max_tokens: int = 500) -> str:
        """
        Generate text using Cohere's language model via the chat API.
        The generate API has been deprecated and removed, so we use chat API instead.

        Args:
            prompt: The input prompt for text generation
            max_tokens: Maximum number of tokens to generate

        Returns:
            Generated text response
        """
        try:
            response = self.client.chat(
                message=prompt,
                model=self.model,
                max_tokens=max_tokens,
                temperature=0.3,  # Low temperature for consistent, grounded responses
            )

            return response.text if response and response.text else "No response generated."
        except Exception as e:
            # Fallback error handling with more detailed logging
            print(f"Cohere API error in generate_text: {str(e)}")

            # Return a more informative error message
            if "404" in str(e) or "not found" in str(e).lower():
                return "Error: The Cohere API model was not found. Please check your model configuration."
            elif "401" in str(e) or "unauthorized" in str(e).lower():
                return "Error: Unauthorized access to Cohere API. Please check your API key."
            elif "429" in str(e) or "rate limit" in str(e).lower():
                return "Error: Rate limit exceeded for Cohere API. Please try again later."
            else:
                return f"Error: Could not generate response from the AI model. {str(e)}"

    def chat(self, message: str, chat_history: List[dict] = None, max_tokens: int = 500) -> str:
        """
        Conduct a chat conversation using Cohere's chat model.

        Args:
            message: The user's message
            chat_history: Previous conversation history (list of {"user": "...", "bot": "..."} dicts)
            max_tokens: Maximum number of tokens to generate

        Returns:
            Chat response from the model
        """
        if chat_history is None:
            chat_history = []

        try:
            response = self.client.chat(
                message=message,
                chat_history=chat_history,
                model=self.model,
                max_tokens=max_tokens,
                temperature=0.3,  # Low temperature for consistent, grounded responses
            )

            return response.text if response and response.text else "No response generated."
        except Exception as e:
            print(f"Cohere API error in chat: {str(e)}")

            if "401" in str(e) or "unauthorized" in str(e).lower():
                return "Error: Unauthorized access to Cohere API. Please check your API key."
            elif "429" in str(e) or "rate limit" in str(e).lower():
                return "Error: Rate limit exceeded for Cohere API. Please try again later."
            else:
                return f"Error: Could not generate response from the AI model. {str(e)}"