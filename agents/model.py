"""Gemini model wrapper using OpenAI Agents SDK."""

from openai import OpenAI
from backend.config import settings


class GeminiModel:
    """Wrapper around Gemini using OpenAI-compatible interface."""
    
    def __init__(self):
        """Initialize Gemini client using OpenAI SDK."""
        self.client = OpenAI(
            api_key=settings.gemini_api_key,
            base_url=settings.gemini_base_url,
        )
        self.model_name = "gemini-2.0-flash"
    
    def create_message(
        self,
        messages: list,
        tools: list = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ):
        """
        Create a message completion.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            tools: List of tool definitions for function calling
            temperature: Temperature for generation (lower = more deterministic)
            max_tokens: Maximum tokens in response
        
        Returns:
            Response message object
        """
        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        if tools:
            kwargs["tools"] = tools
        
        return self.client.chat.completions.create(**kwargs)
    
    def parse_tool_call(self, response) -> dict:
        """
        Extract tool call from response.
        
        Args:
            response: Response from create_message
        
        Returns:
            Dict with tool_name, tool_input, or None if no tool call
        """
        if response.choices[0].message.tool_calls:
            tool_call = response.choices[0].message.tool_calls[0]
            return {
                "tool_name": tool_call.function.name,
                "tool_input": tool_call.function.arguments,
            }
        return None
    
    def get_text_response(self, response) -> str:
        """Extract text response from message."""
        return response.choices[0].message.content
