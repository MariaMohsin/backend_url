"""Tool definitions for agent function calling."""

import json


def create_retrieval_tool_definition() -> dict:
    """Define the retrieval tool for the RAG agent."""
    return {
        "type": "function",
        "function": {
            "name": "retrieve_from_book",
            "description": "Search the book's knowledge base for relevant content using semantic similarity. Use this to answer questions that require specific information from the book.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant book sections",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top results to retrieve (default: 5)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    }


def create_selection_tool_definition() -> dict:
    """Define the selection-only tool for when user provides specific text."""
    return {
        "type": "function",
        "function": {
            "name": "process_selected_text",
            "description": "Process user-selected text without performing semantic search. Only use this when the user has provided specific text they want analyzed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selected_text": {
                        "type": "string",
                        "description": "The user-selected text to process",
                    },
                    "question": {
                        "type": "string",
                        "description": "The user's question about the selected text",
                    },
                },
                "required": ["selected_text", "question"],
            },
        },
    }


def create_routing_tool_definition() -> dict:
    """Define the routing tool for the orchestrator to choose agent."""
    return {
        "type": "function",
        "function": {
            "name": "route_query",
            "description": "Route the user query to either the retrieval agent or selection-only agent based on query type.",
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_type": {
                        "type": "string",
                        "enum": ["retrieval", "selection"],
                        "description": "Choose which agent to use",
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "Brief explanation for routing decision",
                    },
                },
                "required": ["agent_type"],
            },
        },
    }
