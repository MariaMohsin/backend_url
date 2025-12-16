"""Middleware for logging requests and responses for audit purposes."""

import time
import json
from typing import Callable
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from utils.logging import log_api_request, log_chat_interaction


class AuditMiddleware:
    """Middleware to log API requests and responses for audit purposes."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        request = Request(scope, receive)

        # Capture request information
        start_time = time.time()
        request_body = b""

        # Receive the request body
        async def receive_wrapper():
            nonlocal request_body
            message = await receive()
            if message["type"] == "http.request":
                request_body += message.get("body", b"")
            return message

        # Custom send function to capture response
        response_body = b""
        original_send = send

        async def send_wrapper(message):
            nonlocal response_body
            if message["type"] == "http.response.body":
                response_body += message.get("body", b"")
            await original_send(message)

        # Process the request
        await self.app(scope, receive_wrapper, send_wrapper)

        # Calculate processing time
        process_time = time.time() - start_time

        # Get client IP
        client_ip = request.client.host if request.client else "unknown"

        # Log the API request
        log_api_request(
            endpoint=request.url.path,
            method=request.method,
            user_agent=request.headers.get("user-agent", "unknown"),
            ip_address=client_ip
        )

        # For chat endpoints, log the interaction
        if request.url.path.endswith("/api/chat"):
            try:
                # Parse the request body to get question and selected text
                request_json = json.loads(request_body.decode("utf-8"))
                question = request_json.get("question", "")
                selected_text = request_json.get("selected_text", "")

                # Parse the response to get answer and mode
                response_json = json.loads(response_body.decode("utf-8"))
                answer = response_json.get("answer", "")
                mode = response_json.get("mode", "unknown")
                citations = response_json.get("citations", [])

                # Log the chat interaction
                log_chat_interaction(
                    session_id=response_json.get("session_id", "unknown"),
                    question=question,
                    answer=answer,
                    mode=mode,
                    citations=citations,
                    metadata={"process_time": process_time}
                )
            except Exception:
                # If parsing fails, log what we can
                log_chat_interaction(
                    session_id="unknown",
                    question="Could not parse",
                    answer="Could not parse",
                    mode="unknown",
                    metadata={"process_time": process_time, "error": "Could not parse request/response"}
                )