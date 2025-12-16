"""Rate limiting middleware for API endpoints."""

import time
from collections import defaultdict, deque
from fastapi import Request, HTTPException
from config import settings


class RateLimiter:
    """Simple rate limiter to prevent API abuse."""

    def __init__(self, requests: int = 100, window: int = 3600):  # 100 requests per hour
        """
        Initialize the rate limiter.

        Args:
            requests: Number of requests allowed per window
            window: Time window in seconds
        """
        self.requests = requests
        self.window = window
        self.requests_log = defaultdict(deque)

    def is_allowed(self, identifier: str) -> bool:
        """
        Check if a request from the given identifier is allowed.

        Args:
            identifier: Unique identifier for the requester (e.g., IP address)

        Returns:
            True if request is allowed, False otherwise
        """
        now = time.time()
        requests = self.requests_log[identifier]

        # Remove requests that are outside the current window
        while requests and now - requests[0] > self.window:
            requests.popleft()

        # Check if the number of requests is within the limit
        if len(requests) >= self.requests:
            return False

        # Add the current request
        requests.append(now)
        return True


# Global rate limiter instance
rate_limiter = RateLimiter(requests=50, window=3600)  # 50 requests per hour per IP


def check_rate_limit(request: Request) -> bool:
    """
    Check if the request is within the rate limit.

    Args:
        request: The incoming request

    Returns:
        True if within rate limit, raises HTTPException otherwise
    """
    # Get client IP address
    client_ip = request.client.host if request.client else "unknown"

    # Check rate limit
    if not rate_limiter.is_allowed(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later."
        )

    return True