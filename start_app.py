"""Script to start the RAG chatbot application."""

import uvicorn
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

if __name__ == "__main__":
    # Run the FastAPI application with uvicorn
    port = int(os.getenv("PORT", 10000))  # Use PORT from environment or default to 10000 for Render compatibility
    uvicorn.run(
        "main:app",
        host="0.0.0.0",  # Listen on all available interfaces
        port=port,
        reload=os.getenv("ENVIRONMENT") == "development",  # Only enable auto-reload for development
        log_level="info"
    )