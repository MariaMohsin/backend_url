"""Configuration and environment settings for the RAG chatbot."""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Cohere API Configuration
    cohere_api_key: str
    cohere_embed_model: str = "embed-multilingual-v2.0"  # Updated to match the size expected by QdrantClient
    cohere_model: str = "command-r-plus"

    # Database
    neon_database_url: str

    # Qdrant Configuration
    qdrant_url: str
    qdrant_api_key: str

    # Application Settings
    debug: bool = False
    log_level: str = "INFO"
    environment: str = "development"

    # FastAPI Settings
    app_title: str = "AI-Native Book RAG"
    app_version: str = "0.1.0"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Export settings for easy import
settings = get_settings()