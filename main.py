"""Main FastAPI application for the RAG chatbot."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict

from config import settings
from db.models import Base
from db.session import engine
from schemas.chat_schemas import HealthResponse
from api.chat_endpoints import router as chat_router
from api.index_endpoints import router as index_router
from middleware.audit_middleware import AuditMiddleware

# Create DB tables
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description="RAG-powered chatbot for technical books"
)

# Middleware
app.add_middleware(AuditMiddleware)

# CORS Configuration
if settings.environment == "production":
    # Production CORS settings
    allowed_origins = [
        "https://hackathon-book-topaz.vercel.app",  # Your frontend domain
        # Add other allowed production origins as needed
    ]
else:
    # Development CORS settings
    allowed_origins = [
        "https://hackathon-book-topaz.vercel.app",
        "http://localhost:3000",
        "http://localhost:3001",
        "http://localhost:8000",
        "*",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(chat_router)
app.include_router(index_router)

@app.get("/", response_model=Dict[str, str])
async def root():
    return {
        "app": settings.app_title,
        "version": settings.app_version,
        "environment": settings.environment,
        "status": "running",
    }

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        version=settings.app_version
    )
