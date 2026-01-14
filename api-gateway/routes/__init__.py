"""
Routes package
"""
from routes.health import router as health_router
from routes.auth import router as auth_router
from routes.courses import router as courses_router
from routes.audio import router as audio_router
from routes.files import router as files_router
from routes.rag import router as rag_router

__all__ = [
    "health_router",
    "auth_router",
    "courses_router",
    "audio_router",
    "files_router",
    "rag_router"
]
