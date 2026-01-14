"""
API Gateway Main Application
Pure routing - NO authentication logic, NO database
"""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import logging
import time
import uuid
from datetime import datetime

from config import settings
from middleware.error_handler import setup_error_handlers
from middleware.logger import RequestLoggingMiddleware

# Import routers
from routes.health import router as health_router
from routes.auth import router as auth_router
from routes.courses import router as courses_router
from routes.departments import router as departments_router
from routes.audio import router as audio_router
from routes.files import router as files_router
from routes.rag import router as rag_router
from routes.quiz import router as quiz_router

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    
    app = FastAPI(
        title=settings.APP_NAME,
        description=settings.APP_DESCRIPTION,
        version=settings.APP_VERSION,
        docs_url="/docs" if settings.DEBUG else None,
        redoc_url="/redoc" if settings.DEBUG else None,
        openapi_url="/openapi.json" if settings.DEBUG else None,
    )
    
    # ============= MIDDLEWARE (ORDER MATTERS!) =============
    
    # 1. CORS Middleware - MUST BE FIRST!
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
        allow_methods=settings.CORS_ALLOW_METHODS,
        allow_headers=settings.CORS_ALLOW_HEADERS,
    )
    
    # 2. Request timing and tracking middleware
    @app.middleware("http")
    async def add_request_metadata(request: Request, call_next):
        """Add request ID and timing metadata"""
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id
        
        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time
        
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{process_time:.3f}"
        response.headers["X-Gateway-Version"] = settings.APP_VERSION
        
        return response
    
    # 3. Request logging middleware
    app.add_middleware(RequestLoggingMiddleware)
    
    # 4. Error handlers
    setup_error_handlers(app)
    
    # ============= ROOT ROUTE =============
    
    @app.get("/", tags=["Root"])
    async def root():
        """Root endpoint - Gateway status"""
        return {
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "status": "online",
            "environment": settings.ENVIRONMENT,
            "timestamp": datetime.utcnow().isoformat(),
            "docs": "/docs" if settings.DEBUG else "disabled in production",
            "services": {
                "auth": settings.AUTH_SERVICE_URL,
                "pdf": settings.PDF_PROCESSOR_URL,
                "audio": settings.AUDIO_PROCESSOR_URL,
                "courses": settings.COURSE_PROCESSOR_URL,
                "rag_ingest": settings.RAG_INGEST_URL,
                "rag_query": settings.RAG_QUERY_URL
            }
        }
    
    # ============= INCLUDE ROUTERS =============
    
    # Health check router (no prefix)
    app.include_router(health_router, tags=["Health"])
    
    # Auth Service router
    app.include_router(auth_router, prefix="/auth", tags=["Authentication"])
    
    # Courses router
    app.include_router(courses_router, prefix="/courses", tags=["Courses"])
    
    # Departments router
    app.include_router(departments_router, prefix="/departments", tags=["Departments"])
    
    # Audio processing router
    app.include_router(audio_router, prefix="/audio", tags=["Audio"])
    
    # Files (PDF) processing router  
    app.include_router(files_router, prefix="/files", tags=["Files & PDFs"])
    
    # RAG service router
    app.include_router(rag_router, prefix="/rag", tags=["RAG"])
    
    # Quiz router
    app.include_router(quiz_router, prefix="/quiz", tags=["Quiz"])
    
    # ============= STARTUP & SHUTDOWN =============
    
    @app.on_event("startup")
    async def startup_event():
        """Run on application startup"""
        settings.log_configuration()
        
        logger.info("")
        logger.info("📖 API Documentation:")
        if settings.DEBUG:
            logger.info(f"   • Swagger UI: http://{settings.HOST}:{settings.PORT}/docs")
            logger.info(f"   • ReDoc: http://{settings.HOST}:{settings.PORT}/redoc")
        else:
            logger.info("   • Documentation disabled in production")
        logger.info("")
        
        logger.info("✅ API GATEWAY IS READY!")
        logger.info(f"🎧 Listening on http://{settings.HOST}:{settings.PORT}")
        logger.info("=" * 70)
        logger.info("")
    
    @app.on_event("shutdown")
    async def shutdown_event():
        """Run on application shutdown"""
        logger.info("")
        logger.info("=" * 70)
        logger.info("🛑 API GATEWAY - SHUTTING DOWN")
        logger.info("👋 Goodbye!")
        logger.info("=" * 70)
    
    return app


# Create app instance
app = create_app()


# Main entry point
if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app:app",
        host=settings.HOST,
        port=settings.PORT,
        workers=1 if settings.DEBUG else settings.WORKERS,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True,
    )
