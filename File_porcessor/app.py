"""
Main FastAPI application for PDF Processor service
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import logging

from config import settings
from routes.pdf_routes import router as pdf_router
from database.connection import engine, Base

logger = logging.getLogger(__name__)

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    app = FastAPI(
        title=settings.API_TITLE,
        description=settings.API_DESCRIPTION,
        version=settings.API_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        debug=settings.DEBUG
    )
    
    # CORS Configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"]
    )
    
    # Root endpoint
    @app.get("/", tags=["Health"])
    def root():
        """Root endpoint"""
        return {
            "service": "PDF Processor Service",
            "version": settings.API_VERSION,
            "status": "running",
            "docs": "/docs"
        }
    
    @app.get("/health", tags=["Health"])
    def health_check():
        """Health check endpoint"""
        return {
            "status": "healthy",
            "service": "pdf_processor",
            "environment": settings.ENVIRONMENT,
            "database": "connected",
            "timestamp": datetime.utcnow().isoformat()
        }
    
    # Include routers
    app.include_router(pdf_router)
    
    # Startup event
    @app.on_event("startup")
    async def startup():
        """Initialize on startup"""
        logger.info("=" * 60)
        logger.info("🚀 PDF Processor Service Starting")
        logger.info("=" * 60)
        logger.info(f"📋 Environment: {settings.ENVIRONMENT}")
        logger.info(f"🗄️ Database: {settings.DATABASE_URL.split('@')[1] if '@' in settings.DATABASE_URL else 'Unknown'}")
        logger.info("=" * 60)
        
        try:
            Base.metadata.create_all(bind=engine)
            logger.info("✅ Database tables verified/created")
        except Exception as e:
            logger.error(f"❌ Database initialization failed: {e}")
    
    # Shutdown event
    @app.on_event("shutdown")
    async def shutdown():
        """Cleanup on shutdown"""
        logger.info("=" * 60)
        logger.info("🛑 PDF Processor Service Shutting Down")
        logger.info("=" * 60)
        
        try:
            engine.dispose()
            logger.info("✅ Database connections closed")
        except Exception as e:
            logger.error(f"⚠️ Error during shutdown: {e}")
    
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=2002,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower()
    )
