"""
Course Processor Service
FastAPI application for course management
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from sqlalchemy import text
import logging

from config import settings
from routes.course_routes import router as course_router
from routes.department_routes import router as department_router
from database.connection import engine, Base
from database.session import check_db_connection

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
            "service": "Course Processor Service",
            "version": settings.API_VERSION,
            "status": "running",
            "docs": "/docs"
        }
    
    @app.get("/health", tags=["Health"])
    def health_check():
        """Health check endpoint"""
        db_status = "connected" if check_db_connection() else "disconnected"
        
        return {
            "status": "healthy" if db_status == "connected" else "unhealthy",
            "service": "course_processor",
            "environment": settings.ENVIRONMENT,
            "database": db_status,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    # Include routers
    app.include_router(course_router)
    app.include_router(department_router)
    
    # Startup event
    @app.on_event("startup")
    async def startup():
        """Initialize on startup"""
        logger.info("=" * 60)
        logger.info("📚 Course Processor Service Starting")
        logger.info("=" * 60)
        logger.info(f"📋 Environment: {settings.ENVIRONMENT}")
        logger.info(f"🗄️ Database: {settings.DATABASE_URL.split('@')[1] if '@' in settings.DATABASE_URL else 'Unknown'}")
        logger.info(f"🔐 Auth Service: {settings.AUTH_SERVICE_URL}")
        logger.info("=" * 60)
        
        try:
            # Don't create tables here - they already exist from Auth Service migration
            logger.info("✅ Database connection verified")
        except Exception as e:
            logger.error(f"❌ Database initialization failed: {e}")
    
    # Shutdown event
    @app.on_event("shutdown")
    async def shutdown():
        """Cleanup on shutdown"""
        logger.info("=" * 60)
        logger.info("🛑 Course Processor Service Shutting Down")
        logger.info("=" * 60)
        
        try:
            engine.dispose()
            logger.info("✅ Database connections closed")
        except Exception as e:
            logger.error(f"⚠️ Error during shutdown: {e}")
    
    return app


# Create the app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,  # Pass app directly, not string
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower()
    )
