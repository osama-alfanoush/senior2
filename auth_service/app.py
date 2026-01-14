"""
Auth Service Application
FastAPI application for authentication and authorization
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from sqlalchemy import text
import logging

from config import settings
from routes.auth_routes import router as auth_router
from database.connection import init_db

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
        allow_origins=["*"],  # Change for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"]
    )
    
    # Root endpoint
    @app.get("/", tags=["Health"])
    def root():
        """Root endpoint"""
        return {
            "service": "Auth Service",
            "version": settings.API_VERSION,
            "status": "running",
            "docs": "/docs"
        }
    
    @app.get("/health", tags=["Health"])
    def health_check():
        """Health check endpoint"""
        try:
            # Try to connect to database
            from database.session import get_db
            db = next(get_db())
            db.execute(text("SELECT 1"))
            db.close()
            db_status = "connected"
        except:
            db_status = "disconnected"
        
        return {
            "status": "healthy" if db_status == "connected" else "unhealthy",
            "service": "auth_service",
            "environment": settings.ENVIRONMENT,
            "database": db_status,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    # Include routers
    app.include_router(auth_router, prefix="/auth", tags=["Authentication"])
    
    # Startup event
    @app.on_event("startup")
    async def startup():
        """Initialize on startup"""
        logger.info("=" * 60)
        logger.info("🔐 Auth Service Starting")
        logger.info("=" * 60)
        logger.info(f"📋 Environment: {settings.ENVIRONMENT}")
        logger.info(f"🗄️ Database: {settings.DATABASE_URL.split('@')[1] if '@' in settings.DATABASE_URL else 'Unknown'}")
        logger.info(f"🔑 JWT Algorithm: {settings.ALGORITHM}")
        logger.info(f"⏱️ Token Expiry: {settings.ACCESS_TOKEN_EXPIRE_MINUTES} minutes")
        logger.info("=" * 60)
        
        try:
            init_db()  # Just verify connection, don't create tables
            logger.info("✅ Database connection verified")
        except Exception as e:
            logger.error(f"❌ Database connection failed: {e}")
    
    # Shutdown event
    @app.on_event("shutdown")
    async def shutdown():
        """Cleanup on shutdown"""
        logger.info("=" * 60)
        logger.info("🛑 Auth Service Shutting Down")
        logger.info("=" * 60)
        
        try:
            from database.connection import close_db
            close_db()
            logger.info("✅ Database connections closed")
        except Exception as e:
            logger.error(f"⚠️ Error during shutdown: {e}")
    
    return app


# Create the app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,  # Pass the app directly, not the string
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower()
    )
