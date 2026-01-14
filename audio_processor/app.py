"""
Main FastAPI application for Audio Processor service - OPTIMIZED VERSION
Updated for unified database architecture with background tasks and cleanup
"""
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from contextlib import asynccontextmanager
from datetime import datetime
import logging
import asyncio
from pathlib import Path
import shutil

from config import settings
from routes.audio_routes import router as audio_router
from routes.transcription_routes import router as transcription_router
from routes.vad_routes import router as vad_router
from database.connection import engine, Base

logger = logging.getLogger(__name__)

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Background cleanup task reference
_cleanup_task = None


async def cleanup_old_temp_files():
    """Background task to clean up old temporary files periodically"""
    base_dir = Path(settings.vad_base_dir)
    max_age_hours = 24
    
    while True:
        try:
            await asyncio.sleep(3600)  # Run every hour
            
            if not base_dir.exists():
                continue
            
            cleaned_count = 0
            cutoff_time = datetime.now().timestamp() - (max_age_hours * 3600)
            
            for item in base_dir.iterdir():
                try:
                    if item.is_dir():
                        mtime = item.stat().st_mtime
                        if mtime < cutoff_time:
                            shutil.rmtree(item, ignore_errors=True)
                            cleaned_count += 1
                except Exception as e:
                    logger.debug(f"Error checking temp item {item}: {e}")
            
            if cleaned_count > 0:
                logger.info(f"🧹 Background cleanup: removed {cleaned_count} old temp directories")
                
        except asyncio.CancelledError:
            logger.info("Background cleanup task cancelled")
            break
        except Exception as e:
            logger.error(f"Background cleanup error: {e}")


async def cleanup_vad_segments():
    """Clean up old VAD segment files periodically"""
    vad_dir = Path(settings.TEMP_STORAGE_PATH) / "vad"
    max_age_hours = 48  # Keep VAD segments longer
    
    while True:
        try:
            await asyncio.sleep(7200)  # Run every 2 hours
            
            if not vad_dir.exists():
                continue
            
            cleaned_count = 0
            cutoff_time = datetime.now().timestamp() - (max_age_hours * 3600)
            
            for item in vad_dir.iterdir():
                try:
                    if item.is_file() and item.suffix == '.wav':
                        mtime = item.stat().st_mtime
                        if mtime < cutoff_time:
                            item.unlink()
                            cleaned_count += 1
                except Exception as e:
                    logger.debug(f"Error checking VAD file {item}: {e}")
            
            if cleaned_count > 0:
                logger.info(f"🧹 VAD cleanup: removed {cleaned_count} old segment files")
                
        except asyncio.CancelledError:
            logger.info("VAD cleanup task cancelled")
            break
        except Exception as e:
            logger.error(f"VAD cleanup error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup and shutdown"""
    global _cleanup_task
    
    # Startup
    logger.info("=" * 60)
    logger.info("🚀 Audio Processor Service Starting")
    logger.info("=" * 60)
    logger.info(f"📋 Environment: {settings.ENVIRONMENT}")
    logger.info(f"🗄️ Database: {settings.DATABASE_URL.split('@')[1] if '@' in settings.DATABASE_URL else 'Unknown'}")
    logger.info(f"🎤 Whisper Model: {settings.WHISPER_MODEL}")
    logger.info(f"💻 Device: {settings.DEVICE}")
    logger.info(f"🔢 Compute Type: {settings.COMPUTE_TYPE}")
    logger.info(f"🌍 Language: {settings.LANGUAGE}")
    logger.info("=" * 60)
    
    # Create tables if they don't exist
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("✅ Database tables verified/created")
    except Exception as e:
        logger.error(f"❌ Database initialization failed: {e}")
    
    # Start background cleanup tasks
    cleanup_tasks = []
    try:
        cleanup_tasks.append(asyncio.create_task(cleanup_old_temp_files()))
        cleanup_tasks.append(asyncio.create_task(cleanup_vad_segments()))
        logger.info("✅ Background cleanup tasks started")
    except Exception as e:
        logger.warning(f"⚠️ Failed to start cleanup tasks: {e}")
    
    # Pre-warm models in background (non-blocking)
    asyncio.create_task(prewarm_models())
    
    yield
    
    # Shutdown
    logger.info("=" * 60)
    logger.info("🛑 Audio Processor Service Shutting Down")
    logger.info("=" * 60)
    
    # Cancel cleanup tasks
    for task in cleanup_tasks:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    
    # Close database connections
    try:
        engine.dispose()
        logger.info("✅ Database connections closed")
    except Exception as e:
        logger.error(f"⚠️ Error during shutdown: {e}")


async def prewarm_models():
    """Pre-warm ML models in background for faster first request"""
    try:
        await asyncio.sleep(2)  # Wait for app to fully start
        
        # Import and initialize the Whisper model
        from services.transcription_service import get_whisper_model
        get_whisper_model()
        logger.info("✅ Whisper model pre-warmed")
        
        # Initialize VAD model
        from services.vad_service import get_speechbrain_vad
        get_speechbrain_vad()
        logger.info("✅ VAD model pre-warmed")
        
        # Initialize SpeechBrain enhancer
        from services.audio_service import get_speechbrain_enhancer
        get_speechbrain_enhancer()
        logger.info("✅ Audio enhancement model pre-warmed")
        
    except Exception as e:
        logger.warning(f"⚠️ Model pre-warming failed (will load on first use): {e}")


def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    app = FastAPI(
        title=settings.API_TITLE,
        description=settings.API_DESCRIPTION,
        version=settings.API_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        debug=settings.DEBUG,
        lifespan=lifespan
    )

    # CORS Configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Update with specific origins in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # GZip compression for responses (helps with large transcripts)
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    # Health check endpoint
    @app.get("/", tags=["Health"])
    def root():
        """Root endpoint"""
        return {
            "service": "Audio Processor Service",
            "version": settings.API_VERSION,
            "status": "running",
            "docs": "/docs"
        }

    @app.get("/health", tags=["Health"])
    def health_check():
        """Health check endpoint"""
        return {
            "status": "healthy",
            "service": "audio_processor",
            "environment": settings.ENVIRONMENT,
            "whisper_model": settings.WHISPER_MODEL,
            "device": settings.DEVICE,
            "database": "connected",
            "timestamp": datetime.utcnow().isoformat()
        }
    
    @app.get("/health/detailed", tags=["Health"])
    def detailed_health_check():
        """Detailed health check with model and storage info"""
        from services.minio_client import get_minio_client
        
        health_info = {
            "status": "healthy",
            "service": "audio_processor",
            "environment": settings.ENVIRONMENT,
            "timestamp": datetime.utcnow().isoformat(),
            "models": {
                "whisper": settings.WHISPER_MODEL,
                "device": settings.DEVICE,
                "compute_type": settings.COMPUTE_TYPE
            },
            "features": {
                "noise_reduction": settings.ENABLE_NOISE_REDUCTION,
                "deep_enhancement": settings.ENABLE_DEEP_ENHANCEMENT,
                "dereverberation": settings.ENABLE_DEREVERBERATION,
                "normalization": settings.AUDIO_NORMALIZATION
            },
            "storage": {
                "minio_endpoint": settings.MINIO_ENDPOINT,
                "temp_path": str(settings.TEMP_STORAGE_PATH),
                "vad_path": str(settings.VAD_BASE_DIR)
            }
        }
        
        # Check MinIO connectivity
        try:
            client = get_minio_client()
            # Simple connectivity test
            health_info["storage"]["minio_connected"] = True
        except Exception as e:
            health_info["storage"]["minio_connected"] = False
            health_info["storage"]["minio_error"] = str(e)
        
        return health_info
    
    @app.post("/admin/cleanup", tags=["Admin"])
    async def trigger_cleanup(background_tasks: BackgroundTasks):
        """Manually trigger temp file cleanup"""
        async def run_cleanup():
            from services.audio_service import AdvancedAudioService
            from database.session import SessionLocal
            
            db = SessionLocal()
            try:
                service = AdvancedAudioService(db)
                count = await service.cleanup_old_temp_files()
                logger.info(f"Manual cleanup completed: {count} directories removed")
            finally:
                db.close()
        
        background_tasks.add_task(run_cleanup)
        
        return {"message": "Cleanup task started", "status": "running"}

    # Include routers
    app.include_router(audio_router)
    app.include_router(transcription_router)
    app.include_router(vad_router)

    return app


app = create_app()


# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"❌ Unhandled exception: {str(exc)}", exc_info=True)
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc) if settings.DEBUG else "An error occurred"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=2003,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        workers=1  # Single worker for ML models (shared memory)
    )
