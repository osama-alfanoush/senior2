"""Health check endpoints"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from datetime import datetime

from config import settings
from database.session import get_db, check_db_connection, get_db_stats

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("")
async def health_check():
    """Service health check"""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "timestamp": datetime.utcnow().isoformat()
    }


@router.get("/db")
async def database_health(db: Session = Depends(get_db)):
    """Database health check"""
    try:
        # Try to execute a simple query
        db.execute("SELECT 1")
        
        # Get pool stats
        stats = get_db_stats()
        
        return {
            "status": "healthy",
            "database": "PostgreSQL",
            "connection": "active",
            "pool_stats": stats
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "database": "PostgreSQL",
            "error": str(e)
        }


@router.get("/db/stats")
async def database_statistics():
    """Get detailed database statistics"""
    try:
        is_connected = check_db_connection()
        stats = get_db_stats()
        
        return {
            "connected": is_connected,
            "pool_statistics": stats,
            "database_url": f"{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}"
        }
    except Exception as e:
        return {
            "error": str(e)
        }
