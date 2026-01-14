"""
Database Session Management
Provides session utilities and dependency injection for FastAPI
"""
from typing import Generator
from contextlib import contextmanager
from sqlalchemy.orm import Session
from sqlalchemy import text
import logging

from database.connection import SessionLocal, engine

logger = logging.getLogger(__name__)


def get_db() -> Generator[Session, None, None]:
    """
    Database session dependency for FastAPI
    
    Usage in routes:
        @app.get("/items")
        async def get_items(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        logger.error(f"Database session error: {e}")
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def get_db_context():
    """
    Database session context manager
    
    Usage:
        with get_db_context() as db:
            # Use db session
            db.query(Course).all()
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception as e:
        logger.error(f"Database transaction error: {e}")
        db.rollback()
        raise
    finally:
        db.close()


def check_db_connection() -> bool:
    """
    Check if database connection is working
    
    Returns:
        True if connection is successful, False otherwise
    """
    try:
        db = SessionLocal()
        db.execute(text("SELECT 1"))
        db.close()
        logger.info("✅ Database connection check passed")
        return True
    except Exception as e:
        logger.error(f"❌ Database connection check failed: {e}")
        return False


def get_db_stats() -> dict:
    """
    Get database connection pool statistics
    
    Returns:
        Dictionary with pool statistics
    """
    try:
        pool = engine.pool
        return {
            "pool_size": pool.size(),
            "checked_in": pool.checkedin(),
            "checked_out": pool.checkedout(),
            "overflow": pool.overflow(),
            "total_connections": pool.size() + pool.overflow()
        }
    except Exception as e:
        logger.error(f"Failed to get pool stats: {e}")
        return {}


class DatabaseSession:
    """
    Database session class for manual session management
    Can be used outside of FastAPI dependency injection
    """
    
    def __init__(self):
        self.db: Session = SessionLocal()
    
    def __enter__(self):
        return self.db
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            logger.error(f"Session error: {exc_val}")
            self.db.rollback()
        else:
            self.db.commit()
        self.db.close()
    
    def close(self):
        """Manually close session"""
        self.db.close()


# Export commonly used functions
__all__ = [
    "get_db",
    "get_db_context",
    "check_db_connection",
    "get_db_stats",
    "DatabaseSession"
]
