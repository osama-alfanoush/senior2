"""
Database session dependency for FastAPI
Provides database session for request handling
"""
from typing import Generator
from sqlalchemy.orm import Session
from database.connection import SessionLocal
import logging

logger = logging.getLogger(__name__)


def get_db() -> Generator[Session, None, None]:
    """
    Dependency that provides database session for FastAPI routes
    Automatically handles session lifecycle and cleanup
    """
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        logger.error(f"❌ Database session error: {e}")
        db.rollback()
        raise
    finally:
        db.close()
