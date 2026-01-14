"""
Database connection configuration
"""
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool  # ✅ CORRECT: QueuePool (not QueuedConnectionPool)
import logging

from config import settings

logger = logging.getLogger(__name__)

# Create SQLAlchemy engine with proper pooling
engine = create_engine(
    settings.DATABASE_URL,
    poolclass=QueuePool,  # ✅ CORRECT class name
    pool_size=settings.DB_POOL_SIZE,
    max_overflow=settings.DB_MAX_OVERFLOW,
    pool_timeout=settings.DB_POOL_TIMEOUT,
    pool_recycle=settings.DB_POOL_RECYCLE,
    pool_pre_ping=True,
    echo=settings.DEBUG,
    future=True
)

# Create session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Create base class for models
Base = declarative_base()


def get_engine():
    """Get database engine"""
    return engine


def get_session():
    """Get database session (use as context manager)"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Test connection on import
try:
    with engine.connect() as connection:
        logger.info("✅ Database connection established")
except Exception as e:
    logger.error(f"❌ Database connection failed: {e}")
    logger.warning("⚠️ Service will start but database operations will fail")
