"""
Database connection management - OPTIMIZED VERSION
Handles SQLAlchemy engine and session creation with connection pooling
"""
from sqlalchemy import create_engine, event
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from config import settings
import logging

logger = logging.getLogger(__name__)

# Create SQLAlchemy engine with optimized settings
engine = create_engine(
    settings.DATABASE_URL,
    pool_size=settings.DB_POOL_SIZE,
    max_overflow=settings.DB_MAX_OVERFLOW,
    pool_timeout=settings.DB_POOL_TIMEOUT,
    pool_recycle=settings.DB_POOL_RECYCLE,
    pool_pre_ping=settings.DB_POOL_PRE_PING,  # Check connection health before use
    echo=settings.DEBUG and settings.ENVIRONMENT == "development",  # Only echo in dev
    future=True
)

# Create session factory with optimized settings
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False  # Don't expire objects after commit for better performance
)

# Create declarative base
Base = declarative_base()


# Connection event handlers for monitoring
@event.listens_for(engine, "checkout")
def on_checkout(dbapi_connection, connection_record, connection_proxy):
    """Track connection checkouts for monitoring"""
    logger.debug("Database connection checked out from pool")


@event.listens_for(engine, "checkin")
def on_checkin(dbapi_connection, connection_record):
    """Track connection checkins for monitoring"""
    logger.debug("Database connection returned to pool")


@event.listens_for(engine, "connect")
def on_connect(dbapi_connection, connection_record):
    """Configure connection settings on new connections"""
    logger.debug("New database connection established")
    # Optionally set connection-level settings
    # cursor = dbapi_connection.cursor()
    # cursor.execute("SET timezone='UTC'")
    # cursor.close()


def init_db():
    """Initialize database - create all tables"""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("✅ Database initialized successfully")
    except Exception as e:
        logger.error(f"❌ Database initialization failed: {e}")
        raise


def close_db():
    """Close database connections"""
    try:
        engine.dispose()
        logger.info("✅ Database connections closed")
    except Exception as e:
        logger.error(f"⚠️ Error closing database: {e}")


def get_pool_status() -> dict:
    """Get current connection pool status"""
    pool = engine.pool
    return {
        "pool_size": pool.size(),
        "checked_out": pool.checkedout(),
        "checked_in": pool.checkedin(),
        "overflow": pool.overflow(),
        "invalidated": pool.invalidated(),
    }
