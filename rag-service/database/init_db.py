"""
Database initialization script for RAG service with chat history.

Run this script to create all necessary tables:
    python -m database.init_db

Or it will be auto-run when the service starts.
"""

import logging
from .session import engine, Base
from .models import Conversation, ChatMessage, UserFeedback, PDFChunk, PDFImage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def init_database():
    """Create all database tables"""
    try:
        logger.info("🔧 Creating database tables...")
        
        # Import all models to register them with Base
        # This ensures SQLAlchemy knows about all tables
        from . import models  # noqa
        from . import quiz_models  # noqa  # Import quiz models
        
        # Create all tables
        Base.metadata.create_all(bind=engine)
        
        logger.info("✅ Database tables created successfully!")
        logger.info("📋 Tables: rag_conversations, rag_chat_messages, rag_user_feedback, pdf_chunks, pdf_images")
        logger.info("📋 Quiz Tables: quizzes, quiz_questions, quiz_attempts, question_responses")
        
        return True
    
    except Exception as e:
        logger.error(f"❌ Failed to create database tables: {e}")
        raise


def drop_tables():
    """Drop all tables (use with caution!)"""
    try:
        logger.warning("⚠️ Dropping all database tables...")
        Base.metadata.drop_all(bind=engine)
        logger.info("✅ Tables dropped successfully")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to drop tables: {e}")
        raise


if __name__ == "__main__":
    init_database()

