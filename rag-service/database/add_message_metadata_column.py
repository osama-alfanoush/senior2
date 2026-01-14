"""
Migration script to add message_metadata column to rag_chat_messages table.

Run this script to add the column:
    python -m database.add_message_metadata_column
"""
import logging
from sqlalchemy import text
from .session import engine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def add_message_metadata_column():
    """Add message_metadata column to rag_chat_messages table"""
    try:
        logger.info("🔧 Adding message_metadata column to rag_chat_messages table...")
        
        with engine.connect() as conn:
            # Check if column already exists
            check_query = text("""
                SELECT column_name 
                FROM information_schema.columns 
                WHERE table_name = 'rag_chat_messages' 
                AND column_name = 'message_metadata';
            """)
            result = conn.execute(check_query)
            exists = result.fetchone() is not None
            
            if exists:
                logger.info("✅ Column message_metadata already exists, skipping migration")
                return
            
            # Add the column
            alter_query = text("""
                ALTER TABLE rag_chat_messages 
                ADD COLUMN message_metadata JSON;
            """)
            conn.execute(alter_query)
            conn.commit()
            
            logger.info("✅ Column message_metadata added successfully!")
            
    except Exception as e:
        logger.error(f"❌ Failed to add column: {e}")
        raise


if __name__ == "__main__":
    add_message_metadata_column()

