from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Float, Boolean, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from sqlalchemy.dialects.postgresql import ARRAY
from .session import Base


class Conversation(Base):
    """Stores conversation sessions for each user"""
    __tablename__ = "rag_conversations"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    course_id = Column(Integer, nullable=False, index=True)
    title = Column(String(255), nullable=True)  # Auto-generated from first message
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    is_active = Column(Boolean, default=True)
    
    # Relationship to messages
    messages = relationship("ChatMessage", back_populates="conversation", order_by="ChatMessage.created_at")


class ChatMessage(Base):
    """Stores individual chat messages with full metadata"""
    __tablename__ = "rag_chat_messages"
    
    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("rag_conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    
    # Message content
    role = Column(String(20), nullable=False)  # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    
    # Metadata for user messages
    question = Column(Text, nullable=True)  # Original question (for user messages)
    
    # Metadata for assistant messages
    sources = Column(JSON, nullable=True)  # Retrieved sources/chunks
    model = Column(String(100), nullable=True)  # LLM model used
    response_time_ms = Column(Float, nullable=True)
    total_tokens = Column(Integer, nullable=True)
    
    # RAG optimization info
    optimization_info = Column(JSON, nullable=True)  # Store query rewriting strategy, etc.
    
    # Additional metadata (YouTube videos, quiz info, etc.)
    message_metadata = Column(JSON, nullable=True)  # Store YouTube videos, quiz data, etc.
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationship
    conversation = relationship("Conversation", back_populates="messages")


class UserFeedback(Base):
    """Store user feedback on responses for continuous improvement"""
    __tablename__ = "rag_user_feedback"
    
    id = Column(Integer, primary_key=True, index=True)
    message_id = Column(Integer, ForeignKey("rag_chat_messages.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(Integer, nullable=False)
    
    rating = Column(Integer, nullable=True)  # 1-5 stars
    is_helpful = Column(Boolean, nullable=True)  # Thumbs up/down
    feedback_text = Column(Text, nullable=True)  # Optional text feedback
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class PDFChunk(Base):
    """Stores text chunks extracted from PDF documents"""
    __tablename__ = "pdf_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    file_id = Column(Integer, nullable=False, index=True)
    course_id = Column(Integer, nullable=False, index=True)
    page_number = Column(Integer, nullable=True, index=True)
    
    # Text content (may be stored in Milvus, but we keep reference here)
    chunk_text = Column(Text, nullable=True)
    
    # Image associations
    associated_image_ids = Column(ARRAY(Integer), nullable=True)  # Array of pdf_images.id
    has_nearby_images = Column(Boolean, nullable=True, default=False)
    
    # Relationships
    # Images that have this chunk as their primary chunk
    primary_images = relationship(
        "PDFImage",
        foreign_keys="PDFImage.primary_chunk_id",
        back_populates="primary_chunk"
    )


class PDFImage(Base):
    """Stores images extracted from PDF documents (full pages and figures)"""
    __tablename__ = "pdf_images"
    
    id = Column(Integer, primary_key=True, index=True)
    file_id = Column(Integer, nullable=False, index=True)
    course_id = Column(Integer, nullable=False, index=True)
    page_number = Column(Integer, nullable=False, index=True)
    
    # Image metadata
    image_type = Column(String(50), nullable=False)  # 'full_page' or 'extracted'
    minio_path = Column(String(500), nullable=False)  # Path in MinIO storage
    figure_label = Column(String(255), nullable=True)  # e.g., "Figure 1", "Table 2"
    caption = Column(Text, nullable=True)  # Image caption/description
    image_index = Column(Integer, nullable=True)  # Index of image on the page
    
    # Relationship to primary chunk (the chunk this image is primarily associated with)
    primary_chunk_id = Column(Integer, ForeignKey("pdf_chunks.id", ondelete="SET NULL"), nullable=True, index=True)
    
    # Relationships
    primary_chunk = relationship(
        "PDFChunk",
        foreign_keys=[primary_chunk_id],
        back_populates="primary_images"
    )

