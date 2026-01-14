"""
Transcription Model - Updated for unified database
Maps to 'transcriptions' table
"""
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Float, Boolean  # ✅ Added Float and Boolean
from sqlalchemy.orm import relationship
from database.connection import Base
from datetime import datetime

class Transcription(Base):
    __tablename__ = "transcriptions"
    
    id = Column(Integer, primary_key=True, index=True)
    audio_file_id = Column(Integer, ForeignKey("files.id"), nullable=False)
    course_id = Column(Integer, ForeignKey("courses.id"), nullable=False, index=True)
    transcript_text = Column(Text, nullable=False)
    language = Column(String(10), default="ar")
    duration = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    audio_file = relationship("File", back_populates="transcription")
    course = relationship("Course")
    chunks = relationship("TranscriptionChunk", back_populates="transcription", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Transcription(id={self.id}, audio_file_id={self.audio_file_id})>"


class TranscriptionChunk(Base):
    __tablename__ = "transcription_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    transcription_id = Column(Integer, ForeignKey("transcriptions.id"), nullable=False)
    course_id = Column(Integer, ForeignKey("courses.id"), nullable=False, index=True)
    chunk_text = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    start_time = Column(Float, nullable=True)
    end_time = Column(Float, nullable=True)
    milvus_vector_id = Column(String(100), nullable=True)
    embedding_generated = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    transcription = relationship("Transcription", back_populates="chunks")
    course = relationship("Course")
    
    def __repr__(self):
        return f"<TranscriptionChunk(id={self.id}, transcription_id={self.transcription_id}, index={self.chunk_index})>"
