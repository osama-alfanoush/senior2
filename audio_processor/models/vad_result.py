"""
VAD Result Model - Voice Activity Detection results
Maps to existing vad_results table (kept for backward compatibility)
"""
from sqlalchemy import Column, Integer, DateTime, JSON, ForeignKey
from sqlalchemy.orm import relationship
from database.connection import Base
from datetime import datetime


class VadResult(Base):
    __tablename__ = "vad_results"
    
    id = Column(Integer, primary_key=True, index=True)
    audio_id = Column(Integer, ForeignKey("files.id"), nullable=False)
    segments = Column(JSON, nullable=True)  # Stores VAD segment data
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationship
    audio_file = relationship("File")
    
    def __repr__(self):
        return f"<VadResult(id={self.id}, audio_id={self.audio_id})>"
