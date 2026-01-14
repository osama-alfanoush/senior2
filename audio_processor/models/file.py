"""
File Model - Unified model for audio and PDF files
Maps to 'files' table in unified database
"""
from sqlalchemy import Column, String, Integer, DateTime, BigInteger, ForeignKey
from sqlalchemy.orm import relationship
from database.connection import Base
from datetime import datetime


class File(Base):
    __tablename__ = "files"
    
    id = Column(Integer, primary_key=True, index=True)
    course_id = Column(Integer, ForeignKey("courses.id"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(10), nullable=False)  # 'audio' or 'pdf'
    file_size = Column(BigInteger, nullable=False)
    minio_path = Column(String, nullable=False)
    upload_date = Column(DateTime, default=datetime.utcnow)
    uploaded_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    course = relationship("Course", back_populates="files")
    uploader = relationship("User", foreign_keys=[uploaded_by])
    transcription = relationship("Transcription", back_populates="audio_file", uselist=False)
    
    def __repr__(self):
        return f"<File(id={self.id}, filename={self.filename}, type={self.file_type})>"
