"""
File Model - Shared between audio and PDF processors
Maps to unified 'files' table
"""
from sqlalchemy import Column, String, Integer, DateTime, BigInteger
from database.connection import Base
from datetime import datetime


class File(Base):
    __tablename__ = "files"
    
    id = Column(Integer, primary_key=True, index=True)
    course_id = Column(Integer, nullable=False, index=True)  # ✅ Removed ForeignKey temporarily
    filename = Column(String(255), nullable=False)
    file_type = Column(String(10), nullable=False)  # 'audio' or 'pdf'
    file_size = Column(BigInteger, nullable=False)
    minio_path = Column(String, nullable=False)
    upload_date = Column(DateTime, default=datetime.utcnow)
    uploaded_by = Column(Integer, nullable=True)  # ✅ Removed ForeignKey temporarily
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self):
        return f"<File(id={self.id}, filename={self.filename}, type={self.file_type})>"
