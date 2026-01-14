"""
Course Model - References courses from unified database
Maps to 'courses' table
"""
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from database.connection import Base
from datetime import datetime


class Course(Base):
    __tablename__ = "courses"
    
    id = Column(Integer, primary_key=True, index=True)
    course_code = Column(String(20), unique=True, nullable=False)
    name = Column(String(255), nullable=False)
    year = Column(Integer, nullable=False)
    description = Column(String, nullable=True)
    is_shared = Column(Boolean, default=False)
    minio_bucket = Column(String(100), nullable=False)
    milvus_partition = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    files = relationship("File", back_populates="course")
    
    def __repr__(self):
        return f"<Course(id={self.id}, code={self.course_code}, name={self.name})>"
