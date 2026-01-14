"""
SQLAlchemy models for Course Processor
PostgreSQL database models - Aligned with unified schema
"""
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Boolean, Enum as SQLEnum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from datetime import datetime
import enum

from database.connection import Base


class FileType(str, enum.Enum):
    """File type enumeration"""
    PDF = "pdf"
    AUDIO = "audio"


class Course(Base):
    """Course/Subject model - matches unified schema"""
    __tablename__ = "courses"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    course_code = Column(String(20), unique=True, nullable=False, index=True)
    name = Column(String(255), nullable=False)
    year = Column(Integer, nullable=False)
    description = Column(String, nullable=True)
    is_shared = Column(Boolean, default=False)
    minio_bucket = Column(String(100), nullable=False)
    milvus_partition = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    files = relationship("CourseFile", back_populates="course", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Course(id={self.id}, code='{self.course_code}', name='{self.name}')>"
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            "id": self.id,
            "course_code": self.course_code,
            "name": self.name,
            "year": self.year,
            "description": self.description,
            "is_shared": self.is_shared,
            "minio_bucket": self.minio_bucket,
            "milvus_partition": self.milvus_partition,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "pdf_count": len([f for f in self.files if f.file_type == FileType.PDF]),
            "audio_count": len([f for f in self.files if f.file_type == FileType.AUDIO]),
            "total_files": len(self.files)
        }


class CourseFile(Base):
    """Course file association model"""
    __tablename__ = "course_files"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    course_id = Column(Integer, ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    file_id = Column(String(100), nullable=False, index=True)  # Reference to file in other service
    file_type = Column(SQLEnum(FileType), nullable=False, index=True)
    linked_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    course = relationship("Course", back_populates="files")
    
    def __repr__(self):
        return f"<CourseFile(course_id={self.course_id}, file_id='{self.file_id}', type={self.file_type})>"
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            "id": self.id,
            "course_id": self.course_id,
            "file_id": self.file_id,
            "file_type": self.file_type.value,
            "linked_at": self.linked_at.isoformat() if self.linked_at else None
        }


class Department(Base):
    """Department model"""
    __tablename__ = "departments"
    __table_args__ = {'extend_existing': True}
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    code = Column(String(50), unique=True, nullable=False, index=True)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self):
        return f"<Department(id={self.id}, code='{self.code}', name='{self.name}')>"
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            "id": self.id,
            "name": self.name,
            "code": self.code,
            "description": self.description,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }


class CourseDepartment(Base):
    """Course-Department association model"""
    __tablename__ = "course_departments"
    __table_args__ = {'extend_existing': True}
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    course_id = Column(Integer, ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    department_id = Column(Integer, ForeignKey("departments.id", ondelete="CASCADE"), nullable=False, index=True)
    is_mandatory = Column(Boolean, default=True, nullable=False)
    
    def __repr__(self):
        return f"<CourseDepartment(course_id={self.course_id}, department_id={self.department_id})>"
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            "id": self.id,
            "course_id": self.course_id,
            "department_id": self.department_id,
            "is_mandatory": self.is_mandatory
        }
