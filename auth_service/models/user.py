"""
SQLAlchemy models for Auth Service
PostgreSQL database models - Aligned with RBAC requirements
"""
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Table
from sqlalchemy.orm import relationship
from database.connection import Base
from datetime import datetime
import enum


class UserRole(str, enum.Enum):
    """User role enumeration"""
    student = "student"
    professor = "professor"
    admin = "admin"


class User(Base):
    """User model - supports students, professors, and admins"""
    __tablename__ = "users"
    __table_args__ = {'extend_existing': True}
    
    id = Column(Integer, primary_key=True, index=True)
    
    # Authentication fields
    spu_id = Column(String(7), unique=True, index=True, nullable=True)  # NULL for professor/admin
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    
    # Profile fields
    first_name = Column(String(100), nullable=False)
    last_name = Column(String(100), nullable=False)
    role = Column(String(20), nullable=False)
    
    # Student-specific fields
    department_id = Column(Integer, nullable=True)
    college_code = Column(Integer, nullable=True)
    enrollment_year = Column(Integer, nullable=True)
    
    # Status
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    assigned_courses = relationship("ProfessorCourse", back_populates="professor", cascade="all, delete-orphan")
    
    @property
    def full_name(self):
        """Get full name"""
        return f"{self.first_name} {self.last_name}"
    
    def __repr__(self):
        return f"<User(id={self.id}, email='{self.email}', role={self.role})>"


# Association table for Professor-Course relationship
class ProfessorCourse(Base):
    """Professor-Course assignment model"""
    __tablename__ = "professor_courses"
    
    id = Column(Integer, primary_key=True, index=True)
    professor_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(Integer, nullable=False, index=True)  # Reference to course in course service
    assigned_at = Column(DateTime, default=datetime.utcnow)
    assigned_by = Column(Integer, nullable=True)  # Admin who assigned
    
    # Relationships
    professor = relationship("User", back_populates="assigned_courses")
    
    def __repr__(self):
        return f"<ProfessorCourse(professor_id={self.professor_id}, course_id={self.course_id})>"
