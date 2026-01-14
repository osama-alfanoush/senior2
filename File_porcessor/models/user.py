"""
User Model - References users from unified database
"""
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey
from database.connection import Base
from datetime import datetime


class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    spu_id = Column(String(7), unique=True, nullable=False)
    username = Column(String(100), unique=True, nullable=False)
    email = Column(String(255), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False)  # 'student', 'professor', 'admin'
    department_id = Column(Integer, nullable=True)
    college_code = Column(Integer, nullable=True)
    enrollment_year = Column(Integer, nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self):
        return f"<User(id={self.id}, spu_id={self.spu_id}, role={self.role})>"
