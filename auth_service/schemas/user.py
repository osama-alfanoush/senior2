"""
Pydantic schemas for User and Auth
"""
from pydantic import BaseModel, Field, EmailStr, field_validator, ConfigDict
from typing import Optional, List
from datetime import datetime
from enum import Enum


class UserRole(str, Enum):
    """User role enumeration"""
    STUDENT = "student"
    PROFESSOR = "professor"
    ADMIN = "admin"


# ==================== User Schemas ====================

class UserBase(BaseModel):
    """Base user schema"""
    email: EmailStr = Field(..., description="Email address")
    first_name: str = Field(..., min_length=1, max_length=100, description="First name")
    last_name: str = Field(..., min_length=1, max_length=100, description="Last name")
    role: UserRole = Field(..., description="User role")


class StudentCreate(UserBase):
    """Schema for creating a student"""
    spu_id: str = Field(..., min_length=7, max_length=7, description="SPU ID (7 digits)")
    password: str = Field(..., min_length=8, description="Password")
    department_id: Optional[int] = Field(None, description="Department ID")
    role: UserRole = Field(UserRole.STUDENT, description="Must be student")
    
    @field_validator('spu_id')
    def validate_spu_id(cls, v):
        if not v.isdigit():
            raise ValueError("SPU ID must contain only digits")
        if len(v) != 7:
            raise ValueError("SPU ID must be exactly 7 digits")
        return v
    
    @field_validator('role')
    def validate_role(cls, v):
        if v != UserRole.STUDENT:
            raise ValueError("This endpoint is for student registration only")
        return v


class ProfessorCreate(UserBase):
    """Schema for creating a professor"""
    password: str = Field(..., min_length=8, description="Password")
    role: UserRole = Field(UserRole.PROFESSOR, description="Must be professor")
    
    @field_validator('role')
    def validate_role(cls, v):
        if v != UserRole.PROFESSOR:
            raise ValueError("Role must be professor")
        return v


class AdminCreate(UserBase):
    """Schema for creating an admin"""
    password: str = Field(..., min_length=8, description="Password")
    role: UserRole = Field(UserRole.ADMIN, description="Must be admin")
    
    @field_validator('role')
    def validate_role(cls, v):
        if v != UserRole.ADMIN:
            raise ValueError("Role must be admin")
        return v


class UserResponse(BaseModel):
    """Schema for user response"""
    id: int
    spu_id: Optional[str]
    email: str
    first_name: str
    last_name: str
    full_name: str
    role: str
    department_id: Optional[int]
    college_code: Optional[int]
    enrollment_year: Optional[int]
    is_active: bool
    created_at: datetime
    updated_at: Optional[datetime]
    
    model_config = ConfigDict(from_attributes=True)


class ProfessorWithCoursesResponse(UserResponse):
    """Professor response with assigned courses"""
    assigned_course_ids: List[int] = []


# ==================== Auth Schemas ====================

class LoginRequest(BaseModel):
    """Schema for login request - handles both student and professor/admin login"""
    identifier: str = Field(..., description="SPU ID for students, Email for professors/admin")
    password: str = Field(..., description="Password")


class TokenResponse(BaseModel):
    """Schema for token response"""
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


class RefreshTokenRequest(BaseModel):
    """Schema for refresh token request"""
    refresh_token: str = Field(..., description="Refresh token")


class PasswordChangeRequest(BaseModel):
    """Schema for password change"""
    old_password: str = Field(..., description="Current password")
    new_password: str = Field(..., min_length=8, description="New password")


# ==================== Professor-Course Assignment ====================

class AssignProfessorRequest(BaseModel):
    """Schema for assigning professor to course"""
    professor_id: int = Field(..., description="Professor user ID")
    course_id: int = Field(..., description="Course ID")


class UnassignProfessorRequest(BaseModel):
    """Schema for unassigning professor from course"""
    professor_id: int = Field(..., description="Professor user ID")
    course_id: int = Field(..., description="Course ID")


class ProfessorCourseResponse(BaseModel):
    """Schema for professor-course assignment response"""
    id: int
    professor_id: int
    course_id: int
    assigned_at: datetime
    
    model_config = ConfigDict(from_attributes=True)
