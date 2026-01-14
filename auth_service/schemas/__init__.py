"""
Schemas package
"""
from schemas.user import (
    UserRole,
    StudentCreate,
    ProfessorCreate,
    AdminCreate,
    UserResponse,
    ProfessorWithCoursesResponse,
    LoginRequest,
    TokenResponse,
    RefreshTokenRequest,
    PasswordChangeRequest,
    AssignProfessorRequest,
    UnassignProfessorRequest,
    ProfessorCourseResponse
)

__all__ = [
    "UserRole",
    "StudentCreate",
    "ProfessorCreate",
    "AdminCreate",
    "UserResponse",
    "ProfessorWithCoursesResponse",
    "LoginRequest",
    "TokenResponse",
    "RefreshTokenRequest",
    "PasswordChangeRequest",
    "AssignProfessorRequest",
    "UnassignProfessorRequest",
    "ProfessorCourseResponse"
]
