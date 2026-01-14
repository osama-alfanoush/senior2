"""
Authentication dependencies for Course Service
Validates JWT tokens from Auth Service
"""
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import Optional
import httpx
import logging
from jose import jwt, JWTError

from config import settings

logger = logging.getLogger(__name__)

security = HTTPBearer()

# JWT settings (must match Auth Service)
SECRET_KEY = settings.SECRET_KEY if hasattr(settings, 'SECRET_KEY') else "your-secret-key-change-in-production-please"
ALGORITHM = "HS256"


class CurrentUser:
    """Current user information from token"""
    def __init__(self, user_data: dict):
        self.id = user_data.get("sub")  # User ID
        self.email = user_data.get("email")
        self.role = user_data.get("role")
    
    def is_admin(self) -> bool:
        return self.role == "admin"
    
    def is_professor(self) -> bool:
        return self.role == "professor"
    
    def is_student(self) -> bool:
        return self.role == "student"


def decode_token(token: str) -> Optional[dict]:
    """Decode and verify JWT token"""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("type") != "access":
            return None
        return payload
    except JWTError as e:
        logger.error(f"Token decode error: {e}")
        return None


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> CurrentUser:
    """
    Get current authenticated user from token
    
    Raises:
        HTTPException: If authentication fails
    """
    token = credentials.credentials
    payload = decode_token(token)
    
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return CurrentUser(payload)


def require_admin(current_user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """Require admin role"""
    if not current_user.is_admin():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required"
        )
    return current_user


def require_professor(current_user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """Require professor role (admin also allowed)"""
    if not (current_user.is_professor() or current_user.is_admin()):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Professor access required"
        )
    return current_user


def require_student(current_user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """Require student role (or higher)"""
    if not (current_user.is_student() or current_user.is_professor() or current_user.is_admin()):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Student access required"
        )
    return current_user


async def check_professor_course_access(
    professor_id: int,
    course_id: int
) -> bool:
    """
    Check if professor has access to course via Auth Service
    
    Args:
        professor_id: Professor user ID
        course_id: Course ID
        
    Returns:
        True if professor is assigned to course, False otherwise
    """
    try:
        # Call Auth Service to check assignment
        auth_service_url = getattr(settings, 'AUTH_SERVICE_URL', 'http://localhost:2006')
        
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{auth_service_url}/auth/professor/my-courses",
                headers={"Authorization": f"Bearer {professor_id}"}  # This is simplified
            )
            
            if response.status_code == 200:
                assigned_courses = response.json()
                return course_id in assigned_courses
    except Exception as e:
        logger.error(f"Failed to check professor course access: {e}")
    
    return False


def require_professor_course_access(course_id: int):
    """
    Dependency factory to check if professor has access to specific course
    Admin always has access
    """
    async def course_access_checker(
        current_user: CurrentUser = Depends(get_current_user)
    ) -> CurrentUser:
        # Admin has access to everything
        if current_user.is_admin():
            return current_user
        
        # Professor must be assigned to the course
        if current_user.is_professor():
            has_access = await check_professor_course_access(int(current_user.id), course_id)
            if has_access:
                return current_user
        
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this course"
        )
    
    return course_access_checker
