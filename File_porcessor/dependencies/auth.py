"""
Authentication dependencies for PDF Service
Validates JWT tokens from Auth Service
"""
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import Optional
import logging
from jose import jwt, JWTError

from config import settings

logger = logging.getLogger(__name__)

security = HTTPBearer()

# Use SECRET_KEY from settings
SECRET_KEY = settings.SECRET_KEY
ALGORITHM = settings.ALGORITHM


class CurrentUser:
    """Current user information from token"""
    def __init__(self, user_data: dict):
        self.id = user_data.get("sub")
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
            logger.warning("Token type is not 'access'")
            return None
        return payload
    except JWTError as e:
        logger.error(f"Token decode error: {e}")
        return None


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> CurrentUser:
    """Get current authenticated user from token"""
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
