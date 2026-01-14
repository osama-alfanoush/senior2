"""
Authentication and Authorization dependencies for Audio Service
Matches Course Service and PDF Service implementation
"""
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from typing import Optional
from config import settings
import logging

logger = logging.getLogger(__name__)

# Security scheme
security = HTTPBearer()


class TokenData:
    """Token payload data"""
    def __init__(self, user_id: str, email: str, role: str):
        self.user_id = user_id
        self.email = email
        self.role = role


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> TokenData:
    """
    Verify JWT token and extract user data
    """
    try:
        token = credentials.credentials
        
        # Decode JWT
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM]
        )
        
        # Extract user data
        user_id: str = payload.get("sub")
        email: str = payload.get("email")
        role: str = payload.get("role")
        
        if user_id is None or role is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token payload"
            )
        
        return TokenData(user_id=user_id, email=email, role=role)
        
    except JWTError as e:
        logger.error(f"JWT verification failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_current_user(token_data: TokenData = Depends(verify_token)) -> TokenData:
    """
    Get current authenticated user
    All authenticated users can access
    """
    return token_data


def require_professor(token_data: TokenData = Depends(verify_token)) -> TokenData:
    """
    Require professor or admin role
    Used for: Upload, Process, Delete operations
    """
    if token_data.role not in ["professor", "admin"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Professor access required"
        )
    return token_data


def require_admin(token_data: TokenData = Depends(verify_token)) -> TokenData:
    """
    Require admin role only
    Used for: System-wide operations
    """
    if token_data.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required"
        )
    return token_data


# Optional: Extract user_id helper
def get_user_id(token_data: TokenData = Depends(get_current_user)) -> int:
    """Extract user_id as integer"""
    return int(token_data.user_id)


def get_professor_id(token_data: TokenData = Depends(require_professor)) -> int:
    """Extract professor user_id as integer"""
    return int(token_data.user_id)
