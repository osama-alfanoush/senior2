"""
Auth Service
Business logic for authentication and authorization
"""
from typing import Optional
from sqlalchemy.orm import Session
import logging

from models.user import User, UserRole
from schemas.user import StudentCreate, ProfessorCreate, AdminCreate, LoginRequest
from repositories.user_repository import UserRepository
from utils.security import (
    verify_password, create_access_token, create_refresh_token,
    decode_token, validate_password_strength, validate_spu_id
)
from config import settings

logger = logging.getLogger(__name__)


class AuthError(Exception):
    """Custom exception for authentication errors"""
    pass


class AuthService:
    """Service for authentication operations"""
    
    def __init__(self, db: Session):
        self.db = db
        self.user_repo = UserRepository(db)
    
    def register_student(self, student_data: StudentCreate) -> User:
        """Register a new student"""
        try:
            # Validate SPU ID
            is_valid, error_msg = validate_spu_id(student_data.spu_id)
            if not is_valid:
                raise AuthError(error_msg)
            
            # Validate password
            is_valid, error_msg = validate_password_strength(student_data.password)
            if not is_valid:
                raise AuthError(error_msg)
            
            user = self.user_repo.create_student(student_data)
            logger.info(f"✅ Student registered: {user.spu_id}")
            return user
            
        except ValueError as e:
            raise AuthError(str(e))
        except Exception as e:
            logger.error(f"❌ Student registration failed: {e}")
            raise AuthError(f"Registration failed: {str(e)}")
    
    def register_professor(self, professor_data: ProfessorCreate) -> User:
        """Register a new professor (admin only)"""
        try:
            # Validate password
            is_valid, error_msg = validate_password_strength(professor_data.password)
            if not is_valid:
                raise AuthError(error_msg)
            
            user = self.user_repo.create_professor(professor_data)
            logger.info(f"✅ Professor registered: {user.email}")
            return user
            
        except ValueError as e:
            raise AuthError(str(e))
        except Exception as e:
            logger.error(f"❌ Professor registration failed: {e}")
            raise AuthError(f"Registration failed: {str(e)}")
    
    def register_admin(self, admin_data: AdminCreate) -> User:
        """Register a new admin (super admin only)"""
        try:
            # Validate password
            is_valid, error_msg = validate_password_strength(admin_data.password)
            if not is_valid:
                raise AuthError(error_msg)
            
            user = self.user_repo.create_admin(admin_data)
            logger.info(f"✅ Admin registered: {user.email}")
            return user
            
        except ValueError as e:
            raise AuthError(str(e))
        except Exception as e:
            logger.error(f"❌ Admin registration failed: {e}")
            raise AuthError(f"Registration failed: {str(e)}")
    
    def login(self, login_data: LoginRequest) -> dict:
        """
        Authenticate user and generate tokens
        Students login with SPU ID, Professors/Admin login with email
        """
        try:
            identifier = login_data.identifier
            user = None
            
            # Try to determine if identifier is SPU ID (7 digits) or email
            if identifier.isdigit() and len(identifier) == 7:
                # Student login with SPU ID
                user = self.user_repo.get_by_spu_id(identifier)
            else:
                # Professor/Admin login with email
                user = self.user_repo.get_by_email(identifier)
            
            if not user:
                logger.warning(f"⚠️ Login attempt with invalid identifier: {identifier}")
                raise AuthError("Invalid credentials")
            
            # Check if user is active
            if not user.is_active:
                logger.warning(f"⚠️ Login attempt for inactive user: {identifier}")
                raise AuthError("User account is inactive")
            
            # Verify password
            if not verify_password(login_data.password, user.password_hash):
                logger.warning(f"⚠️ Invalid password for user: {identifier}")
                raise AuthError("Invalid credentials")
            
            # Generate tokens
            token_data = {
                "sub": str(user.id),  # Use user ID as subject
                "email": user.email,
                "role": user.role
            }
            
            access_token = create_access_token(token_data)
            refresh_token = create_refresh_token(token_data)
            
            logger.info(f"✅ User logged in: {user.email} ({user.role})")
            
            return {
                "access_token": access_token,
                "refresh_token": refresh_token,
                "token_type": "bearer",
                "expires_in": settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
                "user": user
            }
            
        except AuthError:
            raise
        except Exception as e:
            logger.error(f"❌ Login failed: {e}")
            raise AuthError(f"Login failed: {str(e)}")
    
    def refresh_access_token(self, refresh_token: str) -> dict:
        """Generate new access token from refresh token"""
        try:
            payload = decode_token(refresh_token)
            
            if not payload:
                raise AuthError("Invalid refresh token")
            
            if payload.get("type") != "refresh":
                raise AuthError("Invalid token type")
            
            user_id = payload.get("sub")
            if not user_id:
                raise AuthError("Invalid token payload")
            
            # Verify user still exists and is active
            user = self.user_repo.get_by_id(int(user_id))
            
            if not user or not user.is_active:
                raise AuthError("User not found or inactive")
            
            # Generate new access token
            token_data = {
                "sub": str(user.id),
                "email": user.email,
                "role": user.role
            }
            access_token = create_access_token(token_data)
            
            logger.info(f"✅ Access token refreshed for user: {user.email}")
            
            return {
                "access_token": access_token,
                "token_type": "bearer",
                "expires_in": settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
            }
            
        except AuthError:
            raise
        except Exception as e:
            logger.error(f"❌ Token refresh failed: {e}")
            raise AuthError(f"Token refresh failed: {str(e)}")
    
    def get_current_user(self, token: str) -> Optional[User]:
        """Get current user from access token"""
        try:
            payload = decode_token(token)
            
            if not payload:
                return None
            
            if payload.get("type") != "access":
                return None
            
            user_id = payload.get("sub")
            if not user_id:
                return None
            
            user = self.user_repo.get_by_id(int(user_id))
            
            if not user or not user.is_active:
                return None
            
            return user
            
        except Exception as e:
            logger.error(f"❌ Get current user failed: {e}")
            return None
