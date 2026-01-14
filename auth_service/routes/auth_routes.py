"""
Auth Routes
API endpoints for authentication and authorization
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List
import logging

from database.session import get_db
from services.auth_service import AuthService, AuthError
from schemas.user import (
    StudentCreate, ProfessorCreate, AdminCreate,
    UserResponse, LoginRequest, TokenResponse, 
    RefreshTokenRequest, PasswordChangeRequest,
    AssignProfessorRequest, UnassignProfessorRequest,
    ProfessorCourseResponse, ProfessorWithCoursesResponse
)
from dependencies.auth import get_current_active_user, require_admin
from models.user import User
from repositories.user_repository import UserRepository

logger = logging.getLogger(__name__)

router = APIRouter()


# ==================== Public Endpoints ====================

@router.post("/register/student", response_model=UserResponse, status_code=201)
def register_student(
    student_data: StudentCreate,
    db: Session = Depends(get_db)
):
    """
    Register a new student (public endpoint)
    
    - **spu_id**: SPU ID (7 digits)
    - **email**: Email address
    - **password**: Password (min 8 characters)
    - **first_name**: First name
    - **last_name**: Last name
    - **department_id**: Optional department ID
    """
    service = AuthService(db)
    
    try:
        user = service.register_student(student_data)
        logger.info(f"✅ Student registered: {user.spu_id}")
        return user
    except AuthError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/login", response_model=TokenResponse)
def login(
    login_data: LoginRequest,
    db: Session = Depends(get_db)
):
    """
    Authenticate user and get access tokens
    
    - **identifier**: SPU ID for students, Email for professors/admins
    - **password**: Password
    
    Returns access token and refresh token
    """
    service = AuthService(db)
    
    try:
        result = service.login(login_data)
        
        return TokenResponse(
            access_token=result["access_token"],
            refresh_token=result["refresh_token"],
            token_type=result["token_type"],
            expires_in=result["expires_in"],
            user=result["user"]
        )
    except AuthError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
            headers={"WWW-Authenticate": "Bearer"}
        )


@router.post("/refresh")
def refresh_token(
    refresh_data: RefreshTokenRequest,
    db: Session = Depends(get_db)
):
    """
    Refresh access token using refresh token
    
    - **refresh_token**: Valid refresh token
    
    Returns new access token
    """
    service = AuthService(db)
    
    try:
        result = service.refresh_access_token(refresh_data.refresh_token)
        return result
    except AuthError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
            headers={"WWW-Authenticate": "Bearer"}
        )


# ==================== Protected Endpoints ====================

@router.get("/me", response_model=UserResponse)
def get_current_user_info(
    current_user: User = Depends(get_current_active_user)
):
    """
    Get current authenticated user information
    
    Requires valid access token in Authorization header:
    Authorization: Bearer <access_token>
    """
    return current_user


@router.post("/change-password")
def change_password(
    password_data: PasswordChangeRequest,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """
    Change user password
    
    - **old_password**: Current password
    - **new_password**: New password
    
    Requires authentication
    """
    from utils.security import verify_password, hash_password, validate_password_strength
    
    # Verify old password
    if not verify_password(password_data.old_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid current password"
        )
    
    # Validate new password
    is_valid, error_msg = validate_password_strength(password_data.new_password)
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error_msg)
    
    # Update password
    current_user.password_hash = hash_password(password_data.new_password)
    db.commit()
    
    logger.info(f"✅ Password changed for user: {current_user.email}")
    
    return {"message": "Password changed successfully"}


@router.post("/logout")
def logout(
    current_user: User = Depends(get_current_active_user)
):
    """
    Logout user
    
    Note: Since we're using stateless JWT, this is a client-side operation.
    Client should discard the tokens after calling this endpoint.
    """
    logger.info(f"✅ User logged out: {current_user.email}")
    
    return {"message": "Logged out successfully"}


# ==================== Admin Only Endpoints ====================

@router.post("/admin/register/professor", response_model=UserResponse, status_code=201)
def register_professor(
    professor_data: ProfessorCreate,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Register a new professor (Admin only)
    
    - **email**: Email address
    - **password**: Password (min 8 characters)
    - **first_name**: First name
    - **last_name**: Last name
    """
    service = AuthService(db)
    
    try:
        user = service.register_professor(professor_data)
        logger.info(f"✅ Professor registered by admin {current_user.email}: {user.email}")
        return user
    except AuthError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/admin/register/admin", response_model=UserResponse, status_code=201)
def register_admin(
    admin_data: AdminCreate,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Register a new admin (Admin only)
    
    - **email**: Email address
    - **password**: Password (min 8 characters)
    - **first_name**: First name
    - **last_name**: Last name
    """
    service = AuthService(db)
    
    try:
        user = service.register_admin(admin_data)
        logger.info(f"✅ Admin registered by admin {current_user.email}: {user.email}")
        return user
    except AuthError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/admin/assign-professor", response_model=ProfessorCourseResponse)
def assign_professor_to_course(
    assignment: AssignProfessorRequest,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Assign a professor to a course (Admin only)
    
    - **professor_id**: Professor user ID
    - **course_id**: Course ID
    """
    user_repo = UserRepository(db)
    
    try:
        # Verify professor exists and has correct role
        professor = user_repo.get_by_id(assignment.professor_id)
        if not professor or professor.role != "professor":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Professor not found"
            )
        
        result = user_repo.assign_professor_to_course(
            assignment.professor_id,
            assignment.course_id,
            current_user.id
        )
        
        logger.info(f"✅ Professor {assignment.professor_id} assigned to course {assignment.course_id} by admin {current_user.email}")
        return result
        
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Assignment failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Assignment failed")


@router.post("/admin/unassign-professor")
def unassign_professor_from_course(
    unassignment: UnassignProfessorRequest,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Unassign a professor from a course (Admin only)
    
    - **professor_id**: Professor user ID
    - **course_id**: Course ID
    """
    user_repo = UserRepository(db)
    
    try:
        user_repo.unassign_professor_from_course(
            unassignment.professor_id,
            unassignment.course_id
        )
        
        logger.info(f"✅ Professor {unassignment.professor_id} unassigned from course {unassignment.course_id} by admin {current_user.email}")
        return {"message": "Professor unassigned successfully"}
        
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Unassignment failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Unassignment failed")


@router.get("/admin/users", response_model=List[UserResponse])
def get_all_users(
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Get all users (Admin only)
    """
    user_repo = UserRepository(db)
    
    try:
        users = user_repo.get_all_users()
        return users
    except Exception as e:
        logger.error(f"❌ Failed to get users: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to fetch users")


@router.delete("/admin/users/{user_id}")
def delete_user(
    user_id: int,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Delete a user (Admin only)
    """
    user_repo = UserRepository(db)
    
    try:
        # Prevent deleting yourself
        if user_id == current_user.id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot delete your own account"
            )
        
        user = user_repo.get_by_id(user_id)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found"
            )
        
        user_repo.delete_user(user_id)
        logger.info(f"✅ User {user_id} deleted by admin {current_user.email}")
        return {"message": "User deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Failed to delete user: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to delete user")


@router.get("/admin/professors", response_model=List[ProfessorWithCoursesResponse])
def get_all_professors(
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Get all professors with their assigned courses (Admin only)
    """
    user_repo = UserRepository(db)
    
    try:
        professors = user_repo.get_all_professors()
        
        # Add assigned courses to each professor
        result = []
        for prof in professors:
            prof_dict = UserResponse.model_validate(prof).model_dump()
            prof_dict["assigned_course_ids"] = user_repo.get_professor_courses(prof.id)
            result.append(prof_dict)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Failed to get professors: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to fetch professors")


# ==================== Public Professor Info ====================

@router.get("/professors", response_model=List[ProfessorWithCoursesResponse])
def get_professors_public(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """
    Get all professors with their assigned courses (accessible to all authenticated users)
    
    This is a public endpoint for displaying professor names on courses.
    """
    user_repo = UserRepository(db)
    
    try:
        professors = user_repo.get_all_professors()
        
        # Add assigned courses to each professor
        result = []
        for prof in professors:
            prof_dict = UserResponse.model_validate(prof).model_dump()
            prof_dict["assigned_course_ids"] = user_repo.get_professor_courses(prof.id)
            result.append(prof_dict)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Failed to get professors: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to fetch professors")


# ==================== Professor Endpoints ====================

@router.get("/professor/my-courses", response_model=List[int])
def get_my_assigned_courses(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """
    Get courses assigned to current professor
    
    Requires professor authentication
    """
    if current_user.role != "professor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only professors can access this endpoint"
        )
    
    user_repo = UserRepository(db)
    
    try:
        course_ids = user_repo.get_professor_courses(current_user.id)
        return course_ids
    except Exception as e:
        logger.error(f"❌ Failed to get professor courses: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to fetch courses")
