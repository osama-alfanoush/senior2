"""
Auth routes
Proxy all requests to Auth Service (JWT-based authentication)
"""
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel, EmailStr
from services.service_client import service_client
from config import settings
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


class StudentRegisterRequest(BaseModel):
    """Student registration request"""
    spu_id: str
    email: EmailStr
    password: str
    first_name: str
    last_name: str
    role: str = "student"
    department_id: int = None


class LoginRequest(BaseModel):
    """User login request"""
    identifier: str  # SPU ID for students, Email for professors/admin
    password: str


class PasswordChangeRequest(BaseModel):
    """Password change request"""
    old_password: str
    new_password: str


class RefreshTokenRequest(BaseModel):
    """Refresh token request"""
    refresh_token: str


@router.post("/register/student")
async def register_student(request: StudentRegisterRequest):
    """Register new student"""
    logger.info(f"🔐 Registering new student: SPU ID {request.spu_id}")
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/register/student",
        method="POST",
        json_data=request.dict()
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Registration failed")
        )
    
    logger.info(f"✅ Student registered: SPU ID {request.spu_id}")
    return result


@router.post("/login")
async def login(request: LoginRequest):
    """Login user"""
    logger.info(f"🔐 User login attempt: {request.identifier}")
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/login",
        method="POST",
        json_data=request.dict()
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Login failed")
        )
    
    logger.info(f"✅ User logged in: {request.identifier}")
    return result


@router.post("/refresh")
async def refresh_token(request: RefreshTokenRequest):
    """Refresh access token"""
    logger.info("🔄 Refreshing access token")
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/refresh",
        method="POST",
        json_data=request.dict()
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Token refresh failed")
        )
    
    logger.info("✅ Token refreshed")
    return result


@router.get("/me")
async def get_current_user(request: Request):
    """Get current authenticated user"""
    logger.info("👤 Getting current user")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/me",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Unauthorized")
        )
    
    logger.info("✅ Current user retrieved")
    return result


@router.post("/change-password")
async def change_password(password_request: PasswordChangeRequest, request: Request):
    """Change user password"""
    logger.info("🔑 Changing password")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/change-password",
        method="POST",
        json_data=password_request.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Password change failed")
        )
    
    logger.info("✅ Password changed")
    return result


@router.post("/logout")
async def logout(request: Request):
    """Logout user"""
    logger.info("🔐 User logout")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/logout",
        method="POST",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Logout failed")
        )
    
    logger.info("✅ User logged out")
    return result


# ==================== Public Professor Info ====================

@router.get("/professors")
async def get_professors_public(request: Request):
    """Get all professors with assigned courses (accessible to all authenticated users)"""
    logger.info("👥 Getting professors (public)")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/professors",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Failed to get professors")
        )
    
    logger.info("✅ Professors retrieved (public)")
    return result


# ==================== Admin Only Endpoints ====================

class ProfessorRegisterRequest(BaseModel):
    """Professor registration request (Admin only)"""
    email: EmailStr
    password: str
    first_name: str
    last_name: str
    role: str = "professor"


class AdminRegisterRequest(BaseModel):
    """Admin registration request (Admin only)"""
    email: EmailStr
    password: str
    first_name: str
    last_name: str
    role: str = "admin"


class AssignProfessorRequest(BaseModel):
    """Assign professor to course request"""
    professor_id: int
    course_id: int


@router.post("/admin/register/professor")
async def register_professor(prof_request: ProfessorRegisterRequest, request: Request):
    """Register new professor (Admin only)"""
    logger.info(f"🔐 Registering new professor: {prof_request.email}")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/admin/register/professor",
        method="POST",
        json_data=prof_request.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Professor registration failed")
        )
    
    logger.info(f"✅ Professor registered: {prof_request.email}")
    return result


@router.post("/admin/register/admin")
async def register_admin(admin_request: AdminRegisterRequest, request: Request):
    """Register new admin (Admin only)"""
    logger.info(f"🔐 Registering new admin: {admin_request.email}")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/admin/register/admin",
        method="POST",
        json_data=admin_request.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Admin registration failed")
        )
    
    logger.info(f"✅ Admin registered: {admin_request.email}")
    return result


@router.get("/admin/users")
async def get_all_users(request: Request):
    """Get all users (Admin only)"""
    logger.info("👥 Getting all users")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/admin/users",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Failed to get users")
        )
    
    logger.info("✅ Users retrieved")
    return result


@router.delete("/admin/users/{user_id}")
async def delete_user(user_id: int, request: Request):
    """Delete a user (Admin only)"""
    logger.info(f"🗑️ Deleting user: {user_id}")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint=f"/auth/admin/users/{user_id}",
        method="DELETE",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Failed to delete user")
        )
    
    logger.info(f"✅ User {user_id} deleted")
    return result


@router.get("/admin/professors")
async def get_all_professors(request: Request):
    """Get all professors with assigned courses (Admin only)"""
    logger.info("👥 Getting all professors")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/admin/professors",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Failed to get professors")
        )
    
    logger.info("✅ Professors retrieved")
    return result


@router.post("/admin/assign-professor")
async def assign_professor(assignment: AssignProfessorRequest, request: Request):
    """Assign professor to course (Admin only)"""
    logger.info(f"📋 Assigning professor {assignment.professor_id} to course {assignment.course_id}")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/admin/assign-professor",
        method="POST",
        json_data=assignment.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Assignment failed")
        )
    
    logger.info(f"✅ Professor assigned to course")
    return result


@router.post("/admin/unassign-professor")
async def unassign_professor(assignment: AssignProfessorRequest, request: Request):
    """Unassign professor from course (Admin only)"""
    logger.info(f"📋 Unassigning professor {assignment.professor_id} from course {assignment.course_id}")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/admin/unassign-professor",
        method="POST",
        json_data=assignment.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Unassignment failed")
        )
    
    logger.info(f"✅ Professor unassigned from course")
    return result


# ==================== Professor Endpoints ====================

@router.get("/professor/my-courses")
async def get_professor_courses(request: Request):
    """Get courses assigned to current professor"""
    logger.info("📚 Getting professor's assigned courses")
    
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")
    
    headers = {"Authorization": auth_header}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.AUTH_SERVICE_URL,
        endpoint="/auth/professor/my-courses",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(
            status_code=status_code,
            detail=result.get("detail", "Failed to get courses")
        )
    
    logger.info("✅ Professor courses retrieved")
    return result
