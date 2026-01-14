"""
Course Routes with RBAC
API endpoints for course management
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import List
import logging

from database.session import get_db
from services.course_service import CourseService
from schemas.course import (
    CourseCreate, CourseUpdate, CourseResponse,
    CourseListResponse, CourseFileLinkRequest,
    CourseFileResponse, CourseStatsResponse
)
from dependencies.auth import (
    get_current_user, require_admin, require_professor,
    require_student, CurrentUser
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/courses", tags=["Courses"])


# ==================== Public/Student Endpoints ====================

@router.get("/", response_model=CourseListResponse)
def list_courses(
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(100, ge=1, le=500, description="Maximum records to return"),
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    List all courses with pagination (Authenticated users only)
    
    - **skip**: Number of records to skip (default: 0)
    - **limit**: Maximum records to return (default: 100, max: 500)
    """
    service = CourseService(db)
    courses = service.list_courses(skip=skip, limit=limit)
    
    # Convert to response format
    course_responses = []
    for course in courses:
        course_responses.append({
            "id": course.id,
            "course_code": course.course_code,
            "name": course.name,
            "year": course.year,
            "description": course.description,
            "is_shared": course.is_shared,
            "minio_bucket": course.minio_bucket,
            "milvus_partition": course.milvus_partition,
            "created_at": course.created_at,
            "updated_at": course.updated_at,
            "pdf_count": len([f for f in course.files if f.file_type.value == "pdf"]),
            "audio_count": len([f for f in course.files if f.file_type.value == "audio"]),
            "total_files": len(course.files)
        })
    
    return CourseListResponse(
        courses=course_responses,
        total=len(course_responses),
        skip=skip,
        limit=limit
    )


@router.get("/stats", response_model=CourseStatsResponse)
def get_statistics(
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get course statistics (Authenticated users only)"""
    service = CourseService(db)
    return service.get_statistics()


@router.get("/{course_id}", response_model=CourseResponse)
def get_course(
    course_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get course by ID (Authenticated users only)
    
    - **course_id**: Course ID
    """
    service = CourseService(db)
    course = service.get_course(course_id)
    
    if not course:
        raise HTTPException(status_code=404, detail=f"Course {course_id} not found")
    
    return {
        "id": course.id,
        "course_code": course.course_code,
        "name": course.name,
        "year": course.year,
        "description": course.description,
        "is_shared": course.is_shared,
        "minio_bucket": course.minio_bucket,
        "milvus_partition": course.milvus_partition,
        "created_at": course.created_at,
        "updated_at": course.updated_at,
        "pdf_count": len([f for f in course.files if f.file_type.value == "pdf"]),
        "audio_count": len([f for f in course.files if f.file_type.value == "audio"]),
        "total_files": len(course.files)
    }


@router.get("/{course_id}/files", response_model=List[CourseFileResponse])
def get_course_files(
    course_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get all files linked to a course (Authenticated users only)
    
    - **course_id**: Course ID
    """
    service = CourseService(db)
    course = service.get_course(course_id)
    
    if not course:
        raise HTTPException(status_code=404, detail=f"Course {course_id} not found")
    
    files = service.get_course_files(course_id)
    return files


@router.get("/{course_id}/complete")
def get_course_with_files(
    course_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get course with all linked files (Authenticated users only)
    
    - **course_id**: Course ID
    """
    service = CourseService(db)
    course = service.get_course(course_id)
    
    if not course:
        raise HTTPException(status_code=404, detail=f"Course {course_id} not found")
    
    files = service.get_course_files(course_id)
    
    return {
        "id": course.id,
        "course_code": course.course_code,
        "name": course.name,
        "year": course.year,
        "description": course.description,
        "is_shared": course.is_shared,
        "minio_bucket": course.minio_bucket,
        "milvus_partition": course.milvus_partition,
        "created_at": course.created_at,
        "updated_at": course.updated_at,
        "pdf_count": len([f for f in files if f.file_type.value == "pdf"]),
        "audio_count": len([f for f in files if f.file_type.value == "audio"]),
        "total_files": len(files),
        "files": files
    }


# ==================== Admin Only Endpoints ====================

@router.post("/", response_model=CourseResponse, status_code=201)
def create_course(
    course_data: CourseCreate,
    current_user: CurrentUser = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Create a new course (Admin only)
    
    - **course_code**: Unique course code (required)
    - **name**: Course name (required)
    - **year**: Academic year level 1-5 (required)
    - **description**: Course description (optional)
    - **is_shared**: Is course shared (default: False)
    """
    service = CourseService(db)
    
    try:
        course = service.create_course(course_data)
        logger.info(f"✅ Course created by admin {current_user.email}: {course.name} (ID: {course.id})")
        
        return {
            "id": course.id,
            "course_code": course.course_code,
            "name": course.name,
            "year": course.year,
            "description": course.description,
            "is_shared": course.is_shared,
            "minio_bucket": course.minio_bucket,
            "milvus_partition": course.milvus_partition,
            "created_at": course.created_at,
            "updated_at": course.updated_at,
            "pdf_count": 0,
            "audio_count": 0,
            "total_files": 0
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Failed to create course: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/{course_id}", response_model=CourseResponse)
def update_course(
    course_id: int,
    course_data: CourseUpdate,
    current_user: CurrentUser = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Update course (Admin only)
    
    - **course_id**: Course ID
    - **name**: New course name (optional)
    - **year**: New year (optional)
    - **description**: New description (optional)
    - **is_shared**: New shared status (optional)
    """
    service = CourseService(db)
    
    try:
        course = service.update_course(course_id, course_data)
        
        if not course:
            raise HTTPException(status_code=404, detail=f"Course {course_id} not found")
        
        logger.info(f"✅ Course updated by admin {current_user.email}: {course.name}")
        
        return {
            "id": course.id,
            "course_code": course.course_code,
            "name": course.name,
            "year": course.year,
            "description": course.description,
            "is_shared": course.is_shared,
            "minio_bucket": course.minio_bucket,
            "milvus_partition": course.milvus_partition,
            "created_at": course.created_at,
            "updated_at": course.updated_at,
            "pdf_count": len([f for f in course.files if f.file_type.value == "pdf"]),
            "audio_count": len([f for f in course.files if f.file_type.value == "audio"]),
            "total_files": len(course.files)
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Failed to update course: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/{course_id}")
def delete_course(
    course_id: int,
    current_user: CurrentUser = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """
    Delete course (Admin only)
    
    - **course_id**: Course ID
    
    Note: This will also unlink all files from the course
    """
    service = CourseService(db)
    
    success = service.delete_course(course_id)
    
    if not success:
        raise HTTPException(status_code=404, detail=f"Course {course_id} not found")
    
    logger.info(f"✅ Course {course_id} deleted by admin {current_user.email}")
    return {"message": f"Course {course_id} deleted successfully"}


# ==================== Professor/Admin File Management ====================

@router.post("/{course_id}/files", status_code=201)
def link_file_to_course(
    course_id: int,
    file_link: CourseFileLinkRequest,
    current_user: CurrentUser = Depends(require_professor),
    db: Session = Depends(get_db)
):
    """
    Link a file to a course (Professor or Admin)
    
    NOTE: For now, any professor can link files. 
    TODO: Add professor-course assignment check via Auth Service
    
    - **course_id**: Course ID
    - **file_id**: File ID from file processor service
    - **file_type**: Type of file ('pdf' or 'audio')
    """
    service = CourseService(db)
    
    try:
        success = service.link_file(course_id, file_link.file_id, file_link.file_type.value)
        
        if success:
            logger.info(f"✅ File {file_link.file_id} linked to course {course_id} by {current_user.role} {current_user.email}")
            return {
                "message": f"File {file_link.file_id} linked to course {course_id}",
                "course_id": course_id,
                "file_id": file_link.file_id,
                "file_type": file_link.file_type.value
            }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Failed to link file: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/{course_id}/files/{file_id}")
def unlink_file_from_course(
    course_id: int,
    file_id: str,
    current_user: CurrentUser = Depends(require_professor),
    db: Session = Depends(get_db)
):
    """
    Unlink a file from a course (Professor or Admin)
    
    NOTE: For now, any professor can unlink files.
    TODO: Add professor-course assignment check via Auth Service
    
    - **course_id**: Course ID
    - **file_id**: File ID to unlink
    """
    service = CourseService(db)
    
    success = service.unlink_file(course_id, file_id)
    
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"File {file_id} not linked to course {course_id}"
        )
    
    logger.info(f"✅ File {file_id} unlinked from course {course_id} by {current_user.role} {current_user.email}")
    return {"message": f"File {file_id} unlinked from course {course_id}"}
