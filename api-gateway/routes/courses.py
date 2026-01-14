"""
Courses routes
Proxy all requests to Course Processor Service
"""
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import Optional
from services.service_client import service_client
from config import settings
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


class CourseCreate(BaseModel):
    """Create course request"""
    course_code: str
    name: str
    year: int
    description: Optional[str] = None
    is_shared: bool = False


class CourseUpdate(BaseModel):
    """Update course request"""
    name: Optional[str] = None
    year: Optional[int] = None
    description: Optional[str] = None
    is_shared: Optional[bool] = None


class CourseFileLink(BaseModel):
    """Link file to course request"""
    file_id: str
    file_type: str  # "pdf" or "audio"


@router.post("/")
async def create_course(course: CourseCreate, request: Request):
    """Create new course"""
    logger.info(f"📚 Creating course: {course.name}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint="/courses/",
        method="POST",
        json_data=course.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Course creation failed"))
    
    logger.info(f"✅ Course created: {course.name}")
    return result


@router.get("/")
async def list_courses(request: Request):
    """List all courses"""
    logger.info("📚 Listing all courses")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    params = dict(request.query_params)
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint="/courses/",
        method="GET",
        headers=headers,
        params=params
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "List failed"))
    
    logger.info(f"✅ Courses retrieved")
    return result


@router.get("/stats")
async def get_statistics(request: Request):
    """Get course statistics"""
    logger.info("📊 Getting course statistics")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint="/courses/stats",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Stats failed"))
    
    return result


@router.get("/{course_id}")
async def get_course(course_id: int, request: Request):
    """Get course details"""
    logger.info(f"📂 Getting course: {course_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/courses/{course_id}",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Course not found"))
    
    logger.info(f"✅ Course retrieved: {course_id}")
    return result


@router.get("/{course_id}/complete")
async def get_course_complete(course_id: int, request: Request):
    """Get complete course info with files"""
    logger.info(f"📂 Getting complete course: {course_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/courses/{course_id}/complete",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Course not found"))
    
    logger.info(f"✅ Complete course retrieved: {course_id}")
    return result


@router.get("/{course_id}/files")
async def get_course_files(course_id: int, request: Request):
    """Get files linked to course"""
    logger.info(f"📁 Getting files for course: {course_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/courses/{course_id}/files",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Failed to get files"))
    
    logger.info(f"✅ Files retrieved for course: {course_id}")
    return result


@router.put("/{course_id}")
async def update_course(course_id: int, course: CourseUpdate, request: Request):
    """Update course"""
    logger.info(f"📝 Updating course: {course_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/courses/{course_id}",
        method="PUT",
        json_data=course.dict(exclude_unset=True),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Update failed"))
    
    logger.info(f"✅ Course updated: {course_id}")
    return result


@router.delete("/{course_id}")
async def delete_course(course_id: int, request: Request):
    """Delete course"""
    logger.info(f"🗑️ Deleting course: {course_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/courses/{course_id}",
        method="DELETE",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Delete failed"))
    
    logger.info(f"✅ Course deleted: {course_id}")
    return result


@router.post("/{course_id}/files")
async def link_file_to_course(
    course_id: int,
    file_link: CourseFileLink,
    request: Request
):
    """Link file to course"""
    logger.info(f"🔗 Linking {file_link.file_type} file {file_link.file_id} to course {course_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/courses/{course_id}/files",
        method="POST",
        json_data=file_link.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Link failed"))
    
    logger.info(f"✅ File linked successfully to course {course_id}")
    return result


@router.delete("/{course_id}/files/{file_id}")
async def unlink_file_from_course(
    course_id: int,
    file_id: str,
    request: Request
):
    """Unlink file from course"""
    logger.info(f"🔌 Unlinking file {file_id} from course {course_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/courses/{course_id}/files/{file_id}",
        method="DELETE",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Unlink failed"))
    
    logger.info(f"✅ File unlinked from course {course_id}")
    return result
