"""
Department routes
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


class DepartmentCreate(BaseModel):
    """Create department request"""
    name: str
    code: str
    description: Optional[str] = None


class DepartmentUpdate(BaseModel):
    """Update department request"""
    name: Optional[str] = None
    code: Optional[str] = None
    description: Optional[str] = None


class CourseDepartmentLink(BaseModel):
    """Link course to department request"""
    department_id: int
    is_mandatory: bool = True


@router.get("/")
async def list_departments(request: Request):
    """List all departments"""
    logger.info("🏢 Listing all departments")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    params = dict(request.query_params)
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint="/departments/",
        method="GET",
        headers=headers,
        params=params
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "List failed"))
    
    logger.info("✅ Departments retrieved")
    return result


@router.get("/{department_id}")
async def get_department(department_id: int, request: Request):
    """Get department details"""
    logger.info(f"🏢 Getting department: {department_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/departments/{department_id}",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Department not found"))
    
    logger.info(f"✅ Department retrieved: {department_id}")
    return result


@router.post("/")
async def create_department(department: DepartmentCreate, request: Request):
    """Create new department (Admin only)"""
    logger.info(f"🏢 Creating department: {department.name}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint="/departments/",
        method="POST",
        json_data=department.dict(),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Department creation failed"))
    
    logger.info(f"✅ Department created: {department.name}")
    return result


@router.put("/{department_id}")
async def update_department(department_id: int, department: DepartmentUpdate, request: Request):
    """Update department (Admin only)"""
    logger.info(f"📝 Updating department: {department_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/departments/{department_id}",
        method="PUT",
        json_data=department.dict(exclude_unset=True),
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Update failed"))
    
    logger.info(f"✅ Department updated: {department_id}")
    return result


@router.delete("/{department_id}")
async def delete_department(department_id: int, request: Request):
    """Delete department (Admin only)"""
    logger.info(f"🗑️ Deleting department: {department_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/departments/{department_id}",
        method="DELETE",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Delete failed"))
    
    logger.info(f"✅ Department deleted: {department_id}")
    return result


@router.get("/{department_id}/courses")
async def get_department_courses(department_id: int, request: Request):
    """Get courses linked to a department"""
    logger.info(f"📚 Getting courses for department: {department_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/departments/{department_id}/courses",
        method="GET",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Failed to get courses"))
    
    logger.info(f"✅ Courses retrieved for department: {department_id}")
    return result


@router.post("/{department_id}/courses/{course_id}")
async def link_course_to_department(
    department_id: int,
    course_id: int,
    link_data: CourseDepartmentLink = None,
    request: Request = None
):
    """Link a course to a department (Admin only)"""
    logger.info(f"🔗 Linking course {course_id} to department {department_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    json_data = {"is_mandatory": link_data.is_mandatory} if link_data else {"is_mandatory": True}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/departments/{department_id}/courses/{course_id}",
        method="POST",
        json_data=json_data,
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Link failed"))
    
    logger.info(f"✅ Course {course_id} linked to department {department_id}")
    return result


@router.delete("/{department_id}/courses/{course_id}")
async def unlink_course_from_department(
    department_id: int,
    course_id: int,
    request: Request
):
    """Unlink a course from a department (Admin only)"""
    logger.info(f"🔌 Unlinking course {course_id} from department {department_id}")
    
    headers = {"Authorization": request.headers.get("Authorization", "")}
    
    result, status_code = await service_client.proxy_request(
        service_url=settings.COURSE_PROCESSOR_URL,
        endpoint=f"/departments/{department_id}/courses/{course_id}",
        method="DELETE",
        headers=headers
    )
    
    if status_code >= 400:
        raise HTTPException(status_code=status_code, detail=result.get("detail", "Unlink failed"))
    
    logger.info(f"✅ Course {course_id} unlinked from department {department_id}")
    return result


