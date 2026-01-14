"""
Department Routes
API endpoints for department management
"""
from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from typing import List
import logging

from database.connection import get_db
from models.course import Department, CourseDepartment, Course
from schemas.course import (
    DepartmentCreate, DepartmentUpdate, DepartmentResponse, 
    DepartmentListResponse, CourseDepartmentRequest, CourseDepartmentResponse
)
from dependencies.auth import get_current_user, require_admin, CurrentUser

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/departments", tags=["Departments"])


# ==================== Department CRUD ====================

@router.get("/", response_model=DepartmentListResponse)
def list_departments(
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(100, ge=1, le=500, description="Maximum records to return"),
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get all departments"""
    departments = db.query(Department).offset(skip).limit(limit).all()
    total = db.query(Department).count()
    
    return DepartmentListResponse(
        departments=[DepartmentResponse(
            id=d.id,
            name=d.name,
            code=d.code,
            description=d.description,
            created_at=d.created_at,
            updated_at=d.updated_at
        ) for d in departments],
        total=total
    )


@router.get("/{department_id}", response_model=DepartmentResponse)
def get_department(
    department_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get department by ID"""
    department = db.query(Department).filter(Department.id == department_id).first()
    if not department:
        raise HTTPException(status_code=404, detail="Department not found")
    
    return DepartmentResponse(
        id=department.id,
        name=department.name,
        code=department.code,
        description=department.description,
        created_at=department.created_at,
        updated_at=department.updated_at
    )


@router.post("/", response_model=DepartmentResponse, status_code=status.HTTP_201_CREATED)
def create_department(
    department_data: DepartmentCreate,
    current_user: CurrentUser = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """Create a new department (Admin only)"""
    try:
        department = Department(
            name=department_data.name,
            code=department_data.code,
            description=department_data.description
        )
        
        db.add(department)
        db.commit()
        db.refresh(department)
        
        logger.info(f"✅ Department created: {department.code} by {current_user.email}")
        
        return DepartmentResponse(
            id=department.id,
            name=department.name,
            code=department.code,
            description=department.description,
            created_at=department.created_at,
            updated_at=department.updated_at
        )
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Department with code '{department_data.code}' already exists"
        )
    except Exception as e:
        db.rollback()
        logger.error(f"❌ Failed to create department: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create department"
        )


@router.put("/{department_id}", response_model=DepartmentResponse)
def update_department(
    department_id: int,
    department_data: DepartmentUpdate,
    current_user: CurrentUser = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """Update a department (Admin only)"""
    department = db.query(Department).filter(Department.id == department_id).first()
    if not department:
        raise HTTPException(status_code=404, detail="Department not found")
    
    try:
        if department_data.name is not None:
            department.name = department_data.name
        if department_data.code is not None:
            department.code = department_data.code
        if department_data.description is not None:
            department.description = department_data.description
        
        db.commit()
        db.refresh(department)
        
        logger.info(f"✅ Department updated: {department.code} by {current_user.email}")
        
        return DepartmentResponse(
            id=department.id,
            name=department.name,
            code=department.code,
            description=department.description,
            created_at=department.created_at,
            updated_at=department.updated_at
        )
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Department with code '{department_data.code}' already exists"
        )
    except Exception as e:
        db.rollback()
        logger.error(f"❌ Failed to update department: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update department"
        )


@router.delete("/{department_id}")
def delete_department(
    department_id: int,
    current_user: CurrentUser = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """Delete a department (Admin only)"""
    department = db.query(Department).filter(Department.id == department_id).first()
    if not department:
        raise HTTPException(status_code=404, detail="Department not found")
    
    try:
        db.delete(department)
        db.commit()
        
        logger.info(f"✅ Department deleted: {department.code} by {current_user.email}")
        
        return {"message": "Department deleted successfully"}
    except Exception as e:
        db.rollback()
        logger.error(f"❌ Failed to delete department: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete department"
        )


# ==================== Course-Department Association ====================

@router.post("/{department_id}/courses/{course_id}", response_model=CourseDepartmentResponse)
def link_course_to_department(
    department_id: int,
    course_id: int,
    request: CourseDepartmentRequest = None,
    current_user: CurrentUser = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """Link a course to a department (Admin only)"""
    # Verify department exists
    department = db.query(Department).filter(Department.id == department_id).first()
    if not department:
        raise HTTPException(status_code=404, detail="Department not found")
    
    # Verify course exists
    course = db.query(Course).filter(Course.id == course_id).first()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    
    # Check if already linked
    existing = db.query(CourseDepartment).filter(
        CourseDepartment.course_id == course_id,
        CourseDepartment.department_id == department_id
    ).first()
    
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Course is already linked to this department"
        )
    
    try:
        is_mandatory = request.is_mandatory if request else True
        
        link = CourseDepartment(
            course_id=course_id,
            department_id=department_id,
            is_mandatory=is_mandatory
        )
        
        db.add(link)
        db.commit()
        db.refresh(link)
        
        logger.info(f"✅ Course {course_id} linked to department {department_id}")
        
        return CourseDepartmentResponse(
            id=link.id,
            course_id=link.course_id,
            department_id=link.department_id,
            is_mandatory=link.is_mandatory,
            department=DepartmentResponse(
                id=department.id,
                name=department.name,
                code=department.code,
                description=department.description,
                created_at=department.created_at,
                updated_at=department.updated_at
            )
        )
    except Exception as e:
        db.rollback()
        logger.error(f"❌ Failed to link course to department: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to link course to department"
        )


@router.delete("/{department_id}/courses/{course_id}")
def unlink_course_from_department(
    department_id: int,
    course_id: int,
    current_user: CurrentUser = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """Unlink a course from a department (Admin only)"""
    link = db.query(CourseDepartment).filter(
        CourseDepartment.course_id == course_id,
        CourseDepartment.department_id == department_id
    ).first()
    
    if not link:
        raise HTTPException(
            status_code=404,
            detail="Course is not linked to this department"
        )
    
    try:
        db.delete(link)
        db.commit()
        
        logger.info(f"✅ Course {course_id} unlinked from department {department_id}")
        
        return {"message": "Course unlinked from department successfully"}
    except Exception as e:
        db.rollback()
        logger.error(f"❌ Failed to unlink course from department: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to unlink course from department"
        )


@router.get("/{department_id}/courses")
def get_department_courses(
    department_id: int,
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get all courses linked to a department"""
    department = db.query(Department).filter(Department.id == department_id).first()
    if not department:
        raise HTTPException(status_code=404, detail="Department not found")
    
    links = db.query(CourseDepartment).filter(
        CourseDepartment.department_id == department_id
    ).all()
    
    courses = []
    for link in links:
        course = db.query(Course).filter(Course.id == link.course_id).first()
        if course:
            courses.append({
                "id": course.id,
                "course_code": course.course_code,
                "name": course.name,
                "year": course.year,
                "is_mandatory": link.is_mandatory
            })
    
    return {
        "department_id": department_id,
        "department_name": department.name,
        "courses": courses
    }


