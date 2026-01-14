"""
Pydantic schemas for Course Processor
Request/Response models - Aligned with unified schema
"""
from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import Optional, List
from datetime import datetime
from enum import Enum


class FileTypeEnum(str, Enum):
    """File type enumeration"""
    PDF = "pdf"
    AUDIO = "audio"


# ==================== Course Schemas ====================

class CourseBase(BaseModel):
    """Base course schema"""
    course_code: str = Field(..., min_length=1, max_length=20, description="Unique course code")
    name: str = Field(..., min_length=1, max_length=255, description="Course name")
    year: int = Field(..., ge=1, le=5, description="Academic year level (1-5)")
    description: Optional[str] = Field(None, description="Course description")
    is_shared: bool = Field(False, description="Is course shared across departments")


class CourseCreate(CourseBase):
    """Schema for creating a new course"""
    pass


class CourseUpdate(BaseModel):
    """Schema for updating a course"""
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    year: Optional[int] = Field(None, ge=1, le=5)
    description: Optional[str] = None
    is_shared: Optional[bool] = None


class CourseResponse(CourseBase):
    """Schema for course response"""
    id: int
    minio_bucket: str
    milvus_partition: str
    created_at: datetime
    updated_at: datetime
    pdf_count: int = 0
    audio_count: int = 0
    total_files: int = 0
    
    model_config = ConfigDict(from_attributes=True)


class CourseListResponse(BaseModel):
    """Schema for course list response"""
    courses: List[CourseResponse]
    total: int
    skip: int
    limit: int


# ==================== Course File Schemas ====================

class CourseFileBase(BaseModel):
    """Base course file schema"""
    file_id: str = Field(..., description="File ID from file processor service")
    file_type: FileTypeEnum = Field(..., description="Type of file (pdf or audio)")


class CourseFileLinkRequest(CourseFileBase):
    """Schema for linking file to course"""
    pass


class CourseFileResponse(CourseFileBase):
    """Schema for course file response"""
    id: int
    course_id: int
    linked_at: datetime
    
    model_config = ConfigDict(from_attributes=True)


class CourseWithFilesResponse(CourseResponse):
    """Schema for course with files"""
    files: List[CourseFileResponse] = []
    
    model_config = ConfigDict(from_attributes=True)


# ==================== Statistics Schemas ====================

class CourseStatsResponse(BaseModel):
    """Schema for course statistics"""
    total_courses: int
    total_pdfs: int
    total_audios: int
    total_files: int
    courses_with_files: int
    courses_without_files: int


# ==================== Department Schemas ====================

class DepartmentBase(BaseModel):
    """Base department schema"""
    name: str = Field(..., min_length=1, max_length=255, description="Department name")
    code: str = Field(..., min_length=1, max_length=50, description="Unique department code")
    description: Optional[str] = Field(None, description="Department description")


class DepartmentCreate(DepartmentBase):
    """Schema for creating a new department"""
    pass


class DepartmentUpdate(BaseModel):
    """Schema for updating a department"""
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    code: Optional[str] = Field(None, min_length=1, max_length=50)
    description: Optional[str] = None


class DepartmentResponse(DepartmentBase):
    """Schema for department response"""
    id: int
    created_at: datetime
    updated_at: datetime
    
    model_config = ConfigDict(from_attributes=True)


class DepartmentListResponse(BaseModel):
    """Schema for department list response"""
    departments: List[DepartmentResponse]
    total: int


# ==================== Course-Department Schemas ====================

class CourseDepartmentRequest(BaseModel):
    """Schema for linking course to department"""
    department_id: int = Field(..., description="Department ID to link")
    is_mandatory: bool = Field(True, description="Is this course mandatory for the department")


class CourseDepartmentResponse(BaseModel):
    """Schema for course-department response"""
    id: int
    course_id: int
    department_id: int
    is_mandatory: bool
    department: Optional[DepartmentResponse] = None
    
    model_config = ConfigDict(from_attributes=True)
