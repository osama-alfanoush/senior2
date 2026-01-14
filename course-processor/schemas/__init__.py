"""
Schemas package
"""
from schemas.course import (
    CourseCreate,
    CourseUpdate,
    CourseResponse,
    CourseListResponse,
    CourseFileLinkRequest,
    CourseFileResponse,
    CourseWithFilesResponse,
    CourseStatsResponse,
    FileTypeEnum
)

__all__ = [
    "CourseCreate",
    "CourseUpdate",
    "CourseResponse",
    "CourseListResponse",
    "CourseFileLinkRequest",
    "CourseFileResponse",
    "CourseWithFilesResponse",
    "CourseStatsResponse",
    "FileTypeEnum"
]
