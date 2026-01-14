"""
Dependencies package
"""
from dependencies.auth import (
    get_current_user,
    get_current_active_user,
    require_role,
    require_admin,
    require_professor,
    require_student,
    require_professor_course_access
)

__all__ = [
    "get_current_user",
    "get_current_active_user",
    "require_role",
    "require_admin",
    "require_professor",
    "require_student",
    "require_professor_course_access"
]
