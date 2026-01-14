"""
Course Repository
Data access layer for course management
"""
from typing import List, Optional
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
import logging

from models.course import Course, CourseFile, FileType
from schemas.course import CourseCreate, CourseUpdate

logger = logging.getLogger(__name__)


class CourseRepository:
    """Repository for course database operations"""
    
    def __init__(self, db: Session):
        self.db = db
    
    def create_course(self, course_data: CourseCreate) -> Course:
        """Create a new course"""
        try:
            # Generate bucket and partition names
            bucket_name = f"course-{course_data.course_code.lower()}"
            partition_name = f"course_{course_data.course_code.lower().replace('.', '_')}"
            
            course = Course(
                course_code=course_data.course_code,
                name=course_data.name,
                year=course_data.year,
                description=course_data.description,
                is_shared=course_data.is_shared,
                minio_bucket=bucket_name,
                milvus_partition=partition_name
            )
            
            self.db.add(course)
            self.db.commit()
            self.db.refresh(course)
            
            return course
        except IntegrityError as e:
            self.db.rollback()
            raise ValueError(f"Course with code {course_data.course_code} already exists")
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to create course: {e}")
            raise
    
    def get_course_by_id(self, course_id: int) -> Optional[Course]:
        """Get course by ID"""
        return self.db.query(Course).filter(Course.id == course_id).first()
    
    def get_course_by_code(self, course_code: str) -> Optional[Course]:
        """Get course by course code"""
        return self.db.query(Course).filter(Course.course_code == course_code).first()
    
    def list_courses(self, skip: int = 0, limit: int = 100) -> List[Course]:
        """List all courses with pagination"""
        return self.db.query(Course).offset(skip).limit(limit).all()
    
    def update_course(self, course_id: int, course_data: CourseUpdate) -> Optional[Course]:
        """Update course"""
        course = self.get_course_by_id(course_id)
        
        if not course:
            return None
        
        try:
            update_data = course_data.model_dump(exclude_unset=True)
            
            for field, value in update_data.items():
                setattr(course, field, value)
            
            self.db.commit()
            self.db.refresh(course)
            
            return course
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to update course: {e}")
            raise
    
    def delete_course(self, course_id: int) -> bool:
        """Delete course"""
        course = self.get_course_by_id(course_id)
        
        if not course:
            return False
        
        try:
            self.db.delete(course)
            self.db.commit()
            return True
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to delete course: {e}")
            raise
    
    def link_file_to_course(self, course_id: int, file_id: str, file_type: str) -> bool:
        """Link a file to a course"""
        course = self.get_course_by_id(course_id)
        
        if not course:
            raise ValueError(f"Course {course_id} not found")
        
        try:
            # Check if file is already linked
            existing = self.db.query(CourseFile).filter(
                CourseFile.course_id == course_id,
                CourseFile.file_id == file_id
            ).first()
            
            if existing:
                logger.warning(f"File {file_id} already linked to course {course_id}")
                return True
            
            # Create new link
            course_file = CourseFile(
                course_id=course_id,
                file_id=file_id,
                file_type=FileType(file_type)
            )
            
            self.db.add(course_file)
            self.db.commit()
            
            return True
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to link file to course: {e}")
            raise
    
    def unlink_file_from_course(self, course_id: int, file_id: str) -> bool:
        """Unlink a file from a course"""
        try:
            course_file = self.db.query(CourseFile).filter(
                CourseFile.course_id == course_id,
                CourseFile.file_id == file_id
            ).first()
            
            if not course_file:
                return False
            
            self.db.delete(course_file)
            self.db.commit()
            
            return True
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to unlink file from course: {e}")
            raise
    
    def get_course_files(self, course_id: int) -> List[CourseFile]:
        """Get all files linked to a course"""
        return self.db.query(CourseFile).filter(
            CourseFile.course_id == course_id
        ).all()
    
    def get_file_courses(self, file_id: str) -> List[Course]:
        """Get all courses that a file is linked to"""
        course_files = self.db.query(CourseFile).filter(
            CourseFile.file_id == file_id
        ).all()
        
        course_ids = [cf.course_id for cf in course_files]
        
        return self.db.query(Course).filter(Course.id.in_(course_ids)).all()
