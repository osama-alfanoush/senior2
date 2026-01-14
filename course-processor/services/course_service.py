"""
Course Service
Business logic for course management
"""
import logging
from typing import List, Optional, Dict
from sqlalchemy.orm import Session

from repositories.course_repository import CourseRepository
from schemas.course import CourseCreate, CourseUpdate
from models.course import Course, CourseFile

logger = logging.getLogger(__name__)


class CourseManagementError(Exception):
    """Custom exception for course management errors"""
    pass


class CourseService:
    """Service for course management operations"""
    
    def __init__(self, db: Session):
        self.db = db
        self.repository = CourseRepository(db)

    def create_course(self, course_data: CourseCreate) -> Course:
        """
        Create a new course
        
        Args:
            course_data: Course creation data
            
        Returns:
            Created course
            
        Raises:
            CourseManagementError: If course creation fails
        """
        try:
            course = self.repository.create_course(course_data)
            logger.info(f"✅ Created course: {course.name} with ID: {course.id}")
            return course
        except ValueError as e:
            logger.error(f"❌ Course already exists: {e}")
            raise CourseManagementError(f"Course creation failed: {str(e)}")
        except Exception as e:
            logger.error(f"❌ Failed to create course: {e}")
            raise CourseManagementError(f"Course creation failed: {str(e)}")

    def list_courses(self, skip: int = 0, limit: int = 100) -> List[Course]:
        """
        List all courses with pagination
        
        Args:
            skip: Number of records to skip
            limit: Maximum number of records to return
            
        Returns:
            List of courses
        """
        try:
            courses = self.repository.list_courses(skip=skip, limit=limit)
            logger.info(f"📚 Found {len(courses)} courses")
            return courses
        except Exception as e:
            logger.error(f"❌ Failed to list courses: {e}")
            return []

    def get_course(self, course_id: int) -> Optional[Course]:
        """
        Get course by ID
        
        Args:
            course_id: Course ID
            
        Returns:
            Course if found, None otherwise
        """
        try:
            course = self.repository.get_course_by_id(course_id)
            if not course:
                logger.warning(f"⚠️ Course {course_id} not found")
            return course
        except Exception as e:
            logger.error(f"❌ Failed to get course: {e}")
            return None

    def get_course_details(self, course_id: int) -> Optional[Dict]:
        """
        Get detailed course information including files
        
        Args:
            course_id: Course ID
            
        Returns:
            Course details dictionary or None
        """
        try:
            course = self.repository.get_course_by_id(course_id)
            if not course:
                logger.warning(f"⚠️ Course {course_id} not found")
                return None
            
            pdf_files = [f.file_id for f in course.files if f.file_type.value == "pdf"]
            audio_files = [f.file_id for f in course.files if f.file_type.value == "audio"]
            
            return {
                "id": course.id,
                "course_code": course.course_code,
                "name": course.name,
                "year": course.year,
                "description": course.description,
                "is_shared": course.is_shared,
                "minio_bucket": course.minio_bucket,
                "milvus_partition": course.milvus_partition,
                "pdf_count": len(pdf_files),
                "audio_count": len(audio_files),
                "total_files": len(course.files),
                "pdf_files": pdf_files,
                "audio_files": audio_files,
                "created_at": course.created_at,
                "updated_at": course.updated_at,
            }
        except Exception as e:
            logger.error(f"❌ Failed to get course details: {e}")
            return None

    def update_course(self, course_id: int, course_data: CourseUpdate) -> Optional[Course]:
        """
        Update course
        
        Args:
            course_id: Course ID
            course_data: Update data
            
        Returns:
            Updated course if found, None otherwise
        """
        try:
            course = self.repository.update_course(course_id, course_data)
            if course:
                logger.info(f"✅ Updated course: {course_id}")
            return course
        except ValueError as e:
            logger.error(f"❌ Update failed: {e}")
            raise CourseManagementError(str(e))
        except Exception as e:
            logger.error(f"❌ Failed to update course: {e}")
            raise CourseManagementError(f"Update failed: {str(e)}")

    def delete_course(self, course_id: int) -> bool:
        """
        Delete course
        
        Args:
            course_id: Course ID
            
        Returns:
            True if deleted, False if not found
        """
        try:
            success = self.repository.delete_course(course_id)
            if success:
                logger.info(f"✅ Deleted course: {course_id}")
            else:
                logger.warning(f"⚠️ Course {course_id} not found")
            return success
        except Exception as e:
            logger.error(f"❌ Failed to delete course: {e}")
            return False

    def link_file(self, course_id: int, file_id: str, file_type: str) -> bool:
        """
        Link file to course
        
        Args:
            course_id: Course ID
            file_id: File ID
            file_type: File type ('pdf' or 'audio')
            
        Returns:
            True if linked successfully
            
        Raises:
            CourseManagementError: If linking fails
        """
        try:
            if file_type not in ["pdf", "audio"]:
                raise ValueError(f"Invalid file_type: {file_type}")
            
            logger.info(f"🔗 Linking {file_type} {file_id} to course {course_id}")
            success = self.repository.link_file_to_course(course_id, file_id, file_type)
            
            if not success:
                raise CourseManagementError(f"Course {course_id} not found")
            
            logger.info(f"✅ Linked {file_type} file {file_id} to course {course_id}")
            return True
        except ValueError as e:
            logger.error(f"❌ Invalid parameters: {e}")
            raise CourseManagementError(str(e))
        except Exception as e:
            logger.error(f"❌ Failed to link file to course: {e}")
            raise CourseManagementError(f"Failed to link file: {str(e)}")

    def unlink_file(self, course_id: int, file_id: str) -> bool:
        """
        Unlink file from course
        
        Args:
            course_id: Course ID
            file_id: File ID
            
        Returns:
            True if unlinked, False if not found
        """
        try:
            logger.info(f"🔌 Unlinking file {file_id} from course {course_id}")
            success = self.repository.unlink_file_from_course(course_id, file_id)
            
            if success:
                logger.info(f"✅ Unlinked file {file_id} from course {course_id}")
            else:
                logger.warning(f"⚠️ File {file_id} not linked to course {course_id}")
            
            return success
        except Exception as e:
            logger.error(f"❌ Failed to unlink file from course: {e}")
            raise CourseManagementError(f"Failed to unlink file: {str(e)}")

    def get_course_files(self, course_id: int) -> List[CourseFile]:
        """
        Get all files linked to a course
        
        Args:
            course_id: Course ID
            
        Returns:
            List of course files
        """
        try:
            files = self.repository.get_course_files(course_id)
            logger.info(f"📁 Found {len(files)} files for course {course_id}")
            return files
        except Exception as e:
            logger.error(f"❌ Failed to get course files: {e}")
            return []

    def get_statistics(self) -> Dict:
        """
        Get course statistics
        
        Returns:
            Statistics dictionary
        """
        try:
            courses = self.repository.list_courses(skip=0, limit=10000)
            
            total_pdfs = 0
            total_audios = 0
            courses_with_files = 0
            
            for course in courses:
                course_files = self.get_course_files(course.id)
                if course_files:
                    courses_with_files += 1
                
                for file in course_files:
                    if file.file_type.value == "pdf":
                        total_pdfs += 1
                    elif file.file_type.value == "audio":
                        total_audios += 1
            
            stats = {
                "total_courses": len(courses),
                "total_pdfs": total_pdfs,
                "total_audios": total_audios,
                "total_files": total_pdfs + total_audios,
                "courses_with_files": courses_with_files,
                "courses_without_files": len(courses) - courses_with_files
            }
            
            logger.info(f"📊 Statistics: {stats}")
            return stats
        except Exception as e:
            logger.error(f"❌ Failed to get statistics: {e}")
            return {
                "total_courses": 0,
                "total_pdfs": 0,
                "total_audios": 0,
                "total_files": 0,
                "courses_with_files": 0,
                "courses_without_files": 0
            }


# Alias for backward compatibility
CourseManagementService = CourseService


def get_course_service(db: Session) -> CourseService:
    """
    Factory function to get course service
    
    Args:
        db: Database session
        
    Returns:
        CourseService instance
    """
    return CourseService(db)
