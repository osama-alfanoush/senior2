"""
User Repository
Database operations for User model
"""
from sqlalchemy.orm import Session
from typing import Optional, List
import logging

from models.user import User, UserRole, ProfessorCourse
from schemas.user import StudentCreate, ProfessorCreate, AdminCreate
from utils.security import hash_password

logger = logging.getLogger(__name__)


class UserRepository:
    """Repository for user database operations"""
    
    def __init__(self, db: Session):
        self.db = db
    
    def get_by_id(self, user_id: int) -> Optional[User]:
        """Get user by ID"""
        try:
            return self.db.query(User).filter(User.id == user_id).first()
        except Exception as e:
            logger.error(f"❌ Failed to get user by ID: {e}")
            return None
    
    def get_by_spu_id(self, spu_id: str) -> Optional[User]:
        """Get user by SPU ID"""
        try:
            return self.db.query(User).filter(User.spu_id == spu_id).first()
        except Exception as e:
            logger.error(f"❌ Failed to get user by SPU ID: {e}")
            return None
    
    def get_by_email(self, email: str) -> Optional[User]:
        """Get user by email"""
        try:
            return self.db.query(User).filter(User.email == email).first()
        except Exception as e:
            logger.error(f"❌ Failed to get user by email: {e}")
            return None
    
    def create_student(self, student_data: StudentCreate) -> User:
        """Create a new student"""
        try:
            # Check duplicates
            if self.get_by_spu_id(student_data.spu_id):
                raise ValueError(f"Student with SPU ID {student_data.spu_id} already exists")
            
            if self.get_by_email(student_data.email):
                raise ValueError(f"Email {student_data.email} already exists")
            
            # Extract college code and enrollment year from SPU ID
            college_code = int(student_data.spu_id[0])
            enrollment_year = int(student_data.spu_id[1:3])
            
            user = User(
                spu_id=student_data.spu_id,
                email=student_data.email,
                password_hash=hash_password(student_data.password),
                first_name=student_data.first_name,
                last_name=student_data.last_name,
                role=UserRole.student.value,
                department_id=student_data.department_id,
                college_code=college_code,
                enrollment_year=enrollment_year,
                is_active=True
            )
            
            self.db.add(user)
            self.db.commit()
            self.db.refresh(user)
            
            logger.info(f"✅ Created student: {user.spu_id}")
            return user
            
        except ValueError:
            self.db.rollback()
            raise
        except Exception as e:
            self.db.rollback()
            logger.error(f"❌ Failed to create student: {e}")
            raise
    
    def create_professor(self, professor_data: ProfessorCreate) -> User:
        """Create a new professor"""
        try:
            # Check duplicate email
            if self.get_by_email(professor_data.email):
                raise ValueError(f"Email {professor_data.email} already exists")
            
            user = User(
                spu_id=None,  # Professors don't have SPU ID
                email=professor_data.email,
                password_hash=hash_password(professor_data.password),
                first_name=professor_data.first_name,
                last_name=professor_data.last_name,
                role=UserRole.professor.value,
                is_active=True
            )
            
            self.db.add(user)
            self.db.commit()
            self.db.refresh(user)
            
            logger.info(f"✅ Created professor: {user.email}")
            return user
            
        except ValueError:
            self.db.rollback()
            raise
        except Exception as e:
            self.db.rollback()
            logger.error(f"❌ Failed to create professor: {e}")
            raise
    
    def create_admin(self, admin_data: AdminCreate) -> User:
        """Create a new admin"""
        try:
            # Check duplicate email
            if self.get_by_email(admin_data.email):
                raise ValueError(f"Email {admin_data.email} already exists")
            
            user = User(
                spu_id=None,  # Admins don't have SPU ID
                email=admin_data.email,
                password_hash=hash_password(admin_data.password),
                first_name=admin_data.first_name,
                last_name=admin_data.last_name,
                role=UserRole.admin.value,
                is_active=True
            )
            
            self.db.add(user)
            self.db.commit()
            self.db.refresh(user)
            
            logger.info(f"✅ Created admin: {user.email}")
            return user
            
        except ValueError:
            self.db.rollback()
            raise
        except Exception as e:
            self.db.rollback()
            logger.error(f"❌ Failed to create admin: {e}")
            raise
    
    def get_all_users(self) -> List[User]:
        """Get all users"""
        try:
            return self.db.query(User).order_by(User.created_at.desc()).all()
        except Exception as e:
            logger.error(f"❌ Failed to get users: {e}")
            return []
    
    def delete_user(self, user_id: int) -> bool:
        """Delete a user"""
        try:
            user = self.db.query(User).filter(User.id == user_id).first()
            if not user:
                raise ValueError(f"User with ID {user_id} not found")
            
            # Delete professor course assignments if professor
            if user.role == UserRole.professor.value:
                self.db.query(ProfessorCourse).filter(
                    ProfessorCourse.professor_id == user_id
                ).delete()
            
            self.db.delete(user)
            self.db.commit()
            
            logger.info(f"✅ Deleted user: {user_id}")
            return True
            
        except ValueError:
            self.db.rollback()
            raise
        except Exception as e:
            self.db.rollback()
            logger.error(f"❌ Failed to delete user: {e}")
            raise
    
    def get_all_professors(self) -> List[User]:
        """Get all professors"""
        try:
            return self.db.query(User).filter(User.role == UserRole.professor.value).all()
        except Exception as e:
            logger.error(f"❌ Failed to get professors: {e}")
            return []
    
    def get_professor_courses(self, professor_id: int) -> List[int]:
        """Get course IDs assigned to a professor"""
        try:
            assignments = self.db.query(ProfessorCourse).filter(
                ProfessorCourse.professor_id == professor_id
            ).all()
            return [a.course_id for a in assignments]
        except Exception as e:
            logger.error(f"❌ Failed to get professor courses: {e}")
            return []
    
    def assign_professor_to_course(self, professor_id: int, course_id: int, assigned_by: int) -> ProfessorCourse:
        """Assign professor to course"""
        try:
            # Check if already assigned
            existing = self.db.query(ProfessorCourse).filter(
                ProfessorCourse.professor_id == professor_id,
                ProfessorCourse.course_id == course_id
            ).first()
            
            if existing:
                raise ValueError(f"Professor already assigned to this course")
            
            assignment = ProfessorCourse(
                professor_id=professor_id,
                course_id=course_id,
                assigned_by=assigned_by
            )
            
            self.db.add(assignment)
            self.db.commit()
            self.db.refresh(assignment)
            
            logger.info(f"✅ Assigned professor {professor_id} to course {course_id}")
            return assignment
            
        except ValueError:
            self.db.rollback()
            raise
        except Exception as e:
            self.db.rollback()
            logger.error(f"❌ Failed to assign professor: {e}")
            raise
    
    def unassign_professor_from_course(self, professor_id: int, course_id: int) -> bool:
        """Unassign professor from course"""
        try:
            assignment = self.db.query(ProfessorCourse).filter(
                ProfessorCourse.professor_id == professor_id,
                ProfessorCourse.course_id == course_id
            ).first()
            
            if not assignment:
                raise ValueError(f"Professor not assigned to this course")
            
            self.db.delete(assignment)
            self.db.commit()
            
            logger.info(f"✅ Unassigned professor {professor_id} from course {course_id}")
            return True
            
        except ValueError:
            self.db.rollback()
            raise
        except Exception as e:
            self.db.rollback()
            logger.error(f"❌ Failed to unassign professor: {e}")
            raise
    
    def is_professor_assigned_to_course(self, professor_id: int, course_id: int) -> bool:
        """Check if professor is assigned to course"""
        try:
            assignment = self.db.query(ProfessorCourse).filter(
                ProfessorCourse.professor_id == professor_id,
                ProfessorCourse.course_id == course_id
            ).first()
            return assignment is not None
        except Exception as e:
            logger.error(f"❌ Failed to check professor assignment: {e}")
            return False
