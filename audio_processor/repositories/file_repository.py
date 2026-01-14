"""
File Repository
Handles all database operations for files (audio and PDF)
"""
from typing import List, Optional
from sqlalchemy.orm import Session
from models.file import File


class FileRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(self, file: File) -> File:
        """Create a new file record"""
        self.db.add(file)
        self.db.commit()
        self.db.refresh(file)
        return file

    def get_by_id(self, file_id: int) -> Optional[File]:
        """Get file by ID"""
        return self.db.query(File).filter(File.id == file_id).first()

    def get_by_course_id(self, course_id: int, file_type: Optional[str] = None) -> List[File]:
        """Get all files for a course, optionally filtered by type"""
        query = self.db.query(File).filter(File.course_id == course_id)
        if file_type:
            query = query.filter(File.file_type == file_type)
        return query.all()

    def get_audio_files(self, course_id: int) -> List[File]:
        """Get all audio files for a course"""
        return self.get_by_course_id(course_id, file_type='audio')

    def get_all(self, skip: int = 0, limit: int = 100) -> List[File]:
        """Get all files"""
        return self.db.query(File).offset(skip).limit(limit).all()

    def update(self, file: File) -> File:
        """Update file"""
        self.db.commit()
        self.db.refresh(file)
        return file

    def delete(self, file: File) -> bool:
        """Delete file"""
        self.db.delete(file)
        self.db.commit()
        return True


# Backward compatibility alias
AudioRepository = FileRepository
