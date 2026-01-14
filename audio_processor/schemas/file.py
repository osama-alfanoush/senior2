"""
Pydantic schemas for File (Audio/PDF)
Defines request and response models for File API
"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel


class FileBase(BaseModel):
    course_id: int
    filename: str
    file_type: str  # 'audio' or 'pdf'
    file_size: int
    minio_path: str
    uploaded_by: Optional[int] = None


class FileCreate(FileBase):
    pass


class FileUpdate(BaseModel):
    filename: Optional[str] = None
    file_size: Optional[int] = None


class FileResponse(FileBase):
    id: int
    upload_date: datetime
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# Backward compatibility - Audio schemas
class AudioBase(BaseModel):
    file_id: str
    course_id: int
    duration: int
    sample_rate: Optional[int] = None
    channels: Optional[int] = 1


class AudioCreate(AudioBase):
    pass


class AudioResponse(AudioBase):
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
