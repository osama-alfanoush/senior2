"""
Pydantic schemas for Transcription
Defines request and response models for Transcription API
"""
from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel


class TranscriptionBase(BaseModel):
    audio_file_id: int
    course_id: int
    transcript_text: str
    language: str = "ar"
    duration: Optional[int] = None


class TranscriptionCreate(TranscriptionBase):
    pass


class TranscriptionUpdate(BaseModel):
    transcript_text: Optional[str] = None
    language: Optional[str] = None
    duration: Optional[int] = None


class TranscriptionResponse(TranscriptionBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


# Transcription Chunk schemas
class TranscriptionChunkBase(BaseModel):
    transcription_id: int
    course_id: int
    chunk_text: str
    chunk_index: int
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    milvus_vector_id: Optional[str] = None
    embedding_generated: bool = False


class TranscriptionChunkCreate(TranscriptionChunkBase):
    pass


class TranscriptionChunkResponse(TranscriptionChunkBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


# Complete transcription with chunks
class TranscriptionWithChunks(TranscriptionResponse):
    chunks: List[TranscriptionChunkResponse] = []

    class Config:
        from_attributes = True
