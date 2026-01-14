from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class IngestRequest(BaseModel):
    course_id: Optional[int] = None
    chunk_type: str = "all"

class IngestStatus(BaseModel):
    course_id: Optional[int]
    pdf_pending: int
    transcription_pending: int
    ready: bool = False

class GlobalStatus(BaseModel):
    pdf: dict
    transcription: dict
    overall_pending: int

class IngestResponse(BaseModel):
    status: str
    course_id: Optional[int]
    chunk_type: str
    message: str = "Ingest started successfully"
