"""
Pydantic schemas for VAD Result
Defines request and response models for VAD Result API
"""
from datetime import datetime
from typing import Optional, Dict, Any
from pydantic import BaseModel


class VadResultBase(BaseModel):
    audio_id: int
    segments: Optional[Dict[str, Any]] = None


class VadResultCreate(VadResultBase):
    pass


class VadResultUpdate(BaseModel):
    segments: Optional[Dict[str, Any]] = None


class VadResultResponse(VadResultBase):
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
