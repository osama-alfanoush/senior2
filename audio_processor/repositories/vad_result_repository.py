"""
VAD Result Repository
Handles all database operations for VAD results
"""
from typing import List, Optional
from sqlalchemy.orm import Session
from models.vad_result import VadResult


class VadResultRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(self, vad_result: VadResult) -> VadResult:
        """Create a new VAD result"""
        self.db.add(vad_result)
        self.db.commit()
        self.db.refresh(vad_result)
        return vad_result

    def get_by_id(self, vad_result_id: int) -> Optional[VadResult]:
        """Get VAD result by ID"""
        return self.db.query(VadResult).filter(VadResult.id == vad_result_id).first()

    def get_by_audio_id(self, audio_id: int) -> Optional[VadResult]:
        """Get VAD result by audio file ID"""
        return self.db.query(VadResult).filter(VadResult.audio_id == audio_id).first()

    def update(self, vad_result: VadResult) -> VadResult:
        """Update VAD result"""
        self.db.commit()
        self.db.refresh(vad_result)
        return vad_result

    def delete(self, vad_result: VadResult) -> bool:
        """Delete VAD result"""
        self.db.delete(vad_result)
        self.db.commit()
        return True
