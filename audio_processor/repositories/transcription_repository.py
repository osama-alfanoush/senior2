"""
Transcription Repository
Handles all database operations for transcriptions and chunks
"""
from typing import List, Optional
from sqlalchemy.orm import Session
from models.transcription import Transcription, TranscriptionChunk


class TranscriptionRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(self, transcription: Transcription) -> Transcription:
        """Create a new transcription"""
        self.db.add(transcription)
        self.db.commit()
        self.db.refresh(transcription)
        return transcription

    def get_by_id(self, transcription_id: int) -> Optional[Transcription]:
        """Get transcription by ID"""
        return self.db.query(Transcription).filter(Transcription.id == transcription_id).first()

    def get_by_audio_file_id(self, audio_file_id: int) -> Optional[Transcription]:
        """Get transcription by audio file ID"""
        return self.db.query(Transcription).filter(
            Transcription.audio_file_id == audio_file_id
        ).first()

    def get_by_course_id(self, course_id: int) -> List[Transcription]:
        """Get all transcriptions for a course"""
        return self.db.query(Transcription).filter(
            Transcription.course_id == course_id
        ).all()

    def update(self, transcription: Transcription) -> Transcription:
        """Update transcription"""
        self.db.commit()
        self.db.refresh(transcription)
        return transcription

    def delete(self, transcription: Transcription) -> bool:
        """Delete transcription"""
        self.db.delete(transcription)
        self.db.commit()
        return True


class TranscriptionChunkRepository:
    def __init__(self, db: Session):
        self.db = db

    def create_batch(self, chunks: List[TranscriptionChunk]) -> List[TranscriptionChunk]:
        """Create multiple chunks at once"""
        self.db.add_all(chunks)
        self.db.commit()
        for chunk in chunks:
            self.db.refresh(chunk)
        return chunks

    def get_by_transcription_id(self, transcription_id: int) -> List[TranscriptionChunk]:
        """Get all chunks for a transcription"""
        return self.db.query(TranscriptionChunk).filter(
            TranscriptionChunk.transcription_id == transcription_id
        ).order_by(TranscriptionChunk.chunk_index).all()

    def get_by_course_id(self, course_id: int) -> List[TranscriptionChunk]:
        """Get all chunks for a course"""
        return self.db.query(TranscriptionChunk).filter(
            TranscriptionChunk.course_id == course_id
        ).all()

    def update_vector_id(self, chunk_id: int, vector_id: str) -> TranscriptionChunk:
        """Update chunk with Milvus vector ID"""
        chunk = self.db.query(TranscriptionChunk).filter(
            TranscriptionChunk.id == chunk_id
        ).first()
        if chunk:
            chunk.milvus_vector_id = vector_id
            chunk.embedding_generated = True
            self.db.commit()
            self.db.refresh(chunk)
        return chunk

    def delete_by_transcription_id(self, transcription_id: int) -> bool:
        """Delete all chunks for a transcription"""
        self.db.query(TranscriptionChunk).filter(
            TranscriptionChunk.transcription_id == transcription_id
        ).delete()
        self.db.commit()
        return True
