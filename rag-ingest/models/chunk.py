from sqlalchemy import Column, Integer, String, Boolean, Text, DateTime
from sqlalchemy.sql import func
from rag_ingest.database.session import Base

class PDFChunk(Base):
    __tablename__ = "pdf_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    course_id = Column(Integer)
    file_id = Column(Integer)
    chunk_text = Column(Text)
    page_number = Column(Integer)
    chunk_index = Column(Integer)
    milvus_vector_id = Column(String)
    embedding_generated = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class TranscriptionChunk(Base):
    __tablename__ = "transcription_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    transcription_id = Column(Integer)
    course_id = Column(Integer)
    chunk_text = Column(Text)
    chunk_index = Column(Integer)
    start_time = Column(Float)
    end_time = Column(Float)
    milvus_vector_id = Column(String)
    embedding_generated = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
