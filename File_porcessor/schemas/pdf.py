"""
Pydantic schemas for PDF operations
"""
from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel


# File schemas (for PDF files)
class PDFFileBase(BaseModel):
    course_id: int
    filename: str
    file_size: int
    minio_path: str
    uploaded_by: Optional[int] = None


class PDFFileCreate(PDFFileBase):
    pass


class PDFFileResponse(PDFFileBase):
    id: int
    file_type: str = 'pdf'
    upload_date: datetime
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# PDF Metadata schemas
class PDFMetadataBase(BaseModel):
    file_id: int
    page_count: Optional[int] = None
    extraction_method: Optional[str] = None
    extraction_quality: Optional[str] = None
    has_images: bool = False
    has_tables: bool = False
    language: str = 'ar'
    total_chunks: int = 0


class PDFMetadataCreate(PDFMetadataBase):
    pass


class PDFMetadataUpdate(BaseModel):
    page_count: Optional[int] = None
    extraction_quality: Optional[str] = None
    total_chunks: Optional[int] = None


class PDFMetadataResponse(PDFMetadataBase):
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# PDF Chunk schemas
class PDFChunkBase(BaseModel):
    file_id: int
    course_id: int
    chunk_text: str
    chunk_index: int
    page_number: Optional[int] = None
    milvus_vector_id: Optional[str] = None
    embedding_generated: bool = False


class PDFChunkCreate(PDFChunkBase):
    pass


class PDFChunkResponse(PDFChunkBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


# Complete PDF with chunks
class PDFWithChunks(PDFFileResponse):
    metadata: Optional[PDFMetadataResponse] = None
    chunks: List[PDFChunkResponse] = []

    class Config:
        from_attributes = True


# Extraction result
class PDFExtractionResult(BaseModel):
    file_id: int
    course_id: int
    filename: str
    page_count: int
    total_chunks: int
    extraction_method: str
    extraction_quality: str
    processing_time: float
    metadata_id: int
