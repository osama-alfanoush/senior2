"""
PDF Models - Updated for unified database with spatial image-text linking
Maps to 'files' and 'pdf_chunks' tables
Version: 2.0.0 - Added bounding boxes and spatial associations
"""
from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, BigInteger, Float, ARRAY
from sqlalchemy.dialects.postgresql import JSONB
from database.connection import Base
from datetime import datetime



class PDFChunk(Base):
    """PDF text chunks for RAG with spatial image linking"""
    __tablename__ = "pdf_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    file_id = Column(Integer, nullable=False, index=True)  # ✅ Removed ForeignKey
    course_id = Column(Integer, nullable=False, index=True)  # ✅ Removed ForeignKey
    chunk_text = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    page_number = Column(Integer, nullable=True)
    
    # ✨ NEW: Spatial information for image-text linking
    bbox = Column(JSONB, nullable=True)  # {"x0": float, "y0": float, "x1": float, "y1": float, "page": int}
    
    # ✨ NEW: Image associations
    associated_image_ids = Column(ARRAY(Integer), nullable=True, default=[])  # List of pdf_images.id
    has_nearby_images = Column(Boolean, default=False, index=True)  # Quick filter
    image_association_metadata = Column(JSONB, nullable=True, default={})  # {"image_id": {"distance": float, "confidence": float, "type": str}}
    
    # Vector embedding
    milvus_vector_id = Column(String(100), nullable=True)
    embedding_generated = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        img_count = len(self.associated_image_ids) if self.associated_image_ids else 0
        return f"<PDFChunk(id={self.id}, file_id={self.file_id}, page={self.page_number}, images={img_count})>"



class PDFMetadata(Base):
    """Extended metadata for PDF files"""
    __tablename__ = "pdf_metadata"
    
    id = Column(Integer, primary_key=True, index=True)
    file_id = Column(Integer, nullable=False, unique=True, index=True)  # ✅ Removed ForeignKey
    page_count = Column(Integer, nullable=True)
    extraction_method = Column(String(50), nullable=True)
    extraction_quality = Column(String(20), nullable=True)  # 'high', 'medium', 'low'
    has_images = Column(Boolean, default=False)
    has_tables = Column(Boolean, default=False)
    language = Column(String(10), default='ar')
    total_chunks = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self):
        return f"<PDFMetadata(id={self.id}, file_id={self.file_id}, pages={self.page_count})>"



class PDFImage(Base):
    """PDF images - full pages and extracted figures with spatial chunk linking"""
    __tablename__ = "pdf_images"
    
    id = Column(Integer, primary_key=True, index=True)
    file_id = Column(Integer, nullable=False, index=True)
    course_id = Column(Integer, nullable=False, index=True)
    
    # Basic Info
    page_number = Column(Integer, nullable=False)
    image_index = Column(Integer, nullable=False)  # 0 for full page, 1+ for extracted figures
    image_type = Column(String(50), nullable=False)  # 'full_page', 'extracted_figure'
    
    # Storage
    minio_path = Column(String(500), nullable=False)
    file_size = Column(Integer, nullable=True)  # bytes
    image_width = Column(Integer, nullable=True)
    image_height = Column(Integer, nullable=True)
    
    # ✨ NEW: Spatial information for chunk linking
    bbox = Column(JSONB, nullable=True)  # {"x0": float, "y0": float, "x1": float, "y1": float, "page": int}
    
    # ✨ NEW: Chunk associations
    associated_chunk_ids = Column(ARRAY(Integer), nullable=True, default=[])  # List of pdf_chunks.id (ordered by relevance)
    primary_chunk_id = Column(Integer, nullable=True, index=True)  # Most relevant chunk
    association_confidence = Column(Float, nullable=True, default=0.0)  # Confidence score 0.0-1.0
    
    # Context & Metadata
    figure_label = Column(String(100), nullable=True)  # "شكل 1", "Figure 2"
    caption = Column(Text, nullable=True)  # Description
    surrounding_text = Column(Text, nullable=True)  # Surrounding text
    detected_type = Column(String(50), nullable=True)  # 'diagram', 'chart', 'photo', etc.
    
    # Embeddings Status
    colpali_embedding_generated = Column(Boolean, default=False)
    siglip_embedding_generated = Column(Boolean, default=False)
    text_embedding_generated = Column(Boolean, default=False)  # For caption embeddings
    
    # Milvus IDs
    milvus_id_colpali = Column(String(100), nullable=True)
    milvus_id_siglip = Column(String(100), nullable=True)
    milvus_id_text = Column(String(100), nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self):
        chunk_count = len(self.associated_chunk_ids) if self.associated_chunk_ids else 0
        return f"<PDFImage(id={self.id}, file_id={self.file_id}, page={self.page_number}, type={self.image_type}, chunks={chunk_count})>"
