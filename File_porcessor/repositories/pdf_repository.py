"""
PDF Repository - Handles database operations for PDF files and chunks
"""
from typing import List, Optional
from sqlalchemy.orm import Session
from models.pdf import PDFChunk, PDFMetadata, PDFImage
import logging

logger = logging.getLogger(__name__)


class PDFChunkRepository:
    """Repository for PDF chunks"""
    
    def __init__(self, db: Session):
        self.db = db

    def create_batch(self, chunks: List[PDFChunk]) -> List[PDFChunk]:
        """Create multiple chunks at once"""
        self.db.add_all(chunks)
        self.db.commit()
        for chunk in chunks:
            self.db.refresh(chunk)
        return chunks
    
    def get_by_id(self, chunk_id: int) -> Optional[PDFChunk]:
        """Get a single chunk by ID"""
        return self.db.query(PDFChunk).filter(PDFChunk.id == chunk_id).first()
    
    def update(self, chunk: PDFChunk) -> PDFChunk:
        """Update an existing chunk (for spatial linking)"""
        try:
            self.db.add(chunk)
            self.db.commit()
            self.db.refresh(chunk)
            return chunk
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to update chunk {chunk.id}: {e}")
            raise
    
    def update_batch(self, chunks: List[PDFChunk]) -> List[PDFChunk]:
        """Update multiple chunks at once (for spatial linking)"""
        try:
            for chunk in chunks:
                self.db.add(chunk)
            self.db.commit()
            for chunk in chunks:
                self.db.refresh(chunk)
            return chunks
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to update chunks: {e}")
            raise

    def get_by_file_id(self, file_id: int) -> List[PDFChunk]:
        """Get all chunks for a PDF file"""
        return self.db.query(PDFChunk).filter(
            PDFChunk.file_id == file_id
        ).order_by(PDFChunk.chunk_index).all()

    def get_by_course_id(self, course_id: int) -> List[PDFChunk]:
        """Get all chunks for a course"""
        return self.db.query(PDFChunk).filter(
            PDFChunk.course_id == course_id
        ).all()

    def get_by_page(self, file_id: int, page_number: int) -> List[PDFChunk]:
        """Get chunks from specific page"""
        return self.db.query(PDFChunk).filter(
            PDFChunk.file_id == file_id,
            PDFChunk.page_number == page_number
        ).order_by(PDFChunk.chunk_index).all()
    
    def get_chunks_with_images(self, file_id: int) -> List[PDFChunk]:
        """Get chunks that have nearby images (for spatial linking)"""
        return self.db.query(PDFChunk).filter(
            PDFChunk.file_id == file_id,
            PDFChunk.has_nearby_images == True
        ).order_by(PDFChunk.chunk_index).all()

    def update_vector_id(self, chunk_id: int, vector_id: str) -> PDFChunk:
        """Update chunk with Milvus vector ID"""
        chunk = self.db.query(PDFChunk).filter(PDFChunk.id == chunk_id).first()
        if chunk:
            chunk.milvus_vector_id = vector_id
            chunk.embedding_generated = True
            self.db.commit()
            self.db.refresh(chunk)
        return chunk

    def delete_by_file_id(self, file_id: int) -> bool:
        """Delete all chunks for a file"""
        self.db.query(PDFChunk).filter(PDFChunk.file_id == file_id).delete()
        self.db.commit()
        return True



class PDFMetadataRepository:
    """Repository for PDF metadata"""
    
    def __init__(self, db: Session):
        self.db = db

    def create(self, metadata: PDFMetadata) -> PDFMetadata:
        """Create PDF metadata"""
        self.db.add(metadata)
        self.db.commit()
        self.db.refresh(metadata)
        return metadata

    def get_by_file_id(self, file_id: int) -> Optional[PDFMetadata]:
        """Get metadata by file ID"""
        return self.db.query(PDFMetadata).filter(
            PDFMetadata.file_id == file_id
        ).first()

    def update(self, metadata: PDFMetadata) -> PDFMetadata:
        """Update metadata"""
        self.db.commit()
        self.db.refresh(metadata)
        return metadata

    def delete(self, file_id: int) -> bool:
        """Delete metadata"""
        metadata = self.get_by_file_id(file_id)
        if metadata:
            self.db.delete(metadata)
            self.db.commit()
            return True
        return False



class FileRepository:
    """Repository for files (shared with audio processor)"""
    
    def __init__(self, db: Session):
        self.db = db
        # Import here to avoid circular dependency
        from models.file import File
        self.File = File

    def create(self, file_data: dict) -> any:
        """Create file record"""
        file_obj = self.File(**file_data)
        self.db.add(file_obj)
        self.db.commit()
        self.db.refresh(file_obj)
        return file_obj

    def get_by_id(self, file_id: int) -> Optional[any]:
        """Get file by ID"""
        return self.db.query(self.File).filter(self.File.id == file_id).first()

    def get_by_course_id(self, course_id: int, file_type: str = 'pdf') -> List[any]:
        """Get all files for a course"""
        return self.db.query(self.File).filter(
            self.File.course_id == course_id,
            self.File.file_type == file_type
        ).all()

    def delete(self, file_id: int) -> bool:
        """Delete file"""
        file_obj = self.get_by_id(file_id)
        if file_obj:
            self.db.delete(file_obj)
            self.db.commit()
            return True
        return False



class PDFImageRepository:
    """Repository for PDF images"""
    
    def __init__(self, db: Session):
        self.db = db
    
    def create_batch(self, images: List[PDFImage]) -> List[PDFImage]:
        """Create multiple image records"""
        self.db.add_all(images)
        self.db.commit()
        for img in images:
            self.db.refresh(img)
        return images
    
    def get_by_id(self, image_id: int) -> Optional[PDFImage]:
        """Get a single image by ID"""
        return self.db.query(PDFImage).filter(PDFImage.id == image_id).first()
    
    def update(self, image: PDFImage) -> PDFImage:
        """Update an existing image (for spatial linking)"""
        try:
            self.db.add(image)
            self.db.commit()
            self.db.refresh(image)
            return image
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to update image {image.id}: {e}")
            raise
    
    def update_batch(self, images: List[PDFImage]) -> List[PDFImage]:
        """Update multiple images at once (for spatial linking)"""
        try:
            for img in images:
                self.db.add(img)
            self.db.commit()
            for img in images:
                self.db.refresh(img)
            return images
        except Exception as e:
            self.db.rollback()
            logger.error(f"Failed to update images: {e}")
            raise
    
    def get_by_file_id(self, file_id: int, image_type: str = None) -> List[PDFImage]:
        """Get images by file ID, optionally filtered by type"""
        query = self.db.query(PDFImage).filter(PDFImage.file_id == file_id)
        if image_type:
            query = query.filter(PDFImage.image_type == image_type)
        return query.order_by(PDFImage.page_number, PDFImage.image_index).all()
    
    def get_pending_for_embedding(
        self, 
        embedding_type: str = 'colpali',
        course_id: int = None,
        limit: int = 100
    ) -> List[PDFImage]:
        """Get images pending embedding generation"""
        query = self.db.query(PDFImage)
        
        if embedding_type == 'colpali':
            query = query.filter(PDFImage.colpali_embedding_generated == False)
        elif embedding_type == 'siglip':
            query = query.filter(PDFImage.siglip_embedding_generated == False)
        elif embedding_type == 'text':
            query = query.filter(PDFImage.text_embedding_generated == False)
        
        if course_id:
            query = query.filter(PDFImage.course_id == course_id)
        
        return query.limit(limit).all()
    
    def update_embedding_status(
        self, 
        image_id: int, 
        embedding_type: str,
        milvus_id: str = None
    ) -> PDFImage:
        """Update embedding generation status"""
        img = self.db.query(PDFImage).filter(PDFImage.id == image_id).first()
        if img:
            if embedding_type == 'colpali':
                img.colpali_embedding_generated = True
                if milvus_id:
                    img.milvus_id_colpali = milvus_id
            elif embedding_type == 'siglip':
                img.siglip_embedding_generated = True
                if milvus_id:
                    img.milvus_id_siglip = milvus_id
            elif embedding_type == 'text':
                img.text_embedding_generated = True
                if milvus_id:
                    img.milvus_id_text = milvus_id
            
            self.db.commit()
            self.db.refresh(img)
        return img

    def delete_by_file_id(self, file_id: int) -> bool:
        """Delete all images for a file"""
        self.db.query(PDFImage).filter(PDFImage.file_id == file_id).delete()
        self.db.commit()
        return True
