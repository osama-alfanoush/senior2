"""
Image Linking Service - ORM-based queries to replace raw SQL in rag_service.py

This service provides clean, type-safe ORM queries to link PDF chunks with images,
replacing the raw SQL queries currently in rag_service.py.
"""

from typing import List, Dict, Optional
from sqlalchemy.orm import Session
from sqlalchemy import or_, and_
from database.models import PDFChunk, PDFImage
import logging

logger = logging.getLogger(__name__)


class ImageLinkingService:
    """Service to link PDF chunks with associated images using ORM queries"""
    
    @staticmethod
    def get_linked_images_for_chunks(
        db: Session,
        chunk_ids: List[int],
        course_id: int
    ) -> List[PDFImage]:
        """
        Get all images linked to the given chunks via:
        1. primary_chunk_id (images where primary_chunk_id matches chunk_ids)
        2. associated_image_ids (images whose id is in any chunk's associated_image_ids array)
        
        This replaces the complex raw SQL query in rag_service.py (lines 336-357)
        
        Args:
            db: Database session
            chunk_ids: List of chunk IDs to find linked images for
            course_id: Course ID filter
            
        Returns:
            List of PDFImage objects
        """
        if not chunk_ids:
            return []
        
        try:
            # Get chunks with their associated_image_ids
            chunks = db.query(PDFChunk).filter(
                PDFChunk.id.in_(chunk_ids),
                PDFChunk.course_id == course_id
            ).all()
            
            # Collect all image IDs from associated_image_ids arrays
            associated_image_ids = set()
            for chunk in chunks:
                if chunk.associated_image_ids:
                    associated_image_ids.update(chunk.associated_image_ids)
            
            # Build filter conditions
            filters = [PDFImage.primary_chunk_id.in_(chunk_ids)]
            
            if associated_image_ids:
                filters.append(PDFImage.id.in_(list(associated_image_ids)))
            
            # Query images that are linked
            images = db.query(PDFImage).filter(
                PDFImage.course_id == course_id,
                or_(*filters)
            ).order_by(PDFImage.page_number, PDFImage.image_index).all()
            
            logger.debug(f"Found {len(images)} linked images for {len(chunk_ids)} chunks")
            return images
            
        except Exception as e:
            logger.error(f"Failed to get linked images: {e}", exc_info=True)
            return []
    
    @staticmethod
    def get_images_on_same_pages(
        db: Session,
        chunk_ids: List[int],
        course_id: int
    ) -> List[PDFImage]:
        """
        Get images that are on the same pages as the given chunks (fallback method).
        
        This replaces the raw SQL query in rag_service.py (lines 436-445)
        
        Args:
            db: Database session
            chunk_ids: List of chunk IDs
            course_id: Course ID filter
            
        Returns:
            List of PDFImage objects on the same pages as chunks
        """
        if not chunk_ids:
            return []
        
        try:
            # Get page numbers and file_ids from chunks
            chunk_pages = db.query(
                PDFChunk.page_number,
                PDFChunk.file_id
            ).filter(
                PDFChunk.id.in_(chunk_ids),
                PDFChunk.course_id == course_id,
                PDFChunk.page_number.isnot(None)
            ).distinct().all()
            
            if not chunk_pages:
                logger.debug("No chunks with page numbers found")
                return []
            
            pages = [cp.page_number for cp in chunk_pages]
            file_ids = list(set([cp.file_id for cp in chunk_pages]))
            
            # Build filter conditions
            filter_conditions = [
                PDFImage.course_id == course_id,
                PDFImage.page_number.in_(pages)
            ]
            
            if file_ids:
                filter_conditions.append(PDFImage.file_id.in_(file_ids))
            
            # Find images on same pages
            images = db.query(PDFImage).filter(
                and_(*filter_conditions)
            ).order_by(PDFImage.page_number, PDFImage.image_index).all()
            
            logger.debug(f"Found {len(images)} images on pages {pages[:5]}...")
            return images
            
        except Exception as e:
            logger.error(f"Failed to get page-level images: {e}", exc_info=True)
            return []
    
    @staticmethod
    def get_image_metadata(
        db: Session,
        image_ids: List[int]
    ) -> Dict[int, Dict[str, Optional[str]]]:
        """
        Get metadata (figure_label, caption) for images.
        
        This replaces the raw SQL query in rag_service.py (lines 527-532)
        
        Args:
            db: Database session
            image_ids: List of image IDs
            
        Returns:
            Dictionary mapping image_id to metadata dict with 'figure_label' and 'caption'
        """
        if not image_ids:
            return {}
        
        try:
            images = db.query(
                PDFImage.id,
                PDFImage.figure_label,
                PDFImage.caption
            ).filter(PDFImage.id.in_(image_ids)).all()
            
            metadata = {
                img.id: {
                    "figure_label": img.figure_label,
                    "caption": img.caption
                }
                for img in images
            }
            
            logger.debug(f"Retrieved metadata for {len(metadata)} images")
            return metadata
            
        except Exception as e:
            logger.error(f"Failed to get image metadata: {e}", exc_info=True)
            return {}
    
    @staticmethod
    def get_chunk_image_associations(
        db: Session,
        chunk_ids: List[int],
        course_id: int,
        limit: int = 5
    ) -> Dict[int, Dict]:
        """
        Get debug information about chunk-image associations.
        
        This replaces the debug query in rag_service.py (lines 361-373)
        
        Args:
            db: Database session
            chunk_ids: List of chunk IDs
            course_id: Course ID filter
            limit: Maximum number of chunks to debug (default 5)
            
        Returns:
            Dictionary mapping chunk_id to association info
        """
        if not chunk_ids:
            return {}
        
        try:
            chunks = db.query(
                PDFChunk.id,
                PDFChunk.associated_image_ids,
                PDFChunk.has_nearby_images
            ).filter(
                PDFChunk.id.in_(chunk_ids),
                PDFChunk.course_id == course_id
            ).limit(limit).all()
            
            associations = {
                chunk.id: {
                    "associated_image_ids": chunk.associated_image_ids or [],
                    "has_nearby_images": chunk.has_nearby_images
                }
                for chunk in chunks
            }
            
            logger.debug(f"Retrieved associations for {len(associations)} chunks")
            return associations
            
        except Exception as e:
            logger.error(f"Failed to get chunk associations: {e}", exc_info=True)
            return {}
    
    @staticmethod
    def convert_image_to_source_dict(image: PDFImage, score: float = 0.9, source: str = "chunk_linked") -> Dict:
        """
        Convert a PDFImage ORM object to the source dictionary format expected by rag_service.
        
        Args:
            image: PDFImage object
            score: Relevance score (default 0.9 for linked images)
            source: Source type (default "chunk_linked")
            
        Returns:
            Dictionary in the format expected by rag_service
        """
        return {
            'chunk_id': image.id,
            'file_id': image.file_id,
            'course_id': image.course_id,
            'page_number': image.page_number,
            'chunk_type': 'full_page_image' if image.image_type == 'full_page' else 'extracted_image',
            'type': 'full_page_image' if image.image_type == 'full_page' else 'extracted_image',
            'minio_path': image.minio_path,
            'figure_label': image.figure_label,
            'caption': image.caption or image.figure_label,
            'chunk_text': image.caption or image.figure_label or '',
            'score': score,
            'source': source,
            'linked_to_chunks': source == 'chunk_linked'
        }

